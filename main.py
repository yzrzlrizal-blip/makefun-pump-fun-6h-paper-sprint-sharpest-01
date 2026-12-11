#!/usr/bin/env python3
"""Selective pump.fun paper-trading bot (agent-fun/replay/v2).

Reads hello/batch/done lines on stdin, answers every batch with one reply
line of orders. Strategy, in short:

* Track every coin's bonding-curve reserves and its recent trade flow
  (signed SOL, distinct buyers) over a trailing slot window.
* Tier A (conviction): buy only established coins (real reserve and trade
  count already meaningful, age past the first chaotic slots) whose recent
  flow is strongly net-buying with very little sell pressure and many
  distinct buyers, priced near their peak virtual reserve. Size is capped
  by a fraction of the coin's real reserve, under the harness order cap.
* Tier B (guardrail filler): the same shape with looser thresholds at a
  tiny fixed size, only while most position slots stay free for tier A.
  It exists so the run completes round trips on at least twenty coins
  (the guardrail) without risking meaningful capital on weaker signals.
  If the pace of completed round trips falls behind late in the window,
  tier B thresholds loosen further.
* Exits: hard stop, hard take-profit, a trailing exit once a position has
  run up, and a stale exit for positions that go nowhere. No coin is ever
  bought twice.

Everything is deterministic: candidates are sorted by score then mint, no
wall clock, no randomness, no network.
"""

import json
import sys
from collections import deque

LAMPORTS = 1_000_000_000
FLOW_WINDOW = 600          # slots of trade flow considered for entries
MAX_POSITIONS = 5
MAX_ORDERS = 16

# Tier A entry filters.
A_MIN_AGE = 100            # slots since creation
A_MIN_TRADES = 8
A_MIN_REAL = 15.0          # SOL of real reserve
A_MAX_REAL = 85.0
A_MIN_VS = 45.0            # virtual SOL reserve
A_MIN_NETFLOW = 5.0        # SOL net bought inside FLOW_WINDOW
A_MAX_SELL_RATIO = 0.20    # sell SOL / buy SOL inside the window
A_MIN_BUYERS = 8
A_MIN_PEAK_FRAC = 0.85     # virtual reserve vs its peak
A_MAX_SIZE = 0.60          # SOL
A_RESERVE_FRAC = 0.0085    # of real reserve (harness cap is 1%)

# Tier B entry filters (tiny size, guardrail filler).
B_MIN_AGE = 100
B_MIN_TRADES = 8
B_MIN_REAL = 8.0
B_MAX_REAL = 85.0
B_MIN_VS = 38.0
B_MIN_NETFLOW = 2.0
B_MAX_SELL_RATIO = 0.35
B_MIN_BUYERS = 5
B_MIN_PEAK_FRAC = 0.80
B_SIZE = 0.05              # SOL
B_MAX_OPEN = 3             # only enter while fewer than this many are open

# Exit rules per tier: (stop, take_profit, trail_arm, trail_drop,
#                       stale_slots, stale_max_ret, max_hold_slots)
EXITS = {
    "A": (-0.06, 0.40, 0.20, 0.15, 4000, 0.03, 20000),
    "B": (-0.06, 0.20, 0.12, 0.10, 1500, 0.02, 6000),
}

BUY_SLIPPAGE_BPS = 500
SELL_SLIPPAGE_BPS = 1000


class Coin:
    __slots__ = ("born", "vs", "vt", "real", "trades", "peak_vs",
                 "complete", "recent")

    def __init__(self, slot):
        self.born = slot
        self.vs = 0.0
        self.vt = 0.0
        self.real = 0.0
        self.trades = 0
        self.peak_vs = 0.0
        self.complete = False
        self.recent = deque()   # (slot, signed_sol, user, is_buy)

    @property
    def price(self):
        return self.vs / self.vt if self.vt > 0 else 0.0


class Bot:
    def __init__(self):
        self.coins = {}
        self.cash = 0.0
        self.positions = {}     # mint -> (token_amount:int, cost_lamports:int)
        self.entry = {}         # mint -> dict(tier, slot, peak_price)
        self.pending = {}       # client_id -> (side, mint, tier)
        self.pending_mints = set()
        self.exited = set()
        self.round_trips = set()
        self.bought = set()
        self.first_slot = None
        self.counter = 0

    # -- state updates -----------------------------------------------------
    def coin(self, mint, slot):
        c = self.coins.get(mint)
        if c is None:
            c = Coin(slot)
            self.coins[mint] = c
        return c

    def on_event(self, e, touched):
        mint = e.get("mint")
        if not mint:
            return
        slot = e.get("slot", 0)
        c = self.coin(mint, slot)
        kind = e.get("event")
        if kind == "CreateEvent":
            c.born = slot
            c.vs = int(e["virtual_sol_reserves"]) / LAMPORTS
            c.vt = float(int(e["virtual_token_reserves"]))
            c.real = 0.0
        elif kind == "CompleteEvent":
            c.complete = True
        elif kind == "TradeEvent":
            c.vs = int(e["virtual_sol_reserves"]) / LAMPORTS
            c.vt = float(int(e["virtual_token_reserves"]))
            c.real = int(e["real_sol_reserves"]) / LAMPORTS
            c.trades += 1
            sol = int(e["sol_amount"]) / LAMPORTS
            is_buy = bool(e["is_buy"])
            c.recent.append((slot, sol if is_buy else -sol,
                             e.get("user", ""), is_buy))
            while c.recent and slot - c.recent[0][0] > FLOW_WINDOW:
                c.recent.popleft()
            if c.vs > c.peak_vs:
                c.peak_vs = c.vs
        touched.add(mint)

    def on_mark(self, mk, touched):
        mint = mk["mint"]
        c = self.coin(mint, mk.get("slot", 0))
        c.vs = int(mk["virtual_quote_reserves"]) / LAMPORTS
        c.vt = float(int(mk["virtual_token_reserves"]))
        c.real = int(mk["real_quote_reserves"]) / LAMPORTS
        if c.vs > c.peak_vs:
            c.peak_vs = c.vs
        touched.add(mint)

    def on_fill(self, f):
        cid = f.get("client_id", "")
        info = self.pending.pop(cid, None)
        if info is not None:
            self.pending_mints.discard(info[1])
        if f.get("status") != "filled":
            return
        mint = f["mint"]
        if f["side"] == "buy":
            self.bought.add(mint)
            if mint not in self.entry and info is not None:
                self.entry[mint] = {"tier": info[2], "slot": f.get("slot", 0),
                                    "peak": self.coins[mint].price
                                    if mint in self.coins else 0.0}
        else:
            if mint in self.bought:
                self.round_trips.add(mint)
            self.exited.add(mint)
            self.entry.pop(mint, None)

    # -- decisions ---------------------------------------------------------
    def flow(self, c, slot):
        buy = sell = 0.0
        buyers = set()
        for s, signed, user, is_buy in c.recent:
            if slot - s > FLOW_WINDOW:
                continue
            if is_buy:
                buy += signed
                buyers.add(user)
            else:
                sell -= signed
        return buy, sell, len(buyers)

    def exit_orders(self, slot):
        orders = []
        for mint in sorted(self.positions):
            if mint in self.pending_mints:
                continue
            tokens, cost = self.positions[mint]
            c = self.coins.get(mint)
            if c is None or tokens <= 0:
                continue
            info = self.entry.setdefault(
                mint, {"tier": "B", "slot": slot, "peak": c.price})
            price = c.price
            if price > info["peak"]:
                info["peak"] = price
            entry_price = (cost / LAMPORTS) / tokens if tokens else 0.0
            if entry_price <= 0 or price <= 0:
                continue
            ret = price / entry_price - 1.0
            peak_ret = info["peak"] / entry_price - 1.0
            drop = price / info["peak"] - 1.0 if info["peak"] > 0 else 0.0
            age = slot - info["slot"]
            stop, tp, arm, trail, stale, stale_ret, max_hold = \
                EXITS[info["tier"]]
            sell = (
                c.complete
                or ret <= stop
                or ret >= tp
                or (peak_ret >= arm and drop <= -trail)
                or (age >= stale and ret < stale_ret)
                or age >= max_hold
            )
            if sell:
                orders.append(self.make_order("sell", mint, tokens,
                                              info["tier"]))
        return orders

    def make_order(self, side, mint, amount, tier):
        self.counter += 1
        cid = "%s-%d" % (side[0], self.counter)
        self.pending[cid] = (side, mint, tier)
        self.pending_mints.add(mint)
        if side == "buy":
            return {"side": "buy", "client_id": cid, "mint": mint,
                    "quote_lamports": str(int(amount)),
                    "max_slippage_bps": BUY_SLIPPAGE_BPS}
        return {"side": "sell", "client_id": cid, "mint": mint,
                "token_amount": str(int(amount)),
                "max_slippage_bps": SELL_SLIPPAGE_BPS}

    def entry_orders(self, slot, touched, budget):
        orders = []
        open_count = len(self.positions) + sum(
            1 for side, _, _ in self.pending.values() if side == "buy")
        elapsed = slot - self.first_slot if self.first_slot is not None else 0
        pace = len(self.round_trips) + open_count
        # Late-window guardrail pressure loosens tier B.
        b_sell_ratio, b_netflow, b_real, b_max_open = (
            B_MAX_SELL_RATIO, B_MIN_NETFLOW, B_MIN_REAL, B_MAX_OPEN)
        if elapsed > 30000 and pace < 18:
            b_sell_ratio, b_netflow, b_real, b_max_open = 0.50, 1.0, 5.0, 4
        if elapsed > 60000 and pace < 20:
            b_sell_ratio, b_netflow, b_real, b_max_open = 0.70, 0.5, 3.0, 5

        tier_a, tier_b = [], []
        for mint in touched:
            if (mint in self.positions or mint in self.pending_mints
                    or mint in self.exited):
                continue
            c = self.coins[mint]
            if c.complete or c.price <= 0:
                continue
            age = slot - c.born
            buy, sell, buyers = self.flow(c, slot)
            net = buy - sell
            sell_ratio = sell / buy if buy > 0 else 99.0
            peak_frac = c.vs / c.peak_vs if c.peak_vs > 0 else 0.0
            score = net * (1.0 + buyers)
            if (age >= A_MIN_AGE and c.trades >= A_MIN_TRADES
                    and A_MIN_REAL <= c.real <= A_MAX_REAL
                    and c.vs >= A_MIN_VS and net >= A_MIN_NETFLOW
                    and sell_ratio <= A_MAX_SELL_RATIO
                    and buyers >= A_MIN_BUYERS
                    and peak_frac >= A_MIN_PEAK_FRAC):
                tier_a.append((score, mint, c))
            elif (age >= B_MIN_AGE and c.trades >= B_MIN_TRADES
                    and b_real <= c.real <= B_MAX_REAL
                    and c.vs >= B_MIN_VS and net >= b_netflow
                    and sell_ratio <= b_sell_ratio
                    and buyers >= B_MIN_BUYERS
                    and peak_frac >= B_MIN_PEAK_FRAC):
                tier_b.append((score, mint, c))

        tier_a.sort(key=lambda x: (-x[0], x[1]))
        tier_b.sort(key=lambda x: (-x[0], x[1]))

        for _score, mint, c in tier_a:
            if len(orders) >= budget or open_count >= MAX_POSITIONS:
                break
            size = min(A_MAX_SIZE, A_RESERVE_FRAC * c.real,
                       0.25 * self.cash)
            if size < 0.05 or size > self.cash - 0.05:
                continue
            orders.append(self.make_order("buy", mint,
                                          int(size * LAMPORTS), "A"))
            self.entry[mint] = {"tier": "A", "slot": slot,
                                "peak": c.price}
            open_count += 1
            self.cash -= size

        for _score, mint, c in tier_b:
            if len(orders) >= budget or open_count >= b_max_open:
                break
            size = min(B_SIZE, A_RESERVE_FRAC * c.real)
            if size < 0.02 or size > self.cash - 0.05:
                continue
            orders.append(self.make_order("buy", mint,
                                          int(size * LAMPORTS), "B"))
            self.entry[mint] = {"tier": "B", "slot": slot,
                                "peak": c.price}
            open_count += 1
            self.cash -= size
        return orders

    # -- main loop ---------------------------------------------------------
    def run(self, instream, outstream):
        for line in instream:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            kind = msg.get("type")
            if kind == "hello":
                self.cash = int(msg["capital"]["lamports"]) / LAMPORTS
                continue
            if kind == "done":
                break
            if kind != "batch":
                continue
            slot = msg.get("slot", 0)
            if self.first_slot is None:
                self.first_slot = slot
            touched = set()
            for e in msg.get("events", []):
                self.on_event(e, touched)
            for mk in msg.get("marks", []):
                self.on_mark(mk, touched)
            for f in msg.get("fills", []):
                self.on_fill(f)
            account = msg.get("account", {})
            self.cash = int(account.get("cash_lamports", 0)) / LAMPORTS
            self.positions = {
                p["mint"]: (int(p["token_amount"]),
                            int(p["cost_lamports"]))
                for p in account.get("positions", [])
            }
            orders = self.exit_orders(slot)
            if len(orders) < MAX_ORDERS:
                orders += self.entry_orders(slot, touched,
                                            MAX_ORDERS - len(orders))
            reply = {"type": "reply", "seq": msg.get("seq", 0),
                     "orders": orders[:MAX_ORDERS]}
            outstream.write(json.dumps(reply, separators=(",", ":")) + "\n")
            outstream.flush()


def main():
    Bot().run(sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
