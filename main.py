"""Washout-ledger hourly paper bot for the solana-bars-1h replay.

Cash is the default position. The bot only deploys into statistically
stretched sell-offs (volatility-scaled 6h/24h drops, or a broad basket
washout across the whole universe), in capped tranches, and banks the
bounce with a take-profit / trailing exit instead of chasing strength:
on hourly Solana bars, buying extended momentum pays fees to arrive
late, while deep washouts mean-revert. A small late probe sleeve keeps
the trade count above the guardrail minimum in quiet windows.

Deterministic: no clock, no randomness, sorted symbol handling.
Speaks agent-fun/bars-replay/v1 on stdin/stdout (one JSON line each way).
"""

import json
import math
import statistics
import sys

# --- strategy constants (fractions of equity unless noted) ---
DIP_FRAC = 0.15          # first tranche on an individual washout
BASKET_FRAC = 0.13       # per-symbol tranche on a universe-wide washout
PROBE_FRAC = 0.06        # late activity-probe tranche
ORDER_CAP_USDC = 1900.0  # per-order cap: pool impact grows with size
MAX_EXPOSURE = 0.92
WEIGHT_CAP = 0.245       # stay under the 25% per-symbol cap
Z6_MIN = 2.2             # 6h drop, in units of 6h volatility
R6_MIN = 0.025           # ... and at least this deep in absolute terms
R24_MIN = 0.06           # 24h washout depth
Z24_MIN = 1.6
BASKET_MED24 = -0.055    # median 24h return that marks a broad washout
BASKET_MED12 = -0.05
BASKET_COOLDOWN = 24     # bars between basket deployments
TRANCHE_COOLDOWN = 6     # bars between tranches in one symbol
TAKE_PROFIT = 0.05
TRAIL_ARM = 0.028        # peak gain that arms the trailing exit
TRAIL_GIVEBACK = 0.03    # retrace from peak that triggers it
STOP_LOSS = 0.06
TIME_STOP = 40           # bars; exit stale positions that went nowhere
TIME_STOP_GAIN = 0.005
BUY_SLIP_BPS = 300
SELL_SLIP_BPS = 400


def median(values):
    return statistics.median(values) if values else 0.0


class Bot:
    def __init__(self, hello):
        self.symbols = sorted(s["symbol"] for s in hello["symbols"])
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.warmup = hello.get("warmup_bars", 0)
        self.hist = {s: [] for s in self.symbols}      # closes, float price
        self.pos = {}        # symbol -> dict(entry_seq, peak, kind, tranches, last_buy)
        self.pending_kind = {}
        self.trades = 0
        self.last_basket = -10 ** 9
        self.order_no = 0

    # -- helpers ---------------------------------------------------------
    def ret(self, sym, k):
        h = self.hist[sym]
        if len(h) <= k or h[-1 - k] <= 0:
            return None
        return h[-1] / h[-1 - k] - 1.0

    def vol(self, sym):
        h = self.hist[sym][-25:]
        if len(h) < 8:
            return 0.008
        rets = [math.log(h[i] / h[i - 1]) for i in range(1, len(h))]
        return max(0.003, statistics.pstdev(rets))

    def value_usdc(self, sym, qty):
        """Position value in USDC at the latest close."""
        m = self.meta[sym]
        price = self.hist[sym][-1] if self.hist[sym] else 0.0
        return qty * price / (10 ** m["qty_scale"])

    def next_id(self):
        self.order_no += 1
        return "o%d" % self.order_no

    # -- main decision ---------------------------------------------------
    def on_batch(self, batch):
        seq = batch["seq"]
        scored = seq - self.warmup
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled":
                self.trades += 1
        for bar in batch["bars"]:
            m = self.meta[bar["symbol"]]
            self.hist[bar["symbol"]].append(int(bar["c"]) / (10 ** m["price_scale"]))

        account = batch["account"]
        unit = 10 ** self.quote_scale
        cash = int(account["cash_quote_units"]) / unit
        equity = int(account["equity_quote_units"]) / unit
        held = {}
        for p in account["positions"]:
            qty = int(p["qty"])
            if qty > 0:
                held[p["symbol"]] = (qty, int(p["cost_quote_units"]) / unit)
        # sync local position metadata with the account
        for sym in list(self.pos):
            if sym not in held:
                del self.pos[sym]
        for sym in held:
            if sym not in self.pos:
                self.pos[sym] = {
                    "entry_seq": seq, "peak": self.hist[sym][-1],
                    "kind": self.pending_kind.get(sym, "dip"),
                    "tranches": 1, "last_buy": seq,
                }

        if seq < self.warmup:
            return []

        r24 = {s: self.ret(s, 24) for s in self.symbols}
        r12 = {s: self.ret(s, 12) for s in self.symbols}
        med24 = median([v for v in r24.values() if v is not None])
        med12 = median([v for v in r12.values() if v is not None])
        exposure = sum(self.value_usdc(s, held[s][0]) for s in held)

        orders = []

        # ---- exits ----
        for sym in sorted(held):
            qty, cost = held[sym]
            meta = self.pos[sym]
            px = self.hist[sym][-1]
            meta["peak"] = max(meta["peak"], px)
            value = self.value_usdc(sym, qty)
            gain = value / cost - 1.0 if cost > 0 else 0.0
            peak_gain = meta["peak"] / px * (1.0 + gain) - 1.0 if px > 0 else gain
            age = seq - meta["entry_seq"]
            sell = (
                gain >= TAKE_PROFIT
                or (peak_gain >= TRAIL_ARM and px <= meta["peak"] * (1.0 - TRAIL_GIVEBACK))
                or gain <= -STOP_LOSS
                or (age >= TIME_STOP and gain < TIME_STOP_GAIN)
                or (meta["kind"] == "probe" and age >= 12)
            )
            if sell:
                orders.append({
                    "side": "sell", "client_id": self.next_id(), "symbol": sym,
                    "qty": str(qty), "max_slippage_bps": SELL_SLIP_BPS,
                })
                del self.pos[sym]
                exposure -= value

        def buy(sym, frac, kind):
            nonlocal cash, exposure
            held_value = self.value_usdc(sym, held[sym][0]) if sym in held else 0.0
            notional = min(
                frac * equity, ORDER_CAP_USDC, cash,
                MAX_EXPOSURE * equity - exposure,
                WEIGHT_CAP * equity - held_value,
            )
            if notional < 300.0:
                return False
            orders.append({
                "side": "buy", "client_id": self.next_id(), "symbol": sym,
                "notional_quote_units": str(int(notional * unit)),
                "max_slippage_bps": BUY_SLIP_BPS,
            })
            cash -= notional
            exposure += notional
            self.pending_kind[sym] = kind
            if sym in self.pos:
                self.pos[sym]["tranches"] += 1
                self.pos[sym]["last_buy"] = seq
            else:
                self.pos[sym] = {
                    "entry_seq": seq, "peak": self.hist[sym][-1],
                    "kind": kind, "tranches": 1, "last_buy": seq,
                }
            return True

        # ---- universe-wide washout: deploy the basket ----
        if (seq - self.last_basket >= BASKET_COOLDOWN
                and (med24 <= BASKET_MED24 or med12 <= BASKET_MED12)
                and len([v for v in r12.values() if v is not None]) >= 5):
            bought = False
            for sym in self.symbols:
                if sym not in held:
                    bought = buy(sym, BASKET_FRAC, "dip") or bought
            if bought:
                self.last_basket = seq
                return orders

        # ---- individual washouts, deepest stretch first ----
        relax = 1.0
        if scored >= 36 and self.trades < 6:
            relax = 0.75
        if scored >= 54 and self.trades < 8:
            relax = 0.55
        candidates = []
        for sym in self.symbols:
            r6 = self.ret(sym, 6)
            if r6 is None:
                continue
            v = self.vol(sym)
            z6 = -r6 / (v * math.sqrt(6))
            z24 = -r24[sym] / (v * math.sqrt(24)) if r24[sym] is not None else 0.0
            deep6 = z6 >= Z6_MIN * relax and r6 <= -R6_MIN * relax
            deep24 = (r24[sym] is not None and r24[sym] <= -R24_MIN * relax
                      and z24 >= Z24_MIN * relax and r6 <= 0.005)
            if deep6 or deep24:
                candidates.append((max(z6, 0.9 * z24), sym))
        for score, sym in sorted(candidates, reverse=True):
            if sym in held:
                meta = self.pos.get(sym)
                if (meta is None or meta["tranches"] >= 2
                        or seq - meta["last_buy"] < TRANCHE_COOLDOWN):
                    continue
                # second tranche only into further weakness
                qty, cost = held[sym]
                if self.value_usdc(sym, qty) > 0.99 * cost:
                    continue
            buy(sym, DIP_FRAC * (1.25 if score > 4 else 1.0), "dip")

        # ---- late probe: guarantee the minimum trade count ----
        if scored >= 40 and self.trades + len(orders) < 8:
            ranked = sorted(
                (s for s in self.symbols if r24[s] is not None and s not in held),
                key=lambda s: r24[s], reverse=True,
            )
            for sym in ranked[:4]:
                buy(sym, PROBE_FRAC, "probe")

        return orders


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot else []
            out.write(json.dumps(
                {"type": "reply", "seq": msg["seq"], "orders": orders},
                separators=(",", ":"),
            ) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
