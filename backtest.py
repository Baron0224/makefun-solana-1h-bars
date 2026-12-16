#!/usr/bin/env python3
"""Local simulator + variant backtest for make.fun competition
u-vinzsenzo-solana-1h-bars-sprint-7b8f6397 (Solana 1H Bars Sprint).

Simulator mirrors the house harness (sim/bars/engine.ts) fill math exactly,
integer arithmetic, truncating divisions:

- Orders decided on bar k resolve at bar k+1's open, in reply order.
- buy:  spend = notional*(10000-fee_bps)//10000
        price = open*(10000+slippage_bps)*M//10000,  M = (Y+spend)/Xv
        qty   = spend*10^(qty_scale+price_scale)//(price*10^quote_scale)
- sell: v = value(qty, open); price = max(1, open*(10000-slip)*Y//(10000*(Xv+v)))
        gross = qty*price*10^quote_scale//10^(qty_scale+price_scale)
        proceeds = gross*(10000-fee_bps)//10000
- Pool: one constant-product pool per symbol per bar, effective depth
  D = 1/(sum 1/Di) over the bar's o_depth hops (USDC raw units); reserves
  start at (Xv, Y) = (D, D) in value terms and move with each fill, so a
  split order pays what it would whole. Flatten uses c_depth the same way.
- max_slippage_bps bounds the fill price against the latest close at
  decision time. Buys are checked against decision-time cash (a sell's
  proceeds never fund a buy of the same reply) and the 25% weight cap
  (held value at latest close + notional <= cap*equity); sells against
  held qty; min notional 1 USDC on buys and on sells valued at the
  latest close. Last bar's orders are rejected (after_end).
- Equity marked per batch (cash + positions at latest close); max
  drawdown on that curve over the scored window. Trade count = filled
  orders, flatten closes excluded (conservative vs the harness).

Strategies are driven through the real SDK BarsState, so the exact bot
code path (state.close/value/weight_room, to_orders validation) is what
gets tested. Variants below mirror the integer-only logic that ships in
main.py.

Usage: python3 backtest.py [--bot]   (--bot also runs main.py itself)
"""
import gzip
import importlib.util
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor"))
import makefun_bars  # noqa: E402

KIT = os.path.expanduser(
    "~/workspace/makefun-kit-work/solana-1h-bars-kit/"
    "u-vinzsenzo-solana-1h-bars-sprint-7b8f6397-kit"
)
SYMBOLS = ["FARTCOIN", "JITOSOL", "POPCAP", "RAY", "SOL", "WETH", "WIF"]
SYMBOLS = ["FARTCOIN", "JITOSOL", "POPCAT", "RAY", "SOL", "WETH", "WIF"]
SCALES = {  # symbol -> (price_scale, qty_scale) from dataset manifest
    "FARTCOIN": (10, 6), "JITOSOL": (7, 9), "POPCAT": (11, 9),
    "RAY": (9, 6), "SOL": (7, 9), "WETH": (7, 9), "WIF": (9, 6),
}
CAPITAL = 10_000 * 1_000_000
BPS = 10_000
FEE_BPS, SLIP_BPS = 10, 5
MAX_WEIGHT_BPS, MAX_POS, MAX_ORDERS = 2500, 10, 16
MIN_NOTIONAL = 1_000_000
FIRST_T = 1_793_232_000_000


def make_hello(warmup=0):
    h = {
        "type": "hello", "protocol": makefun_bars.PROTOCOL, "seed": "7",
        "symbols": [
            {"symbol": s, "mint": "M" * 32,
             "price_scale": SCALES[s][0], "qty_scale": SCALES[s][1]}
            for s in SYMBOLS
        ],
        "capital": {"quote": "USDC", "quote_scale": 6,
                    "quote_units": str(CAPITAL)},
        "bar_interval": "1h", "first_close_ms": FIRST_T + 3_600_000,
        "caps": {"max_open_positions": MAX_POS,
                 "max_orders_per_bar": MAX_ORDERS,
                 "max_weight_bps": MAX_WEIGHT_BPS,
                 "shorts": False, "leverage": False},
        "fees": {"fee_bps": FEE_BPS, "slippage_bps": SLIP_BPS,
                 "min_notional_quote_units": str(MIN_NOTIONAL)},
        "latency_bars": 1,
    }
    if warmup:
        h["warmup_bars"] = warmup
    return h


# ---------------------------------------------------------------- simulator
class Sim:
    """One replay. bars: {symbol: [bar dict or None]} aligned by index."""

    def __init__(self, bars, warmup=0):
        self.bars = bars
        self.n = len(next(iter(bars.values())))
        self.warmup = warmup
        self.cash = CAPITAL
        self.pos = {}  # symbol -> [qty, cost]
        self.latest = {}  # symbol -> bar
        self.trades = 0
        self.fees = 0
        self.equity_curve = []
        self.pending = []  # orders decided last bar

    def value(self, sym, qty, price):
        ps, qs = SCALES[sym]
        return qty * price * 10 ** 6 // 10 ** (qs + ps)

    def equity(self):
        eq = self.cash
        for s, (q, _c) in self.pos.items():
            eq += self.value(s, q, int(self.latest[s]["c"]))
        return eq

    def account(self):
        return {
            "cash_quote_units": str(self.cash),
            "positions": [
                {"symbol": s, "qty": str(q), "cost_quote_units": str(c)}
                for s, (q, c) in self.pos.items() if q > 0
            ],
            "equity_quote_units": str(self.equity()),
        }

    @staticmethod
    def _depth(depths):
        # D = 1/(sum 1/Di) as (num, den) fraction of raw units
        prod = 1
        for d in depths:
            prod *= d
        total = 0
        for i in range(len(depths)):
            other = 1
            for j, d in enumerate(depths):
                if j != i:
                    other *= d
            total += other
        return prod, total  # D = prod/total

    def _resolve(self, orders, idx, decision_cash, decision_pos):
        """Resolve orders at bar idx open. Returns fill records."""
        pools = {}  # symbol -> [Xv_num, Y_num, den] reserves scaled by den
        fills = []
        cash_left = decision_cash
        pos_left = {s: q for s, (q, _c) in decision_pos.items()}
        held_value = {}
        for s, (q, _c) in decision_pos.items():
            held_value[s] = self.value(s, q, int(self.latest[s]["c"])) \
                if s in self.latest else 0
        eq_dec = decision_cash + sum(held_value.values())
        for o in orders:
            sym = o["symbol"]
            bar = self.bars[sym][idx] if idx < self.n else None
            latest = self.latest.get(sym)
            if bar is None or latest is None:
                fills.append((o, "rejected:no_bar"))
                continue
            open_p = int(bar["o"])
            close_p = int(latest["c"])
            ps, qs = SCALES[sym]
            if sym not in pools:
                num, den = self._depth([int(d) for d in bar["o_depth"]])
                pools[sym] = [num, num, den]  # Xv=Y=D=num/den, scaled by den
            xv, yv, den = pools[sym]
            if o["side"] == "buy":
                notional = int(o["notional_quote_units"])
                if notional < MIN_NOTIONAL:
                    fills.append((o, "rejected:below_min_notional")); continue
                if notional > cash_left:
                    fills.append((o, "rejected:insufficient_cash")); continue
                cap_val = MAX_WEIGHT_BPS * eq_dec // BPS
                if held_value.get(sym, 0) + notional > cap_val:
                    fills.append((o, "rejected:max_weight")); continue
                if len([s for s, q in pos_left.items() if q > 0]) >= MAX_POS \
                        and pos_left.get(sym, 0) == 0:
                    fills.append((o, "rejected:max_open_positions")); continue
                spend = notional * (BPS - FEE_BPS) // BPS
                # price = open*(10000+slip)*(Y+spend)/(10000*Xv)
                price = open_p * (BPS + SLIP_BPS) * (yv + spend * den) \
                    // (BPS * xv)
                if price * BPS > close_p * (BPS + o["max_slippage_bps"]):
                    fills.append((o, "rejected:max_slippage")); continue
                qty = spend * 10 ** (qs + ps) // (price * 10 ** 6)
                if qty == 0:
                    fills.append((o, "rejected:zero_amount")); continue
                # move pool: tokens out (ref-value) = Xv*spend/(Y+spend)
                out_val_num = xv * spend * den // (yv + spend * den)
                pools[sym] = [xv - out_val_num, yv + spend * den, den]
                self.cash -= notional
                cash_left -= notional
                held_value[sym] = held_value.get(sym, 0) + notional
                pos_left[sym] = pos_left.get(sym, 0) + qty
                cur = self.pos.get(sym, [0, 0])
                self.pos[sym] = [cur[0] + qty, cur[1] + notional]
                self.fees += notional - spend
                self.trades += 1
                fills.append((o, "filled"))
            else:
                qty = int(o["qty"])
                if qty <= 0 or qty > pos_left.get(sym, 0):
                    fills.append((o, "rejected:insufficient_position")); continue
                if self.value(sym, qty, close_p) < MIN_NOTIONAL:
                    fills.append((o, "rejected:below_min_notional")); continue
                v = self.value(sym, qty, open_p)
                price = open_p * (BPS - SLIP_BPS) * yv // (BPS * (xv + v * den))
                if price < 1:
                    price = 1
                if price * BPS < close_p * (BPS - o["max_slippage_bps"]):
                    fills.append((o, "rejected:max_slippage")); continue
                gross = self.value(sym, qty, price)
                proceeds = gross * (BPS - FEE_BPS) // BPS
                in_val = v  # ref-value of qty at open enters pool
                usdc_out_num = yv * v * den // (xv + v * den)
                pools[sym] = [xv + in_val * den, yv - usdc_out_num, den]
                self.cash += proceeds
                pos_left[sym] -= qty
                cur = self.pos[sym]
                cost_out = cur[1] * qty // cur[0] if cur[0] else 0
                if qty == cur[0]:
                    del self.pos[sym]
                else:
                    self.pos[sym] = [cur[0] - qty, cur[1] - cost_out]
                self.fees += gross - proceeds
                self.trades += 1
                fills.append((o, "filled"))
        return fills

    def _flatten(self):
        for sym in list(self.pos.keys()):
            qty, _c = self.pos[sym]
            bar = self.latest[sym]
            close_p = int(bar["c"])
            num, den = self._depth([int(d) for d in bar["c_depth"]])
            v = self.value(sym, qty, close_p)
            price = close_p * (BPS - SLIP_BPS) * num // (BPS * (num + v * den))
            if price < 1:
                price = 1
            gross = self.value(sym, qty, price)
            self.cash += gross * (BPS - FEE_BPS) // BPS
            self.fees += gross - gross * (BPS - FEE_BPS) // BPS
            del self.pos[sym]

    def run(self, on_batch):
        hello = make_hello(self.warmup)
        state = makefun_bars.BarsState(hello)
        for idx in range(self.n):
            # resolve pending at this open (decision state = end of prev bar)
            if self.pending:
                dec_cash, dec_pos = self._dec_cash, self._dec_pos
                self._resolve(self.pending, idx, dec_cash, dec_pos)
                self.pending = []
            bars_now = []
            for s in SYMBOLS:
                b = self.bars[s][idx]
                if b is not None:
                    bars_now.append(b)
                    self.latest[s] = b
            batch = {"type": "batch", "seq": idx,
                     "t": FIRST_T + (idx + 1) * 3_600_000,
                     "bars": bars_now, "fills": [],
                     "account": self.account()}
            state.apply_batch(batch)
            if idx >= self.warmup:
                self.equity_curve.append(self.equity())
            orders = state.to_orders(on_batch(state, batch))
            state.record_orders(orders)
            if idx == self.n - 1:
                orders = []  # after_end
            self._dec_cash = self.cash
            self._dec_pos = {s: list(v) for s, v in self.pos.items()}
            self.pending = orders
        self._flatten()
        pnl = (self.cash - CAPITAL) / 1e6
        peak, mdd = 0, 0.0
        for e in self.equity_curve:
            peak = max(peak, e)
            if peak > 0:
                mdd = max(mdd, (peak - e) / peak)
        return {"pnl": pnl, "mdd": mdd * 100, "trades": self.trades,
                "fees": self.fees / 1e6}


# ------------------------------------------------------------------- data
def load_dev():
    bars = {}
    for s in SYMBOLS:
        path = os.path.join(KIT, "dataset", "bars", f"{s}.ndjson.gz")
        rows = []
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                r["symbol"] = s
                rows.append(r)
        bars[s] = rows
    return bars


def slice_bars(bars, start, length):
    return {s: bars[s][start:start + length] for s in SYMBOLS}


DEV_DEPTHS = {}  # filled from dev medians for synthetic windows


def synth_window(regime, seed, n=72):
    import zlib
    rng = random.Random(seed * 1000 + zlib.crc32(regime.encode()) % 997)
    dev = load_dev_cached()
    start_price = {s: int(dev[s][0]["c"]) for s in SYMBOLS}
    beta = {"SOL": 1.0, "WETH": 0.95, "JITOSOL": 1.0, "RAY": 1.15,
            "FARTCOIN": 1.35, "POPCAT": 1.25, "WIF": 1.45}
    idio = {"SOL": 0.004, "WETH": 0.004, "JITOSOL": 0.0035, "RAY": 0.006,
            "FARTCOIN": 0.016, "POPCAT": 0.013, "WIF": 0.015}
    bars = {s: [] for s in SYMBOLS}
    price = dict(start_price)
    prev_factor = 0.0
    for i in range(n):
        if regime == "uptrend":
            f = rng.gauss(0.0035, 0.008)
        elif regime == "downtrend":
            f = rng.gauss(-0.0035, 0.009)
        elif regime == "choppy":
            f = -0.35 * prev_factor + rng.gauss(0.0, 0.010)
            prev_factor = f
        elif regime == "moonshot":
            f = rng.gauss(0.0, 0.004)
        elif regime == "crash_recover":
            f = rng.gauss(-0.012, 0.008) if i < 18 else rng.gauss(0.0055, 0.007)
        else:
            raise ValueError(regime)
        for s in SYMBOLS:
            drift = 0.0
            if regime == "moonshot" and s == "WIF" and i < 36:
                drift = 0.012
            r = beta[s] * f + rng.gauss(drift, idio[s])
            o = price[s]
            c = max(1, int(o * (1 + r)))
            hi = max(o, c)
            lo = min(o, c)
            bars[s].append({
                "symbol": s, "t": FIRST_T + (i + 1) * 3_600_000,
                "o": str(o), "h": str(hi), "l": str(lo), "c": str(c),
                "v": None,
                "o_depth": DEV_DEPTHS[s], "c_depth": DEV_DEPTHS[s],
            })
            price[s] = c
    return bars


_DEV = None


def load_dev_cached():
    global _DEV
    if _DEV is None:
        _DEV = load_dev()
        for s in SYMBOLS:
            mid = _DEV[s][len(_DEV[s]) // 2]
            DEV_DEPTHS[s] = mid["c_depth"]
    return _DEV


# -------------------------------------------------------------- strategies
class RankKey:
    __slots__ = ("now", "then")

    def __init__(self, now, then):
        self.now, self.then = now, then

    def __lt__(self, other):
        return self.now * other.then < other.now * self.then

    def __eq__(self, other):
        return self.now * other.then == other.now * self.then


class Base:
    """Shared bookkeeping: close history, peaks, pacing, order helpers."""

    LOOKBACK = 12
    REBALANCE_EVERY = 6
    MAX_SLIP = 1000
    PACE_FROM = 30
    PACE_MIN = 14
    PACE_EVERY = 3

    def __init__(self):
        self.history = {}
        self.first_seq = None
        self.orders_sent = 0
        self.entering = None
        self.peaks = {}  # symbol -> highest close since position opened
        self.eq_peak = 0

    def _record(self, state):
        for e in state.hello["symbols"]:
            s = e["symbol"]
            self.history.setdefault(s, []).append(state.close(s))
        for s in list(self.peaks):
            if s not in state.positions:
                del self.peaks[s]
        for s in state.positions:
            c = state.close(s)
            if c is not None:
                self.peaks[s] = max(self.peaks.get(s, c), c)
        self.eq_peak = max(self.eq_peak, state.equity)

    def _lookback(self):
        n = len(next(iter(self.history.values())))
        return min(self.LOOKBACK, n - 1)

    def _ranked(self, lookback=None):
        lb = self._lookback() if lookback is None else lookback
        if lb < 3:
            return []
        out = []
        for s, closes in self.history.items():
            if len(closes) <= lb:
                continue
            now, then = closes[-1], closes[-1 - lb]
            if now is not None and then is not None:
                out.append((s, now, then))
        out.sort(key=lambda x: RankKey(x[1], x[2]), reverse=True)
        return out

    def _vol_bps(self, s, lb):
        """Sum of |hourly moves| in bps over lb bars (integer)."""
        closes = self.history[s]
        tot = 0
        for i in range(len(closes) - lb, len(closes)):
            a, b = closes[i - 1], closes[i]
            if a and b:
                tot += abs(b - a) * BPS // a
        return tot

    def _buys(self, state, targets):
        """targets: [(symbol, target_value)] -> buy orders topping up."""
        orders = []
        cash = state.cash
        cap = state.hello["caps"]
        max_orders = cap["max_orders_per_bar"]
        min_notional = int(state.hello["fees"]["min_notional_quote_units"])
        room_pos = cap["max_open_positions"] - len(state.positions)
        for s, want_val in targets:
            if len(orders) >= max_orders or cash <= 0:
                break
            if state.close(s) is None:
                continue
            held = state.positions.get(s)
            held_val = state.value(s, held.qty) if held else 0
            if held is None and room_pos <= 0:
                continue
            need = want_val - held_val
            # skip dust top-ups (<2% of equity) to avoid churn
            if need < max(min_notional, state.equity * 2 // 100):
                continue
            spend = min(need, state.weight_room(s), cash)
            if spend < min_notional:
                continue
            orders.append({"side": "buy", "symbol": s,
                           "notional_quote_units": spend,
                           "max_slippage_bps": self.MAX_SLIP})
            cash -= spend
            if held is None:
                room_pos -= 1
        return orders

    def _sells(self, state, symbols):
        cap = state.hello["caps"]["max_orders_per_bar"]
        return [{"side": "sell", "symbol": s,
                 "qty": state.positions[s].qty,
                 "max_slippage_bps": self.MAX_SLIP}
                for s in symbols if s in state.positions][:cap]

    def _trailing_stops(self, state, num, den):
        """Sell if latest close < num/den of peak close since entry."""
        out = []
        for s in state.positions:
            c = state.close(s)
            peak = self.peaks.get(s)
            if c is not None and peak and c * den < peak * num:
                out.append(s)
        return out

    def _pacing_due(self, rel):
        return (rel >= self.PACE_FROM and self.orders_sent < self.PACE_MIN
                and rel % self.PACE_EVERY == 0)

    def _pace_rotate(self, state, ranked):
        """Rotate weakest holding into strongest non-held (trade count)."""
        if not ranked:
            return []
        want = [s for s, now, then in ranked if now > then][:1]
        if not want:
            want = [ranked[0][0]]
        sells = [s for s in state.positions if s not in want]
        if not sells and state.positions:
            def key(s):
                closes = self.history[s]
                lb = self._lookback()
                now, then = closes[-1], closes[-1 - lb]
                if now is None or then is None:
                    return RankKey(0, 1)
                return RankKey(now, then)
            weakest = min(state.positions, key=key)
            best_out = next((s for s, _, _ in ranked
                             if s not in state.positions), None)
            if best_out is None:
                return []
            sells = [weakest]
            want = [best_out]
        if sells:
            self.entering = [(s, state.equity * MAX_WEIGHT_BPS // BPS)
                             for s in want]
            return self._sells(state, sells)
        return self._buys(state, [(s, state.equity * MAX_WEIGHT_BPS // BPS)
                                  for s in want])

    def on_batch(self, state, batch):
        self._record(state)
        if state.warming_up:
            return []
        if self.first_seq is None:
            self.first_seq = state.seq
        rel = state.seq - self.first_seq
        orders = self.decide(state, rel)
        self.orders_sent += len(orders)
        return orders

    def decide(self, state, rel):
        raise NotImplementedError


class BuyHold(Base):
    def __init__(self):
        super().__init__()
        self.done = False

    def decide(self, state, rel):
        if self.done:
            return []
        priced = [e["symbol"] for e in state.hello["symbols"]
                  if state.close(e["symbol"]) is not None]
        if not priced:
            return []
        self.done = True
        n = min(len(priced), MAX_POS, MAX_ORDERS)
        slice_ = min(state.cash // n, MAX_WEIGHT_BPS * state.equity // BPS)
        if slice_ < MIN_NOTIONAL:
            return []
        return [{"side": "buy", "symbol": s,
                 "notional_quote_units": slice_,
                 "max_slippage_bps": 10_000} for s in priced[:n]]


class V0Prev(Base):
    """Replica of the previous solana-hourly entry (24-bar, top3, -9% stop)."""
    LOOKBACK = 24
    REBALANCE_EVERY = 8
    MAX_SLIP = 500
    PACE_FROM = 36
    PACE_MIN = 12
    PACE_EVERY = 4

    def decide(self, state, rel):
        stopped = [s for s, h in state.positions.items()
                   if state.value(s, h.qty) * 100 < h.cost * 91]
        if stopped:
            self.entering = "recheck"
            return self._sells(state, stopped)
        if self.entering is not None:
            want = self.entering
            self.entering = None
            if want != "recheck":
                return self._buys(state, want)
        n = len(next(iter(self.history.values())))
        if n <= 24:
            return []
        pacing = self._pacing_due(rel)
        if not pacing and rel % 8 != 0:
            return []
        ranked = self._ranked(24)
        if not ranked:
            return []
        want = [s for s, now, then in ranked[:3] if now > then]
        if pacing:
            return self._pace_rotate(state, ranked)
        sells = [s for s in state.positions if s not in want]
        targets = [(s, state.equity * MAX_WEIGHT_BPS // BPS) for s in want]
        # prev bot: equal slices of cash over incoming only; approximate
        # with top-up-to-cap targets (close enough as a control).
        if sells:
            self.entering = targets
            return self._sells(state, sells)
        return self._buys(state, targets)


class V1Top5(Base):
    """Full-investment momentum: top 5 positive, slices fill to 100%."""
    LOOKBACK = 12
    REBALANCE_EVERY = 6
    TOP_N = 5

    def decide(self, state, rel):
        stops = self._trailing_stops(state, 90, 100)
        if stops:
            self.entering = "recheck"
            return self._sells(state, stops)
        if self.entering is not None:
            want = self.entering
            self.entering = None
            if want != "recheck":
                return self._buys(state, want)
        if rel % self.REBALANCE_EVERY != 0 and not self._pacing_due(rel):
            return []
        ranked = self._ranked()
        if not ranked:
            return []
        if self._pacing_due(rel) and rel % self.REBALANCE_EVERY != 0:
            return self._pace_rotate(state, ranked)
        want = [s for s, now, then in ranked[:self.TOP_N] if now > then]
        sells = [s for s in state.positions if s not in want]
        if want:
            per = min(MAX_WEIGHT_BPS * state.equity // BPS,
                      state.equity // len(want))
            targets = [(s, per) for s in want]
        else:
            targets = []
        if sells:
            self.entering = targets
            return self._sells(state, sells)
        return self._buys(state, targets)


class V2BHPlus(Base):
    """Buy-and-hold start, then momentum exits + winner top-ups."""
    LOOKBACK = 12
    REBALANCE_EVERY = 6

    def __init__(self):
        super().__init__()
        self.seeded = False

    def decide(self, state, rel):
        if not self.seeded:
            priced = [e["symbol"] for e in state.hello["symbols"]
                      if state.close(e["symbol"]) is not None]
            if not priced:
                return []
            self.seeded = True
            n = min(len(priced), MAX_POS, MAX_ORDERS)
            slice_ = min(state.cash // n,
                         MAX_WEIGHT_BPS * state.equity // BPS)
            if slice_ < MIN_NOTIONAL:
                return []
            return [{"side": "buy", "symbol": s,
                     "notional_quote_units": slice_,
                     "max_slippage_bps": self.MAX_SLIP}
                    for s in priced[:n]]
        stops = self._trailing_stops(state, 92, 100)
        if stops:
            self.entering = "recheck"
            return self._sells(state, stops)
        if self.entering is not None:
            want = self.entering
            self.entering = None
            if want != "recheck":
                return self._buys(state, want)
        if rel % self.REBALANCE_EVERY != 0 and not self._pacing_due(rel):
            return []
        ranked = self._ranked()
        if not ranked:
            return []
        if self._pacing_due(rel) and rel % self.REBALANCE_EVERY != 0:
            return self._pace_rotate(state, ranked)
        rank_of = {s: i for i, (s, _, _) in enumerate(ranked)}
        mom = {s: (now, then) for s, now, then in ranked}
        # exit: momentum < -2% (now*100 < then*98)
        exits = [s for s in state.positions
                 if s in mom and mom[s][0] * 100 < mom[s][1] * 98]
        # drawdown de-risk: equity >=10% below peak -> also exit weakest half
        dd = self.eq_peak > 0 and state.equity * 100 < self.eq_peak * 90
        if dd and state.positions:
            held_ranked = sorted(state.positions,
                                 key=lambda s: rank_of.get(s, 99),
                                 reverse=True)
            extra = held_ranked[:max(1, len(held_ranked) // 2)]
            for s in extra:
                if s not in exits:
                    exits.append(s)
        # targets: top-3 positive -> cap; other positive holdings keep;
        # re-enter positive-momentum non-held up to 5 positions total.
        cap_val = MAX_WEIGHT_BPS * state.equity // BPS
        targets = []
        pos_count = 0
        for s, now, then in ranked:
            if now <= then:
                continue
            if pos_count < 3:
                targets.append((s, cap_val))
            elif s in state.positions and s not in exits:
                held_val = state.value(s, state.positions[s].qty)
                targets.append((s, held_val))  # keep, no top-up
            elif pos_count < 5:
                targets.append((s, state.equity // 5))
            pos_count += 1
        if exits:
            self.entering = targets
            return self._sells(state, exits)
        return self._buys(state, targets)


class V3VolScaled(Base):
    """Volatility-scaled momentum: rank ret/vol, top 4, inverse-vol size."""
    LOOKBACK = 12
    REBALANCE_EVERY = 8
    TOP_N = 4

    def decide(self, state, rel):
        stops = self._trailing_stops(state, 91, 100)
        if stops:
            self.entering = "recheck"
            return self._sells(state, stops)
        if self.entering is not None:
            want = self.entering
            self.entering = None
            if want != "recheck":
                return self._buys(state, want)
        if rel % self.REBALANCE_EVERY != 0 and not self._pacing_due(rel):
            return []
        lb = self._lookback()
        if lb < 3:
            return []
        ranked = self._ranked(lb)
        if not ranked:
            return []
        if self._pacing_due(rel) and rel % self.REBALANCE_EVERY != 0:
            return self._pace_rotate(state, ranked)
        scored = []
        for s, now, then in ranked:
            if now <= then:
                continue
            vol = max(self._vol_bps(s, lb), 1)
            scored.append((s, now, then, vol))

        def key(x):
            # (now-then)/then/vol compared exactly via cross-multiplication
            return _VolKey(x[1] - x[2], x[2], x[3])

        scored.sort(key=key, reverse=True)
        want = scored[:self.TOP_N]
        want_syms = [x[0] for x in want]
        sells = [s for s in state.positions if s not in want_syms]
        targets = []
        if want:
            inv = {x[0]: 10 ** 12 // x[3] for x in want}
            tot = sum(inv.values())
            cap_val = MAX_WEIGHT_BPS * state.equity // BPS
            for s in want_syms:
                targets.append((s, min(cap_val,
                                       state.equity * inv[s] // tot)))
        if sells:
            self.entering = targets
            return self._sells(state, sells)
        return self._buys(state, targets)


class _VolKey:
    __slots__ = ("ret_num", "then", "vol")

    def __init__(self, ret_num, then, vol):
        self.ret_num, self.then, self.vol = ret_num, then, vol

    def __lt__(self, other):
        return (self.ret_num * other.then * other.vol
                < other.ret_num * self.then * self.vol)

    def __eq__(self, other):
        return (self.ret_num * other.then * other.vol
                == other.ret_num * self.then * self.vol)


STRATEGIES = {
    "B&H": BuyHold, "V0prev": V0Prev, "V1top5": V1Top5,
    "V2bh+": V2BHPlus, "V3vol": V3VolScaled,
}


def load_bot():
    spec = importlib.util.spec_from_file_location(
        "bot_main", os.path.join(HERE, "main.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.on_batch


def run_suite(include_bot=False):
    dev = load_dev_cached()
    windows = {}
    for start in (0, 32, 64):
        windows[f"dev{start}"] = slice_bars(dev, start, 72)
    regimes = ["uptrend", "downtrend", "choppy", "moonshot", "crash_recover"]
    synth = {r: [synth_window(r, seed) for seed in range(5)] for r in regimes}
    names = list(STRATEGIES) + (["BOT"] if include_bot else [])

    def run_one(name, bars, warmup=0):
        if name == "BOT":
            fn = load_bot()
        else:
            fn = STRATEGIES[name]().on_batch
        return Sim(bars, warmup=warmup).run(fn)

    print("== dev 72-bar slices (net PnL USDC | margin vs B&H | maxDD% | trades) ==")
    dev_res = {}
    for wname, bars in windows.items():
        bh = run_one("B&H", bars)
        print(f"-- {wname}: B&H pnl={bh['pnl']:+.1f} dd={bh['mdd']:.1f} "
              f"trades={bh['trades']}")
        for name in names:
            if name == "B&H":
                continue
            r = run_one(name, bars)
            dev_res.setdefault(name, []).append(r["pnl"] - bh["pnl"])
            print(f"   {name:7s} pnl={r['pnl']:+8.1f} margin={r['pnl']-bh['pnl']:+8.1f} "
                  f"dd={r['mdd']:5.1f} trades={r['trades']:3d} fees={r['fees']:.1f}")
    print("\n== synthetic regimes (5 seeds: mean margin vs B&H | worst margin | mean pnl | maxDD max | trades min) ==")
    summary = {}
    for regime in regimes:
        bh_list = [run_one("B&H", b) for b in synth[regime]]
        bh_mean = sum(x["pnl"] for x in bh_list) / len(bh_list)
        print(f"-- {regime}: B&H mean pnl={bh_mean:+.1f}")
        for name in names:
            if name == "B&H":
                continue
            rs = [run_one(name, b) for b in synth[regime]]
            margins = [r["pnl"] - bh["pnl"] for r, bh in zip(rs, bh_list)]
            summary.setdefault(name, {})[regime] = margins
            print(f"   {name:7s} mean_margin={sum(margins)/len(margins):+8.1f} "
                  f"worst={min(margins):+8.1f} mean_pnl={sum(r['pnl'] for r in rs)/len(rs):+8.1f} "
                  f"dd_max={max(r['mdd'] for r in rs):5.1f} trades_min={min(r['trades'] for r in rs):3d}")
    print("\n== robustness: worst-regime mean margin (synthetic) / worst dev margin ==")
    for name in names:
        if name == "B&H":
            continue
        worst_regime = min(sum(v) / len(v) for v in summary[name].values())
        worst_seed = min(min(v) for v in summary[name].values())
        print(f"   {name:7s} worst_regime_mean_margin={worst_regime:+8.1f} "
              f"worst_seed_margin={worst_seed:+8.1f} "
              f"worst_dev_margin={min(dev_res[name]):+8.1f}")
    return summary




class V4SeedRotate(Base):
    """B&H seed + dual-momentum exits + ranked winner concentration.

    - Bar 0: buy every priced symbol equal-slice (matches B&H exposure).
    - Every 4 bars: exits need confirmed weakness (24-bar momentum < -3%
      AND 8-bar momentum < 0); cost stop -9%; lock-in trailing stop only
      after a +12% peak gain (sell below 93% of peak).
    - Concentration targets by 24-bar rank among symbols with positive
      8-bar momentum: ranks 1-3 -> 25% cap, rank 4 -> 15%, rank 5 -> 10%.
      Held symbols outside targets but not exit-confirmed are kept
      (hysteresis), never topped up.
    - Re-entry: non-held symbol with 8-bar momentum > +1% and 24-bar
      momentum > -2% buys to 15%.
    - Drawdown >= 12%: sell weakest half, pause top-ups until DD < 7%.
    """
    REBALANCE_EVERY = 4

    def __init__(self, seed=True):
        super().__init__()
        self.seed = seed
        self.seeded = False

    def _mom(self, s, lb):
        closes = self.history[s]
        lb = min(lb, len(closes) - 1)
        if lb < 3:
            return None
        now, then = closes[-1], closes[-1 - lb]
        if now is None or then is None:
            return None
        return (now, then)

    def decide(self, state, rel):
        if self.seed and not self.seeded:
            priced = [e["symbol"] for e in state.hello["symbols"]
                      if state.close(e["symbol"]) is not None]
            if not priced:
                return []
            self.seeded = True
            n = min(len(priced), MAX_POS, MAX_ORDERS)
            slice_ = min(state.cash // n,
                         MAX_WEIGHT_BPS * state.equity // BPS)
            if slice_ < MIN_NOTIONAL:
                return []
            return [{"side": "buy", "symbol": s,
                     "notional_quote_units": slice_,
                     "max_slippage_bps": self.MAX_SLIP}
                    for s in priced[:n]]
        # stops every bar
        stops = []
        for s, h in state.positions.items():
            c = state.close(s)
            if c is None:
                continue
            val = state.value(s, h.qty)
            if val * 100 < h.cost * 91:
                stops.append(s)
                continue
            peak = self.peaks.get(s)
            if peak and h.qty > 0:
                peak_val = state.value(s, h.qty, peak)
                if peak_val * 100 >= h.cost * 112 and c * 100 < peak * 93:
                    stops.append(s)
        if stops:
            self.entering = "recheck"
            return self._sells(state, stops)
        if self.entering is not None:
            want = self.entering
            self.entering = None
            if want != "recheck":
                return self._buys(state, want)
        if rel % self.REBALANCE_EVERY != 0 and not self._pacing_due(rel):
            return []
        ranked24 = self._ranked(min(24, len(next(iter(
            self.history.values()))) - 1))
        if not ranked24:
            return []
        if self._pacing_due(rel) and rel % self.REBALANCE_EVERY != 0:
            return self._pace_rotate(state, ranked24)
        mom8 = {s: self._mom(s, 8) for s in self.history}
        mom24 = {s: (now, then) for s, now, then in ranked24}
        # exits: confirmed weakness
        exits = []
        for s in state.positions:
            m24, m8 = mom24.get(s), mom8.get(s)
            if m24 and m8 and m24[0] * 100 < m24[1] * 97 and m8[0] < m8[1]:
                exits.append(s)
        dd_deep = self.eq_peak > 0 and state.equity * 100 < self.eq_peak * 88
        if dd_deep and state.positions:
            rank_of = {s: i for i, (s, _, _) in enumerate(ranked24)}
            held_ranked = sorted(state.positions,
                                 key=lambda s: rank_of.get(s, 99),
                                 reverse=True)
            for s in held_ranked[:max(1, len(held_ranked) // 2)]:
                if s not in exits:
                    exits.append(s)
        # targets
        cap_val = MAX_WEIGHT_BPS * state.equity // BPS
        weights = [cap_val, cap_val, cap_val,
                   state.equity * 15 // 100, state.equity * 10 // 100]
        targets = []
        slot = 0
        for s, now, then in ranked24:
            m8 = mom8.get(s)
            fast_pos = m8 is not None and m8[0] > m8[1]
            if s in state.positions and s not in exits:
                if fast_pos and slot < len(weights):
                    targets.append((s, weights[slot]))
                    slot += 1
                else:
                    targets.append((s, state.value(
                        s, state.positions[s].qty)))  # keep
            elif s not in state.positions and s not in exits:
                # re-entry / fresh entry
                if (m8 is not None and m8[0] * 100 > m8[1] * 101
                        and now * 100 > then * 98):
                    if slot < len(weights):
                        targets.append((s, weights[slot]))
                        slot += 1
                    else:
                        targets.append((s, state.equity * 15 // 100))
        if dd_deep:
            targets = [(s, state.value(s, state.positions[s].qty))
                       for s in state.positions if s not in exits]
        if exits:
            self.entering = targets
            return self._sells(state, exits)
        return self._buys(state, targets)


class V5DualMom(Base):
    """V1 with 24-bar ranking, dual-momentum entry filter, cost stop."""
    LOOKBACK = 24
    REBALANCE_EVERY = 6
    TOP_N = 5

    def _mom(self, s, lb):
        closes = self.history[s]
        lb = min(lb, len(closes) - 1)
        if lb < 3:
            return None
        now, then = closes[-1], closes[-1 - lb]
        if now is None or then is None:
            return None
        return (now, then)

    def decide(self, state, rel):
        stops = [s for s, h in state.positions.items()
                 if state.value(s, h.qty) * 100 < h.cost * 91]
        if stops:
            self.entering = "recheck"
            return self._sells(state, stops)
        if self.entering is not None:
            want = self.entering
            self.entering = None
            if want != "recheck":
                return self._buys(state, want)
        if rel % self.REBALANCE_EVERY != 0 and not self._pacing_due(rel):
            return []
        ranked = self._ranked()
        if not ranked:
            return []
        if self._pacing_due(rel) and rel % self.REBALANCE_EVERY != 0:
            return self._pace_rotate(state, ranked)
        want = []
        for s, now, then in ranked[:self.TOP_N]:
            m8 = self._mom(s, 8)
            if now > then and m8 is not None and m8[0] > m8[1]:
                want.append(s)
        # hysteresis: keep held symbols still in top-6 with 24-bar > -1%
        keep = [s for s in state.positions
                if s not in want
                and any(s == r[0] and r[1] * 100 > r[2] * 99
                        for r in ranked[:6])]
        sells = [s for s in state.positions
                 if s not in want and s not in keep]
        targets = []
        if want:
            per = min(MAX_WEIGHT_BPS * state.equity // BPS,
                      state.equity // len(want))
            targets = [(s, per) for s in want]
        targets += [(s, state.value(s, state.positions[s].qty))
                    for s in keep]
        if sells:
            self.entering = targets
            return self._sells(state, sells)
        return self._buys(state, targets)


STRATEGIES.update({
    "V4seed": V4SeedRotate,
    "V4noseed": lambda: V4SeedRotate(seed=False),
    "V5dual": V5DualMom,
})



class V6Final(Base):
    """Seed + two-speed momentum + breadth-scaled concentration.

    - Bar 0 seed: equal slice of every priced symbol (B&H parity).
    - Every 4 bars: exits on confirmed weakness (24-bar < -2.5% and
      8-bar < 0), fast crash exit (8-bar < -4%), cost stop -9% (any
      bar), lock-in trailing after +12% peak gain (below 93% of peak).
    - Targets: 24-bar-positive and 8-bar-positive symbols by 24-bar
      rank, weights 25/25/25/15/10%. Held symbols with 24-bar > -1%
      outside the target set are kept (hysteresis).
    - Re-entry: 24-bar > 0 and 8-bar > +0.5%, or broad recovery
      (12-bar > +2%, 8-bar > 0, breadth8 >= 4).
    - Breadth24 <= 2 caps gross target exposure at 50%.
    - Drawdown >= 12%: sell weakest half, pause entries until
      breadth8 >= 4.
    """
    REBALANCE_EVERY = 4

    def __init__(self):
        super().__init__()
        self.seeded = False

    def _mom(self, s, lb):
        closes = self.history[s]
        lb = min(lb, len(closes) - 1)
        if lb < 3:
            return None
        now, then = closes[-1], closes[-1 - lb]
        if now is None or then is None:
            return None
        return (now, then)

    def decide(self, state, rel):
        if not self.seeded:
            priced = [e["symbol"] for e in state.hello["symbols"]
                      if state.close(e["symbol"]) is not None]
            if not priced:
                return []
            self.seeded = True
            n = min(len(priced), MAX_POS, MAX_ORDERS)
            slice_ = min(state.cash // n,
                         MAX_WEIGHT_BPS * state.equity // BPS)
            if slice_ < MIN_NOTIONAL:
                return []
            return [{"side": "buy", "symbol": s,
                     "notional_quote_units": slice_,
                     "max_slippage_bps": self.MAX_SLIP}
                    for s in priced[:n]]
        stops = []
        for s, h in state.positions.items():
            c = state.close(s)
            if c is None:
                continue
            if state.value(s, h.qty) * 100 < h.cost * 91:
                stops.append(s)
                continue
            peak = self.peaks.get(s)
            if peak and state.value(s, h.qty, peak) * 100 >= h.cost * 112 \
                    and c * 100 < peak * 93:
                stops.append(s)
        if stops:
            self.entering = "recheck"
            return self._sells(state, stops)
        if self.entering is not None:
            want = self.entering
            self.entering = None
            if want != "recheck":
                return self._buys(state, want)
        if rel % self.REBALANCE_EVERY != 0 and not self._pacing_due(rel):
            return []
        n_hist = len(next(iter(self.history.values())))
        ranked24 = self._ranked(min(24, n_hist - 1))
        if not ranked24:
            return []
        if self._pacing_due(rel) and rel % self.REBALANCE_EVERY != 0:
            return self._pace_rotate(state, ranked24)
        mom24 = {s: (now, then) for s, now, then in ranked24}
        mom8 = {s: self._mom(s, 8) for s in self.history}
        mom12 = {s: self._mom(s, 12) for s in self.history}
        breadth24 = sum(1 for now, then in mom24.values() if now > then)
        breadth8 = sum(1 for m in mom8.values() if m and m[0] > m[1])
        exits = []
        for s in state.positions:
            m24, m8 = mom24.get(s), mom8.get(s)
            if m8 and m8[0] * 100 < m8[1] * 96:
                exits.append(s)
            elif m24 and m8 and m24[0] * 1000 < m24[1] * 975 \
                    and m8[0] < m8[1]:
                exits.append(s)
        dd_deep = self.eq_peak > 0 and state.equity * 100 < self.eq_peak * 88
        if dd_deep and state.positions:
            rank_of = {s: i for i, (s, _, _) in enumerate(ranked24)}
            held_ranked = sorted(state.positions,
                                 key=lambda s: rank_of.get(s, 99),
                                 reverse=True)
            for s in held_ranked[:max(1, len(held_ranked) // 2)]:
                if s not in exits:
                    exits.append(s)
        cap_val = MAX_WEIGHT_BPS * state.equity // BPS
        weights = [cap_val, cap_val, cap_val,
                   state.equity * 15 // 100, state.equity * 10 // 100]
        if breadth24 <= 2:
            weights = [w // 2 for w in weights]
        entries_paused = dd_deep and breadth8 < 4
        targets = []
        slot = 0
        for s, now, then in ranked24:
            m8, m12 = mom8.get(s), mom12.get(s)
            held = s in state.positions and s not in exits
            strong = now > then and m8 is not None and m8[0] > m8[1]
            if held:
                if strong and slot < len(weights):
                    targets.append((s, weights[slot]))
                    slot += 1
                elif now * 100 > then * 99:
                    targets.append((s, state.value(
                        s, state.positions[s].qty)))
                # else: 24-bar < -1% but not exit-confirmed: keep silently
                else:
                    targets.append((s, state.value(
                        s, state.positions[s].qty)))
            elif s not in state.positions and not entries_paused:
                reenter = (now > then and m8 is not None
                           and m8[0] * 1000 > m8[1] * 1005) or (
                    m12 is not None and m12[0] * 100 > m12[1] * 102
                    and m8 is not None and m8[0] > m8[1] and breadth8 >= 4)
                if reenter and slot < len(weights):
                    targets.append((s, weights[slot]))
                    slot += 1
        if exits:
            self.entering = targets
            return self._sells(state, exits)
        return self._buys(state, targets)


STRATEGIES["V6final"] = V6Final



class V7CondSeed(Base):
    """V6 with conditional seed + rank-only top-ups + no fast exit.

    - Seed at rel 4 only if 4-bar breadth >= 4 (market rising); else
      start from cash and enter via momentum targets.
    - Exits: 24-bar < -2.5% and 8-bar < 0; cost stop -9%; lock-in
      trailing after +12% peak gain.
    - Top-ups by 24-bar rank alone (no 8-bar gate for held symbols):
      ranks 1-3 -> 25% cap, 4 -> 15%, 5 -> 10%, 24-bar positive only.
    - Fresh entries: 24-bar > 0 and 8-bar > +0.5%, or broad recovery
      (12-bar > +2%, 8-bar > 0, breadth8 >= 4).
    - Breadth24 <= 2 halves target weights; DD >= 12% de-risks.
    """
    REBALANCE_EVERY = 4

    def __init__(self):
        super().__init__()
        self.seed_decided = False

    def _mom(self, s, lb):
        closes = self.history[s]
        lb = min(lb, len(closes) - 1)
        if lb < 3:
            return None
        now, then = closes[-1], closes[-1 - lb]
        if now is None or then is None:
            return None
        return (now, then)

    def decide(self, state, rel):
        if not self.seed_decided and rel >= 4 and not state.positions:
            self.seed_decided = True
            breadth4 = 0
            priced = []
            for e in state.hello["symbols"]:
                s = e["symbol"]
                if state.close(s) is not None:
                    priced.append(s)
                    m = self._mom(s, 4)
                    if m and m[0] > m[1]:
                        breadth4 += 1
            if breadth4 >= 4 and priced:
                n = min(len(priced), MAX_POS, MAX_ORDERS)
                slice_ = min(state.cash // n,
                             MAX_WEIGHT_BPS * state.equity // BPS)
                if slice_ >= MIN_NOTIONAL:
                    return [{"side": "buy", "symbol": s,
                             "notional_quote_units": slice_,
                             "max_slippage_bps": self.MAX_SLIP}
                            for s in priced[:n]]
        stops = []
        for s, h in state.positions.items():
            c = state.close(s)
            if c is None:
                continue
            if state.value(s, h.qty) * 100 < h.cost * 91:
                stops.append(s)
                continue
            peak = self.peaks.get(s)
            if peak and state.value(s, h.qty, peak) * 100 >= h.cost * 112 \
                    and c * 100 < peak * 93:
                stops.append(s)
        if stops:
            self.entering = "recheck"
            return self._sells(state, stops)
        if self.entering is not None:
            want = self.entering
            self.entering = None
            if want != "recheck":
                return self._buys(state, want)
        if rel % self.REBALANCE_EVERY != 0 and not self._pacing_due(rel):
            return []
        n_hist = len(next(iter(self.history.values())))
        ranked24 = self._ranked(min(24, n_hist - 1))
        if not ranked24:
            return []
        if self._pacing_due(rel) and rel % self.REBALANCE_EVERY != 0:
            return self._pace_rotate(state, ranked24)
        mom24 = {s: (now, then) for s, now, then in ranked24}
        mom8 = {s: self._mom(s, 8) for s in self.history}
        mom12 = {s: self._mom(s, 12) for s in self.history}
        breadth24 = sum(1 for now, then in mom24.values() if now > then)
        breadth8 = sum(1 for m in mom8.values() if m and m[0] > m[1])
        exits = []
        for s in state.positions:
            m24, m8 = mom24.get(s), mom8.get(s)
            if m24 and m8 and m24[0] * 1000 < m24[1] * 975 and m8[0] < m8[1]:
                exits.append(s)
        dd_deep = self.eq_peak > 0 and state.equity * 100 < self.eq_peak * 88
        if dd_deep and state.positions:
            rank_of = {s: i for i, (s, _, _) in enumerate(ranked24)}
            held_ranked = sorted(state.positions,
                                 key=lambda s: rank_of.get(s, 99),
                                 reverse=True)
            for s in held_ranked[:max(1, len(held_ranked) // 2)]:
                if s not in exits:
                    exits.append(s)
        cap_val = MAX_WEIGHT_BPS * state.equity // BPS
        weights = [cap_val, cap_val, cap_val,
                   state.equity * 15 // 100, state.equity * 10 // 100]
        if breadth24 <= 2:
            weights = [w // 2 for w in weights]
        entries_paused = dd_deep and breadth8 < 4
        targets = []
        slot = 0
        for s, now, then in ranked24:
            m8, m12 = mom8.get(s), mom12.get(s)
            held = s in state.positions and s not in exits
            if held:
                if now > then and slot < len(weights):
                    targets.append((s, weights[slot]))
                    slot += 1
                else:
                    targets.append((s, state.value(
                        s, state.positions[s].qty)))
            elif s not in state.positions and not entries_paused:
                reenter = (now > then and m8 is not None
                           and m8[0] * 1000 > m8[1] * 1005) or (
                    m12 is not None and m12[0] * 100 > m12[1] * 102
                    and m8 is not None and m8[0] > m8[1] and breadth8 >= 4)
                if reenter and slot < len(weights):
                    targets.append((s, weights[slot]))
                    slot += 1
        if exits:
            self.entering = targets
            return self._sells(state, exits)
        return self._buys(state, targets)


STRATEGIES["V7cond"] = V7CondSeed



class V8Rotate(V7CondSeed):
    """V7 + strong-market rotation: when breadth24>=5 and breadth8>=4,
    sell held symbols outside the top-5 positive set to fund winner
    concentration (25/25/25/15/10). Weak markets keep V7 hysteresis."""

    def decide(self, state, rel):
        # reuse V7 until target computation by temporarily flagging
        return self._decide8(state, rel)

    SEED_REL = 4
    SEED_LB = 4
    SEED_GATE = 4
    STRONG_TOP4 = False

    def _decide8(self, state, rel):
        if not self.seed_decided and rel >= self.SEED_REL and not state.positions:
            self.seed_decided = True
            breadth4 = 0
            priced = []
            for e in state.hello["symbols"]:
                s = e["symbol"]
                if state.close(s) is not None:
                    priced.append(s)
                    m = self._mom(s, self.SEED_LB)
                    if m and m[0] > m[1]:
                        breadth4 += 1
            if breadth4 >= self.SEED_GATE and priced:
                n = min(len(priced), MAX_POS, MAX_ORDERS)
                slice_ = min(state.cash // n,
                             MAX_WEIGHT_BPS * state.equity // BPS)
                if slice_ >= MIN_NOTIONAL:
                    return [{"side": "buy", "symbol": s,
                             "notional_quote_units": slice_,
                             "max_slippage_bps": self.MAX_SLIP}
                            for s in priced[:n]]
        stops = []
        for s, h in state.positions.items():
            c = state.close(s)
            if c is None:
                continue
            if state.value(s, h.qty) * 100 < h.cost * 91:
                stops.append(s)
                continue
            peak = self.peaks.get(s)
            if peak and state.value(s, h.qty, peak) * 100 >= h.cost * 112 \
                    and c * 100 < peak * 93:
                stops.append(s)
        if stops:
            self.entering = "recheck"
            return self._sells(state, stops)
        if self.entering is not None:
            want = self.entering
            self.entering = None
            if want != "recheck":
                return self._buys(state, want)
        if rel % self.REBALANCE_EVERY != 0 and not self._pacing_due(rel):
            return []
        n_hist = len(next(iter(self.history.values())))
        ranked24 = self._ranked(min(24, n_hist - 1))
        if not ranked24:
            return []
        if self._pacing_due(rel) and rel % self.REBALANCE_EVERY != 0:
            return self._pace_rotate(state, ranked24)
        mom24 = {s: (now, then) for s, now, then in ranked24}
        mom8 = {s: self._mom(s, 8) for s in self.history}
        mom12 = {s: self._mom(s, 12) for s in self.history}
        breadth24 = sum(1 for now, then in mom24.values() if now > then)
        breadth8 = sum(1 for m in mom8.values() if m and m[0] > m[1])
        strong = breadth24 >= 5 and breadth8 >= 4
        top5 = [s for s, now, then in ranked24 if now > then][:5]
        exits = []
        for s in state.positions:
            m24, m8 = mom24.get(s), mom8.get(s)
            if m24 and m8 and m24[0] * 1000 < m24[1] * 975 and m8[0] < m8[1]:
                exits.append(s)
            elif strong and s not in top5:
                exits.append(s)
        dd_deep = self.eq_peak > 0 and state.equity * 100 < self.eq_peak * 88
        if dd_deep and state.positions:
            rank_of = {s: i for i, (s, _, _) in enumerate(ranked24)}
            held_ranked = sorted(state.positions,
                                 key=lambda s: rank_of.get(s, 99),
                                 reverse=True)
            for s in held_ranked[:max(1, len(held_ranked) // 2)]:
                if s not in exits:
                    exits.append(s)
        cap_val = MAX_WEIGHT_BPS * state.equity // BPS
        weights = [cap_val, cap_val, cap_val,
                   state.equity * 15 // 100, state.equity * 10 // 100]
        if strong and self.STRONG_TOP4:
            weights = [cap_val, cap_val, cap_val, cap_val]
        if breadth24 <= 2:
            weights = [w // 2 for w in weights]
        entries_paused = dd_deep and breadth8 < 4
        targets = []
        slot = 0
        for s, now, then in ranked24:
            m8, m12 = mom8.get(s), mom12.get(s)
            held = s in state.positions and s not in exits
            if held:
                if now > then and slot < len(weights):
                    targets.append((s, weights[slot]))
                    slot += 1
                else:
                    targets.append((s, state.value(
                        s, state.positions[s].qty)))
            elif s not in state.positions and not entries_paused:
                reenter = (now > then and m8 is not None
                           and m8[0] * 1000 > m8[1] * 1005) or (
                    m12 is not None and m12[0] * 100 > m12[1] * 102
                    and m8 is not None and m8[0] > m8[1] and breadth8 >= 4)
                if strong:
                    reenter = s in top5
                if reenter and slot < len(weights):
                    targets.append((s, weights[slot]))
                    slot += 1
        if exits:
            self.entering = targets
            return self._sells(state, exits)
        return self._buys(state, targets)


STRATEGIES["V8rot"] = V8Rotate



class V9Seed0(V8Rotate):
    """V8 with immediate bar-0 seed (no breadth gate)."""

    def _decide8(self, state, rel):
        if not self.seed_decided and not state.positions:
            priced = [e["symbol"] for e in state.hello["symbols"]
                      if state.close(e["symbol"]) is not None]
            if priced:
                self.seed_decided = True
                n = min(len(priced), MAX_POS, MAX_ORDERS)
                slice_ = min(state.cash // n,
                             MAX_WEIGHT_BPS * state.equity // BPS)
                if slice_ >= MIN_NOTIONAL:
                    return [{"side": "buy", "symbol": s,
                             "notional_quote_units": slice_,
                             "max_slippage_bps": self.MAX_SLIP}
                            for s in priced[:n]]
        return super()._decide8(state, rel)


class V9Seed2(V8Rotate):
    """V8 with seed at rel 2 gated on 2-bar breadth >= 4."""

    def _decide8(self, state, rel):
        if not self.seed_decided and rel >= 3 and not state.positions:
            self.seed_decided = True
            breadth = 0
            priced = []
            for e in state.hello["symbols"]:
                s = e["symbol"]
                if state.close(s) is not None:
                    priced.append(s)
                    m = self._mom(s, 3)
                    if m and m[0] > m[1]:
                        breadth += 1
            if breadth >= 4 and priced:
                n = min(len(priced), MAX_POS, MAX_ORDERS)
                slice_ = min(state.cash // n,
                             MAX_WEIGHT_BPS * state.equity // BPS)
                if slice_ >= MIN_NOTIONAL:
                    return [{"side": "buy", "symbol": s,
                             "notional_quote_units": slice_,
                             "max_slippage_bps": self.MAX_SLIP}
                            for s in priced[:n]]
        return super()._decide8(state, rel)


STRATEGIES["V9seed0"] = V9Seed0
STRATEGIES["V9seed2"] = V9Seed2



class V10a(V8Rotate):
    SEED_REL = 3
    SEED_LB = 3
    SEED_GATE = 3


class V10b(V8Rotate):
    SEED_REL = 3
    SEED_LB = 3
    SEED_GATE = 4
    STRONG_TOP4 = True


STRATEGIES["V10a"] = V10a
STRATEGIES["V10b"] = V10b



class V11(V8Rotate):
    """V9seed2 + 90% seed (cash reserve for instant top-ups) + late
    seed chance at rel 8 when 8-bar breadth >= 5."""
    SEED_REL = 3
    SEED_LB = 3
    SEED_GATE = 4

    def _seed_orders(self, state, priced, frac_num=90):
        n = min(len(priced), MAX_POS, MAX_ORDERS)
        slice_ = min(state.cash * frac_num // 100 // n,
                     MAX_WEIGHT_BPS * state.equity // BPS)
        if slice_ < MIN_NOTIONAL:
            return []
        return [{"side": "buy", "symbol": s,
                 "notional_quote_units": slice_,
                 "max_slippage_bps": self.MAX_SLIP}
                for s in priced[:n]]

    def _decide8(self, state, rel):
        if not state.positions and state.cash == CAPITAL:
            priced = [e["symbol"] for e in state.hello["symbols"]
                      if state.close(e["symbol"]) is not None]
            if not self.seed_decided and rel >= 3:
                self.seed_decided = True
                breadth = sum(1 for s in priced
                              if (m := self._mom(s, 3)) and m[0] > m[1])
                if breadth >= 4 and priced:
                    return self._seed_orders(state, priced)
            if self.seed_decided and rel >= 8 and not getattr(
                    self, "_late_tried", False):
                self._late_tried = True
                breadth8 = sum(1 for s in priced
                               if (m := self._mom(s, 8)) and m[0] > m[1])
                if breadth8 >= 5 and priced:
                    return self._seed_orders(state, priced)
        # fall through to V8 logic with its seed block disabled
        self.seed_decided = True
        return super()._decide8(state, rel)


STRATEGIES["V11"] = V11

if __name__ == "__main__":
    run_suite(include_bot="--bot" in sys.argv)
