"""Backtest engines.

Execution model (shared contract, enforced by tests)
---------------------------------------------------
* A strategy emits, for every bar i, information known at bar i's CLOSE:
    entry[i]  in {-1, 0, +1}   open a short/long at the NEXT bar's open
    stop[i]   stop distance in price units (> 0) for a trade opened from bar i
    target[i] target distance in price units (NaN = no target)
    exit[i]   True = close any open position at the NEXT bar's open
  plus a scalar max_bars (time exit: close at next open once held >= max_bars).
* Entry fills at open[i+1], adjusted for spread + slippage; fee on notional.
* Stop / target are checked on every bar from the entry bar on. A gap through
  the level fills at the open. If stop and target are both inside one bar, the
  STOP is assumed to fill first (conservative).
* Flat by session close: an open position is closed at the close of the last bar
  of its UTC day. Entries are not allowed into the last bar of a session or into
  the next day.
* Size: risk RISK_PER_TRADE of current (realised) equity over the stop distance,
  capped at MAX_LEVERAGE x equity notional.
* Shorts pay a borrow fee per bar held (spot margin).

Two engines implement the contract independently:
  run_fast()  - numba-compiled array loop, used for screening thousands of trials
  run_event() - object-based event-driven broker/portfolio, used to re-verify
They must agree (tests/test_engine.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numba as nb
import numpy as np
import pandas as pd

from . import config as C

RUIN_SHARPE = -10.0   # sentinel score for an account whose equity reached zero

REASONS = {0: "stop", 1: "target", 2: "signal", 3: "time", 4: "session_close"}


@dataclass
class Signals:
    entry: np.ndarray                  # int8
    stop: np.ndarray                   # float64, price units
    target: np.ndarray                 # float64, price units or NaN
    exit: np.ndarray | None = None     # bool
    max_bars: int = 10**9


@dataclass
class Market:
    """Bar arrays plus session bookkeeping, built once per (symbol, bar, period)."""
    ts: pd.DatetimeIndex
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray
    day: np.ndarray          # int day id
    last_bar: np.ndarray     # bool: last bar of its UTC session
    can_trade: np.ndarray    # bool: entries allowed from a signal on this bar
    symbol: str = ""
    bar: str = ""
    df: pd.DataFrame | None = None

    @property
    def n(self):
        return len(self.o)


def make_market(df: pd.DataFrame, bad_days: set | None = None) -> Market:
    ts = pd.DatetimeIndex(df.ts).as_unit("ns")   # explicit resolution: parquet loads as ms
    day = (ts.normalize().asi8 // (86400 * 10**9)).astype(np.int64)
    nxt_day = np.r_[day[1:], -1]
    last_bar = nxt_day != day
    can = (df.volume.to_numpy() > 0)
    if bad_days:
        bd = np.array([d.value // (86400 * 10**9) for d in bad_days], dtype=np.int64)
        can &= ~np.isin(day, bd)
    return Market(ts=ts, o=df.open.to_numpy(float), h=df.high.to_numpy(float),
                  l=df.low.to_numpy(float), c=df.close.to_numpy(float),
                  v=df.volume.to_numpy(float), day=day, last_bar=last_bar,
                  can_trade=can, symbol=df.attrs.get("symbol", ""),
                  bar=df.attrs.get("bar", ""), df=df)


def _bar_minutes(m: Market) -> float:
    return {"1m": 1.0, "5m": 5.0}.get(m.bar, 5.0)


def _cost_args(m: Market, costs: C.CostModel):
    tick = C.TICK_SIZE.get(m.symbol, 0.01)
    borrow_per_bar = C.SHORT_BORROW_DAILY * _bar_minutes(m) / 1440.0
    return (costs.multiplier * costs.taker_fee,
            costs.multiplier * costs.half_spread,
            costs.multiplier * costs.slippage_pct,
            costs.multiplier * costs.slippage_ticks * tick,
            costs.multiplier * borrow_per_bar)


# ============================================================================ fast engine
@nb.njit(cache=True)
def _fill_px(px, side, half_spread, slip_pct, slip_abs):
    """side=+1 buy, -1 sell. Returns the price actually paid/received."""
    adj = half_spread + max(slip_pct, slip_abs / px)
    return px * (1.0 + side * adj)


@nb.njit(cache=True)
def _run_fast(o, h, l, c, day, last_bar, can_trade, entry, stop, target, exit_sig,
              max_bars, capital, risk, max_lev, fee, half_spread, slip_pct, slip_abs,
              borrow_per_bar):
    n = o.shape[0]
    cap = n + 1          # at most one trade can close per bar
    t_ent = np.empty(cap, np.int64); t_ex = np.empty(cap, np.int64)
    t_side = np.empty(cap, np.int8); t_qty = np.empty(cap)
    t_epx = np.empty(cap); t_xpx = np.empty(cap)        # raw (pre-cost) prices
    t_gross = np.empty(cap); t_cost = np.empty(cap); t_reason = np.empty(cap, np.int8)
    t_eq = np.empty(cap)
    k = 0
    equity = capital
    pos = 0
    qty = 0.0; e_raw = 0.0; e_fill = 0.0; s_lvl = 0.0; t_lvl = np.nan
    e_idx = 0; held = 0
    pend_entry = 0; pend_stop = 0.0; pend_tgt = np.nan
    pend_exit = False
    pend_reason = 2
    in_pos = np.zeros(n, np.bool_)

    for j in range(n):
        # ---- 1. orders queued at previous close execute at this open
        if pos != 0 and pend_exit:
            x_raw = o[j]
            reason = pend_reason
            x_fill = _fill_px(x_raw, -pos, half_spread, slip_pct, slip_abs)
            gross = pos * qty * (x_raw - e_raw)
            net = pos * qty * (x_fill - e_fill) - fee * qty * (e_fill + x_fill)
            if pos < 0:
                net -= borrow_per_bar * held * qty * e_raw
            t_ent[k] = e_idx; t_ex[k] = j; t_side[k] = pos; t_qty[k] = qty
            t_epx[k] = e_raw; t_xpx[k] = x_raw; t_gross[k] = gross
            t_cost[k] = gross - net; t_reason[k] = reason
            equity += net; t_eq[k] = equity; k += 1
            pos = 0
        pend_exit = False
        if pos == 0 and pend_entry != 0:
            e_raw = o[j]
            side = pend_entry
            q = equity * risk / pend_stop
            qmax = equity * max_lev / e_raw
            if q > qmax:
                q = qmax
            if q > 0:
                pos = side; qty = q; e_idx = j; held = 0
                e_fill = _fill_px(e_raw, side, half_spread, slip_pct, slip_abs)
                s_lvl = e_raw - side * pend_stop
                t_lvl = e_raw + side * pend_tgt  # NaN stays NaN
        pend_entry = 0

        # ---- 2. intrabar stop / target
        if pos != 0:
            held += 1
            in_pos[j] = True
            x_raw = np.nan; reason = -1
            if pos > 0:
                if o[j] <= s_lvl:
                    x_raw = o[j]; reason = 0
                elif l[j] <= s_lvl:
                    x_raw = s_lvl; reason = 0
                elif not np.isnan(t_lvl) and o[j] >= t_lvl:
                    x_raw = o[j]; reason = 1
                elif not np.isnan(t_lvl) and h[j] >= t_lvl:
                    x_raw = t_lvl; reason = 1
            else:
                if o[j] >= s_lvl:
                    x_raw = o[j]; reason = 0
                elif h[j] >= s_lvl:
                    x_raw = s_lvl; reason = 0
                elif not np.isnan(t_lvl) and o[j] <= t_lvl:
                    x_raw = o[j]; reason = 1
                elif not np.isnan(t_lvl) and l[j] <= t_lvl:
                    x_raw = t_lvl; reason = 1
            # ---- 3. session close
            if reason < 0 and last_bar[j]:
                x_raw = c[j]; reason = 4
            if reason >= 0:
                x_fill = _fill_px(x_raw, -pos, half_spread, slip_pct, slip_abs)
                gross = pos * qty * (x_raw - e_raw)
                net = pos * qty * (x_fill - e_fill) - fee * qty * (e_fill + x_fill)
                if pos < 0:
                    net -= borrow_per_bar * held * qty * e_raw
                t_ent[k] = e_idx; t_ex[k] = j; t_side[k] = pos; t_qty[k] = qty
                t_epx[k] = e_raw; t_xpx[k] = x_raw; t_gross[k] = gross
                t_cost[k] = gross - net; t_reason[k] = reason
                equity += net; t_eq[k] = equity; k += 1
                pos = 0

        # ---- 4. decisions at this bar's close (only info up to and including bar j)
        if pos != 0:
            if exit_sig[j]:
                pend_exit = True; pend_reason = 2
            elif held >= max_bars:
                pend_exit = True; pend_reason = 3
        elif entry[j] != 0 and j + 1 < n and can_trade[j] and not last_bar[j] \
                and day[j + 1] == day[j] and not last_bar[j + 1] \
                and stop[j] > 0 and not np.isnan(stop[j]):
            pend_entry = entry[j]; pend_stop = stop[j]; pend_tgt = target[j]

    return (t_ent[:k], t_ex[:k], t_side[:k], t_qty[:k], t_epx[:k], t_xpx[:k],
            t_gross[:k], t_cost[:k], t_reason[:k], t_eq[:k], in_pos)


def _norm_signals(m: Market, s: Signals):
    n = m.n
    entry = np.asarray(s.entry, dtype=np.int8)
    stop = np.asarray(s.stop, dtype=np.float64)
    target = np.asarray(s.target, dtype=np.float64) if s.target is not None else np.full(n, np.nan)
    ex = np.asarray(s.exit, dtype=np.bool_) if s.exit is not None else np.zeros(n, np.bool_)
    if np.isscalar(stop) or stop.ndim == 0:
        stop = np.full(n, float(stop))
    assert len(entry) == len(stop) == len(target) == len(ex) == n
    return entry, stop, target, ex


def run_fast(m: Market, s: Signals, costs: C.CostModel = C.DEFAULT_COSTS,
             capital: float = C.STARTING_CAPITAL, risk: float = C.RISK_PER_TRADE) -> "Result":
    entry, stop, target, ex = _norm_signals(m, s)
    out = _run_fast(m.o, m.h, m.l, m.c, m.day, m.last_bar, m.can_trade, entry, stop,
                    target, ex, int(min(s.max_bars, 10**9)), capital, risk, C.MAX_LEVERAGE,
                    *_cost_args(m, costs))
    trades = pd.DataFrame({
        "entry_i": out[0], "exit_i": out[1], "side": out[2], "qty": out[3],
        "entry_px": out[4], "exit_px": out[5], "gross": out[6], "cost": out[7],
        "reason": out[8], "equity": out[9]})
    trades["net"] = trades.gross - trades.cost
    return Result(m, trades, out[10], capital)


# ============================================================================ event engine
@dataclass
class _Order:
    kind: str        # "market"
    side: int        # +1 buy / -1 sell
    tag: str         # "entry" / "exit"
    stop_dist: float = np.nan
    tgt_dist: float = np.nan
    reason: int = 2


@dataclass
class _Position:
    side: int
    qty: float
    entry_raw: float
    entry_fill: float
    entry_i: int
    stop_px: float
    tgt_px: float
    bars_held: int = 0


class EventBroker:
    """Independent bar-by-bar broker: queues market orders at a bar's close and
    executes them at the next open; manages resting stop/target orders."""

    def __init__(self, m: Market, costs: C.CostModel, capital: float, risk: float):
        self.m = m
        self.fee, self.hs, self.sp, self.sa, self.borrow = _cost_args(m, costs)
        self.cash = capital
        self.risk = risk
        self.pos: _Position | None = None
        self.queue: list[_Order] = []
        self.trades: list[dict] = []
        self.in_pos = np.zeros(m.n, bool)

    def _px(self, raw, side):
        return raw * (1 + side * (self.hs + max(self.sp, self.sa / raw)))

    def _close(self, i, raw, reason):
        p = self.pos
        fill = self._px(raw, -p.side)
        gross = p.side * p.qty * (raw - p.entry_raw)
        fees = self.fee * p.qty * (p.entry_fill + fill)
        borrow = self.borrow * p.bars_held * p.qty * p.entry_raw if p.side < 0 else 0.0
        net = p.side * p.qty * (fill - p.entry_fill) - fees - borrow
        self.cash += net
        self.trades.append(dict(entry_i=p.entry_i, exit_i=i, side=p.side, qty=p.qty,
                                entry_px=p.entry_raw, exit_px=raw, gross=gross,
                                cost=gross - net, reason=reason, equity=self.cash))
        self.pos = None

    def on_open(self, i):
        m = self.m
        q, self.queue = self.queue, []
        for od in q:
            if od.tag == "exit" and self.pos is not None:
                self._close(i, m.o[i], od.reason)
            elif od.tag == "entry" and self.pos is None:
                raw = m.o[i]
                qty = min(self.cash * self.risk / od.stop_dist, self.cash * C.MAX_LEVERAGE / raw)
                if qty <= 0:
                    continue
                self.pos = _Position(od.side, qty, raw, self._px(raw, od.side), i,
                                     raw - od.side * od.stop_dist, raw + od.side * od.tgt_dist)

    def on_bar_range(self, i):
        m, p = self.m, self.pos
        if p is None:
            return
        p.bars_held += 1
        self.in_pos[i] = True
        has_t = not np.isnan(p.tgt_px)
        if p.side > 0:
            stop_hit = m.l[i] <= p.stop_px
            stop_fill = min(m.o[i], p.stop_px)
            tgt_hit = has_t and m.h[i] >= p.tgt_px
            tgt_fill = max(m.o[i], p.tgt_px) if has_t else np.nan
        else:
            stop_hit = m.h[i] >= p.stop_px
            stop_fill = max(m.o[i], p.stop_px)
            tgt_hit = has_t and m.l[i] <= p.tgt_px
            tgt_fill = min(m.o[i], p.tgt_px) if has_t else np.nan
        if stop_hit:                       # pessimistic: stop before target
            self._close(i, stop_fill, 0)
        elif tgt_hit:
            self._close(i, tgt_fill, 1)
        elif m.last_bar[i]:
            self._close(i, m.c[i], 4)


def run_event(m: Market, s: Signals, costs: C.CostModel = C.DEFAULT_COSTS,
              capital: float = C.STARTING_CAPITAL, risk: float = C.RISK_PER_TRADE) -> "Result":
    entry, stop, target, ex = _norm_signals(m, s)
    b = EventBroker(m, costs, capital, risk)
    for i in range(m.n):
        b.on_open(i)
        b.on_bar_range(i)
        # strategy decision at close of bar i
        if b.pos is not None:
            if ex[i]:
                b.queue.append(_Order("market", -b.pos.side, "exit", reason=2))
            elif b.pos.bars_held >= s.max_bars:
                b.queue.append(_Order("market", -b.pos.side, "exit", reason=3))
        elif (entry[i] != 0 and i + 1 < m.n and m.can_trade[i] and not m.last_bar[i]
              and m.day[i + 1] == m.day[i] and not m.last_bar[i + 1]
              and stop[i] > 0 and not np.isnan(stop[i])):
            b.queue.append(_Order("market", int(entry[i]), "entry", stop[i], target[i]))
    cols = ["entry_i", "exit_i", "side", "qty", "entry_px", "exit_px", "gross", "cost",
            "reason", "equity"]
    trades = pd.DataFrame(b.trades, columns=cols).astype(
        {"entry_i": np.int64, "exit_i": np.int64, "side": np.int8, "qty": float, "entry_px": float,
         "exit_px": float, "gross": float, "cost": float, "reason": np.int8, "equity": float})
    trades["net"] = trades.gross - trades.cost
    return Result(m, trades, b.in_pos, capital)


# ============================================================================ metrics
@dataclass
class Result:
    m: Market
    trades: pd.DataFrame
    in_pos: np.ndarray
    capital: float
    _metrics: dict | None = field(default=None, repr=False)

    def daily_equity(self) -> pd.Series:
        days = pd.DatetimeIndex(self.m.ts).normalize().unique()
        if len(self.trades):
            ex_day = pd.DatetimeIndex(self.m.ts[self.trades.exit_i.to_numpy()]).normalize()
            pnl = pd.Series(self.trades.net.to_numpy(), index=ex_day).groupby(level=0).sum()
        else:
            pnl = pd.Series(dtype=float)
        pnl = pnl.reindex(days, fill_value=0.0)
        return self.capital + pnl.cumsum()

    def metrics(self) -> dict:
        if self._metrics is not None:
            return self._metrics
        self._metrics = compute_metrics(self)
        return self._metrics


def compute_metrics(r: Result) -> dict:
    t = r.trades
    eq = r.daily_equity()
    n_days = len(eq)
    prev = np.r_[r.capital, eq.to_numpy()[:-1]]
    dret = eq.to_numpy() / prev - 1
    ruined = bool(n_days and (eq.to_numpy() <= 0).any())
    if ruined:
        # account wiped out: post-ruin daily returns are undefined (NaN/inf); score it as
        # the worst possible outcome instead of letting NaN silently become Sharpe 0
        dret = np.nan_to_num(dret, nan=-1.0, posinf=-1.0, neginf=-1.0)
    sd = dret.std(ddof=1) if n_days > 1 else 0.0
    down = dret[dret < 0]
    dd_sd = np.sqrt((np.minimum(dret, 0) ** 2).mean()) if n_days else 0.0
    ann = np.sqrt(C.PERIODS_PER_YEAR)
    # max drawdown on the closed-trade equity path (finer than daily)
    path = np.r_[r.capital, t.equity.to_numpy()] if len(t) else np.array([r.capital])
    peak = np.maximum.accumulate(path)
    mdd = float(((peak - path) / peak).max())
    wins = t.net[t.net > 0]; losses = t.net[t.net <= 0]
    gross_pnl = float(t.gross.sum()) if len(t) else 0.0
    final = float(eq.iloc[-1]) if n_days else r.capital
    years = n_days / C.PERIODS_PER_YEAR if n_days else np.nan
    notional = float((t.qty * (t.entry_px + t.exit_px)).sum()) if len(t) else 0.0
    return dict(
        net_pnl=final - r.capital,
        total_return=final / r.capital - 1,
        cagr=(final / r.capital) ** (1 / years) - 1 if years and final > 0 else -1.0,
        sharpe=RUIN_SHARPE if ruined else (float(dret.mean() / sd * ann) if sd > 0 else 0.0),
        sortino=RUIN_SHARPE if ruined else (float(dret.mean() / dd_sd * ann) if dd_sd > 0 else 0.0),
        ruined=ruined,
        max_dd=mdd,
        profit_factor=float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else (np.inf if len(wins) else 0.0),
        win_rate=float(len(wins) / len(t)) if len(t) else 0.0,
        avg_win=float(wins.mean()) if len(wins) else 0.0,
        avg_loss=float(losses.mean()) if len(losses) else 0.0,
        trades=int(len(t)),
        exposure=float(r.in_pos.mean()),
        trades_per_day=float(len(t) / n_days) if n_days else 0.0,
        turnover=float(notional / r.capital / years) if years else 0.0,
        gross_pnl=gross_pnl,
        total_cost=float(t.cost.sum()) if len(t) else 0.0,
        cost_pct_gross=float(t.cost.sum() / abs(gross_pnl)) if gross_pnl else np.nan,
        days=n_days,
        skew=float(pd.Series(dret).skew()) if n_days > 2 else 0.0,
        kurt=float(pd.Series(dret).kurt() + 3) if n_days > 3 else 3.0,
    )
