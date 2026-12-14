"""Remaining strategy families. All signals are computed from completed bars only.

Every family carries two optional regime-filter parameters:
  regime: none | trend (prior-day ADX>=25) | chop (ADX<20) | highvol | lowvol
          (prior-day 10d realised-vol percentile over 120 days, split at 0.5)
  days:   all | weekdays | weekends
"""
from __future__ import annotations

import numpy as np

from ..engine import Signals
from .base import (Strategy, bar_minutes, direction_filter, feature_cache, first_per_session,
                   minute_of_day, session_vwap)
from .features import (bar_atr, daily_to_bars, ema, regime_mask, relative_volume, session_open)

REGIME = {"regime": ["none", "trend", "chop", "highvol", "lowvol"], "days": ["all", "weekdays", "weekends"]}


def _finish(df, p, long_sig, short_sig, stop, target, exit_sig, hold_min, one_per_day=False):
    m = regime_mask(df, p["regime"], p["days"])
    ok = np.isfinite(stop) & (stop > 0)
    long_sig = long_sig & m & ok
    short_sig = short_sig & m & ok
    entry = direction_filter(long_sig, short_sig, p.get("direction", "both"))
    if one_per_day:
        entry = np.where(first_per_session(entry != 0, df), entry, 0).astype(np.int8)
    return Signals(entry=entry, stop=stop, target=target, exit=exit_sig,
                   max_bars=max(1, hold_min // bar_minutes(df)))


def _tgt(stop, r):
    return r * stop if r > 0 else np.full(len(stop), np.nan)


def _cross_up(x, y):
    return (x > y) & (np.r_[False, x[:-1] <= y[:-1]])


def _cross_dn(x, y):
    return (x < y) & (np.r_[False, x[:-1] >= y[:-1]])


class VWAPReversion(Strategy):
    """Fade stretched moves away from session VWAP; exit at VWAP touch, stop, or time."""
    name = "vwap_mr"
    space = {"k_atr": [1.5, 2.0, 3.0, 4.0], "stop_atr": [1.0, 2.0, 3.0],
             "hold_min": [60, 240, 720], "start_min": [60, 240],
             "direction": ["both", "long", "short"], **REGIME}

    def signals(self, df, p):
        a = bar_atr(df, 20); c = df.close.to_numpy(); vw = session_vwap(df)
        dev = (c - vw) / a
        live = minute_of_day(df) >= p["start_min"]
        long_sig = live & (dev < -p["k_atr"])
        short_sig = live & (dev > p["k_atr"])
        exit_sig = np.nan_to_num(np.abs(dev), nan=0.0) < 0.1
        stop = p["stop_atr"] * a
        return _finish(df, p, long_sig, short_sig, stop, np.full(len(c), np.nan), exit_sig, p["hold_min"])


class VWAPTrend(Strategy):
    """Enter on a confirmed cross of session VWAP; exit on the cross back, stop/target or time."""
    name = "vwap_trend"
    space = {"confirm_atr": [0.0, 0.5, 1.0], "stop_atr": [1.0, 2.0, 3.0],
             "target_r": [0.0, 2.0, 3.0], "hold_min": [60, 240, 720], "start_min": [60, 240],
             "direction": ["both", "long", "short"], **REGIME}

    def signals(self, df, p):
        a = bar_atr(df, 20); c = df.close.to_numpy(); vw = session_vwap(df)
        live = minute_of_day(df) >= p["start_min"]
        band = p["confirm_atr"] * a
        long_sig = live & _cross_up(c, vw + band)
        short_sig = live & _cross_dn(c, vw - band)
        exit_sig = _cross_up(c, vw) | _cross_dn(c, vw)
        stop = p["stop_atr"] * a
        return _finish(df, p, long_sig, short_sig, stop, _tgt(stop, p["target_r"]), exit_sig, p["hold_min"])


class GapGo(Strategy):
    """Crypto has no overnight gap, so the 'gap' is the move from the prior UTC close to an
    anchor time (Europe 08:00 / US 13:30 UTC), in units of prior-day daily ATR(14).
    go = trade in the direction of the move; fade = against it. One trade per session."""
    name = "gap"
    space = {"anchor": [480, 810], "gap_atr": [0.25, 0.5, 1.0], "mode": ["go", "fade"],
             "stop_atr": [0.25, 0.5, 1.0], "target_r": [0.0, 1.0, 2.0], "hold_min": [60, 240, 600],
             **REGIME}

    def signals(self, df, p):
        c = df.close.to_numpy()
        datr = daily_to_bars(df, "atr14"); pc = daily_to_bars(df, "prev_close")
        mod = minute_of_day(df)
        at = mod == p["anchor"] - bar_minutes(df)     # bar that CLOSES at the anchor time
        g = (c - pc) / datr
        up = at & (g > p["gap_atr"]); dn = at & (g < -p["gap_atr"])
        if p["mode"] == "fade":
            up, dn = dn, up
        stop = p["stop_atr"] * datr
        return _finish(df, dict(p, direction="both"), up, dn, stop, _tgt(stop, p["target_r"]),
                       None, p["hold_min"], one_per_day=True)


class MeanReversion(Strategy):
    """Bollinger z-score / RSI extremes; exit when back at the mean (z crosses 0 / RSI 50)."""
    name = "meanrev"
    space = {"indicator": ["z", "rsi"], "lookback": [20, 50, 100], "level": [1, 2, 3],
             "stop_atr": [1.5, 3.0], "hold_min": [30, 120, 480],
             "direction": ["both", "long", "short"], **REGIME}
    RSI_LEVELS = {1: 30, 2: 25, 3: 20}
    Z_LEVELS = {1: 2.0, 2: 2.5, 3: 3.0}

    def signals(self, df, p):
        n = p["lookback"]; c = df.close
        if p["indicator"] == "z":
            mu = c.rolling(n, min_periods=n).mean(); sd = c.rolling(n, min_periods=n).std()
            x = ((c - mu) / sd).to_numpy(); lo, hi, mid = -self.Z_LEVELS[p["level"]], self.Z_LEVELS[p["level"]], 0.0
        else:
            d = c.diff()
            up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
            dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
            x = (100 - 100 / (1 + up / dn)).to_numpy()
            lo = self.RSI_LEVELS[p["level"]]; hi = 100 - lo; mid = 50.0
        x = np.nan_to_num(x, nan=mid)
        long_sig = x < lo; short_sig = x > hi
        exit_sig = _cross_up(x, np.full(len(x), mid)) | _cross_dn(x, np.full(len(x), mid))
        stop = p["stop_atr"] * bar_atr(df, 20)
        return _finish(df, p, long_sig, short_sig, stop, np.full(len(x), np.nan), exit_sig, p["hold_min"])


class MAMomentum(Strategy):
    """EMA crossover, only when bar ATR is above its own trailing percentile (vol filter)."""
    name = "ma_mom"
    space = {"fast": [10, 20], "slow": [50, 100, 200], "vol_min_pct": [0.0, 0.3, 0.6],
             "stop_atr": [1.5, 3.0], "target_r": [0.0, 2.0, 3.0], "hold_min": [60, 240, 720],
             "direction": ["both", "long", "short"], **REGIME}

    def signals(self, df, p):
        f, s = ema(df, p["fast"]), ema(df, p["slow"])
        a = bar_atr(df, 20)
        key = ("atr_pct", 2000)
        cache = feature_cache(df)
        if key not in cache:
            import pandas as pd
            cache[key] = pd.Series(a).rolling(2000, min_periods=500).rank(pct=True).to_numpy()
        volok = np.nan_to_num(cache[key], nan=0.0) >= p["vol_min_pct"]
        long_sig = _cross_up(f, s) & volok
        short_sig = _cross_dn(f, s) & volok
        exit_sig = _cross_up(f, s) | _cross_dn(f, s)
        stop = p["stop_atr"] * a
        return _finish(df, p, long_sig, short_sig, stop, _tgt(stop, p["target_r"]), exit_sig, p["hold_min"])


class TimeOfDay(Strategy):
    """Enter at a fixed UTC time: always long/short, or follow/fade the session-to-date move."""
    name = "tod"
    space = {"entry_min": [0, 120, 480, 780, 810, 1200, 1320], "mode": ["long", "short", "follow", "fade"],
             "hold_min": [30, 60, 120, 240], "stop_atr": [2.0, 4.0, 8.0], **REGIME}

    def signals(self, df, p):
        c = df.close.to_numpy()
        at = minute_of_day(df) == (p["entry_min"] - bar_minutes(df)) % 1440
        if p["entry_min"] == 0:
            at = np.zeros(len(c), bool)            # 00:00 entry = first bar's close of the day
            at[np.flatnonzero(minute_of_day(df) == 0)] = True
        mv = np.sign(c - session_open(df))
        if p["mode"] == "long":
            up, dn = at, np.zeros_like(at)
        elif p["mode"] == "short":
            up, dn = np.zeros_like(at), at
        elif p["mode"] == "follow":
            up, dn = at & (mv > 0), at & (mv < 0)
        else:
            up, dn = at & (mv < 0), at & (mv > 0)
        stop = p["stop_atr"] * bar_atr(df, 20)
        return _finish(df, dict(p, direction="both"), up, dn, stop, np.full(len(c), np.nan),
                       None, p["hold_min"], one_per_day=True)


class VolumeSpike(Strategy):
    """Relative-volume spike with a large bar body: follow or fade the spike bar."""
    name = "volspike"
    space = {"lookback": [50, 200], "rv_min": [3.0, 5.0, 8.0], "body_atr": [0.5, 1.0, 2.0],
             "mode": ["follow", "fade"], "stop_atr": [1.0, 2.0, 3.0], "target_r": [0.0, 1.0, 2.0],
             "hold_min": [30, 120, 480], **REGIME}

    def signals(self, df, p):
        o, c = df.open.to_numpy(), df.close.to_numpy()
        a = bar_atr(df, 20)
        rv = np.nan_to_num(relative_volume(df, p["lookback"]), nan=0.0)
        body = (c - o) / a
        spike = rv >= p["rv_min"]
        up = spike & (body > p["body_atr"]); dn = spike & (body < -p["body_atr"])
        if p["mode"] == "fade":
            up, dn = dn, up
        stop = p["stop_atr"] * a
        return _finish(df, dict(p, direction="both"), up, dn, stop, _tgt(stop, p["target_r"]),
                       None, p["hold_min"])
