"""Shared causal features. Day-level features use only COMPLETED prior days."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import atr, feature_cache, seg_cumsum, session_starts


def _cache(df, key, fn):
    c = feature_cache(df)
    if key not in c:
        c[key] = fn()
    return c[key]


def bar_atr(df, n=20):
    return _cache(df, ("atr", n), lambda: atr(df, n))


def ema(df, n):
    return _cache(df, ("ema", n), lambda: df.close.ewm(span=n, adjust=False, min_periods=n).mean().to_numpy())


def session_open(df):
    def f():
        o = df.open.to_numpy()
        st = session_starts(df)
        idx = np.maximum.accumulate(np.where(st, np.arange(len(o)), 0))
        return o[idx]
    return _cache(df, "sess_open", f)


def daily_table(df) -> pd.DataFrame:
    """Completed-day OHLC and regime features, shifted so row D holds info known at D's start."""
    def f():
        g = df.groupby("date", sort=True)
        d = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(),
                          "close": g.close.last()})
        pc = d.close.shift(1)
        tr = np.maximum(d.high - d.low, np.maximum((d.high - pc).abs(), (d.low - pc).abs()))
        d["atr14"] = tr.rolling(14, min_periods=14).mean()
        # Wilder ADX(14)
        up = d.high.diff(); dn = -d.low.diff()
        pdm = np.where((up > dn) & (up > 0), up, 0.0)
        ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
        a = 1 / 14
        trs = tr.ewm(alpha=a, adjust=False, min_periods=14).mean()
        pdi = 100 * pd.Series(pdm, index=d.index).ewm(alpha=a, adjust=False, min_periods=14).mean() / trs
        ndi = 100 * pd.Series(ndm, index=d.index).ewm(alpha=a, adjust=False, min_periods=14).mean() / trs
        dx = 100 * (pdi - ndi).abs() / (pdi + ndi)
        d["adx"] = dx.ewm(alpha=a, adjust=False, min_periods=14).mean()
        rv = np.log(d.close).diff().rolling(10, min_periods=10).std()
        d["vol_pct"] = rv.rolling(120, min_periods=60).rank(pct=True)
        d["prev_close"] = d.close
        # shift: everything describes the PREVIOUS completed day
        return d.shift(1)
    return _cache(df, "daily", f)


def daily_to_bars(df, col) -> np.ndarray:
    d = daily_table(df)[col]
    return d.reindex(df.date).to_numpy()


def relative_volume(df, n):
    def f():
        v = df.volume
        return (v / v.rolling(n, min_periods=n).mean().shift(1)).to_numpy()
    return _cache(df, ("relvol", n), f)


def regime_mask(df, regime: str, days: str) -> np.ndarray:
    n = len(df)
    m = np.ones(n, bool)
    if regime == "trend":
        m &= daily_to_bars(df, "adx") >= 25
    elif regime == "chop":
        m &= daily_to_bars(df, "adx") < 20
    elif regime == "highvol":
        m &= daily_to_bars(df, "vol_pct") >= 0.5
    elif regime == "lowvol":
        m &= daily_to_bars(df, "vol_pct") < 0.5
    if days != "all":
        wd = df.ts.dt.weekday.to_numpy() < 5
        m &= wd if days == "weekdays" else ~wd
    return m
