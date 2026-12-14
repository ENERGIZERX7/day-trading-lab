"""Strategy base class and causal feature helpers.

Every helper here uses only data up to and including the current bar (cumulative
ops within a session, trailing rolling windows). tests/test_lookahead.py checks each
strategy family by truncation: signals computed on data[:k] must equal the first k
signals computed on the full data.
"""
from __future__ import annotations

import itertools
import random

import numba as nb
import numpy as np
import pandas as pd

from ..engine import Signals


class Strategy:
    name = "base"
    # name -> ordered list of allowed values (ordered so "neighbours" are meaningful)
    space: dict[str, list] = {}

    def signals(self, df: pd.DataFrame, p: dict) -> Signals:  # pragma: no cover
        raise NotImplementedError

    # -------------------------------------------------- parameter-space utilities
    @classmethod
    def grid(cls):
        keys = list(cls.space)
        for vals in itertools.product(*(cls.space[k] for k in keys)):
            yield dict(zip(keys, vals))

    @classmethod
    def grid_size(cls) -> int:
        return int(np.prod([len(v) for v in cls.space.values()]))

    @classmethod
    def sample(cls, rng: random.Random) -> dict:
        return {k: rng.choice(v) for k, v in cls.space.items()}

    @classmethod
    def neighbours(cls, p: dict) -> list[dict]:
        """All parameter sets one step away along a single ordered dimension."""
        out = []
        for k, vals in cls.space.items():
            if len(vals) < 2 or isinstance(vals[0], str):
                continue
            i = vals.index(p[k])
            for j in (i - 1, i + 1):
                if 0 <= j < len(vals):
                    q = dict(p); q[k] = vals[j]; out.append(q)
        return out


# ------------------------------------------------------------------ causal helpers
@nb.njit(cache=True)
def _seg_scan(x, starts, op):
    """Running reduction that restarts at each session start. op: 0 sum, 1 max, 2 min."""
    out = np.empty_like(x)
    acc = 0.0
    for i in range(x.shape[0]):
        if starts[i]:
            acc = x[i]
        elif op == 0:
            acc += x[i]
        elif op == 1:
            acc = max(acc, x[i])
        else:
            acc = min(acc, x[i])
        out[i] = acc
    return out


def feature_cache(df) -> dict:
    """Per-frame feature cache. pandas copies .attrs onto slices/copies, so the cache is
    keyed by the frame's exact length and time span: a truncated copy never sees features
    computed on the longer frame (that would be a hidden lookahead)."""
    sig = (len(df), df.ts.iloc[0].value if len(df) else 0, df.ts.iloc[-1].value if len(df) else 0)
    c = df.attrs.get("_cache")
    if c is None or c.get("_sig") != sig:
        c = {"_sig": sig}
        df.attrs["_cache"] = c
    return c


def session_starts(df) -> np.ndarray:
    c = feature_cache(df)
    if "_starts" not in c:
        d = df.date.to_numpy()
        c["_starts"] = np.r_[True, d[1:] != d[:-1]]
    return c["_starts"]


def seg_cumsum(df, x):
    return _seg_scan(np.asarray(x, np.float64), session_starts(df), 0)


def seg_cummax(df, x):
    return _seg_scan(np.asarray(x, np.float64), session_starts(df), 1)


def seg_cummin(df, x):
    return _seg_scan(np.asarray(x, np.float64), session_starts(df), 2)


def bar_minutes(df) -> int:
    return {"1m": 1, "5m": 5}[df.attrs.get("bar", "5m")]


def minute_of_day(df) -> np.ndarray:
    ts = df.ts.dt
    return (ts.hour * 60 + ts.minute).to_numpy()


def session_key(df) -> np.ndarray:
    return df.date.to_numpy()


def atr(df, n: int) -> np.ndarray:
    pc = df.close.shift(1)
    tr = np.maximum(df.high - df.low, np.maximum((df.high - pc).abs(), (df.low - pc).abs()))
    return tr.rolling(n, min_periods=n).mean().to_numpy()


def session_vwap(df) -> np.ndarray:
    tp = ((df.high + df.low + df.close) / 3).to_numpy()
    v = df.volume.to_numpy()
    pv = seg_cumsum(df, tp * v)
    vv = seg_cumsum(df, v)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(vv > 0, pv / vv, np.nan)


def first_per_session(mask: np.ndarray, df) -> np.ndarray:
    """Keep only the first True per session (causal: cumulative count)."""
    cnt = seg_cumsum(df, mask.astype(np.float64))
    return mask & (cnt == 1)


def direction_filter(long_sig, short_sig, direction: str) -> np.ndarray:
    e = np.zeros(len(long_sig), np.int8)
    if direction in ("long", "both"):
        e[long_sig] = 1
    if direction in ("short", "both"):
        e[short_sig & ~long_sig] = -1
    return e
