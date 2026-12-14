"""Opening Range Breakout.

Crypto trades 24/7, so the "open" is a chosen anchor time (UTC): 00:00 (UTC day
start), 08:00 (Europe open) or 13:30 (US equity open, ET summer-time offset fixed in UTC).
Rules:
  * Opening range = high/low of the first `range_min` minutes after the anchor.
  * After the range completes, the first bar CLOSE beyond range +/- buffer*width
    triggers an entry at the next open (one trade per session).
  * Stop distance = stop_mult * range width; target = target_r * stop (0 = none).
  * Time exit after hold_min minutes; always flat by the UTC session close.
"""
import numpy as np
import pandas as pd

from ..engine import Signals
from .base import (Strategy, bar_minutes, direction_filter, first_per_session, minute_of_day,
                   seg_cummax, seg_cummin, seg_cumsum)


class ORB(Strategy):
    name = "orb"
    space = {
        "anchor": [0, 480, 810],            # minutes after 00:00 UTC
        "range_min": [15, 30, 60, 120],
        "buffer": [0.0, 0.1, 0.25],         # fraction of range width
        "stop_mult": [0.5, 1.0, 1.5],       # x range width
        "target_r": [0.0, 1.0, 2.0, 3.0],   # 0 = no target
        "hold_min": [60, 240, 720],
        "direction": ["both", "long", "short"],
    }

    def signals(self, df: pd.DataFrame, p: dict) -> Signals:
        bm = bar_minutes(df)
        mod = minute_of_day(df)
        a, R = p["anchor"], p["range_min"]
        in_range = (mod >= a) & (mod < a + R)
        after = mod >= a + R
        hi = seg_cummax(df, np.where(in_range, df.high, -np.inf))
        lo = seg_cummin(df, np.where(in_range, df.low, np.inf))
        # require the range to be (nearly) complete: count of range bars seen so far
        nrange = seg_cumsum(df, in_range)
        valid = after & (nrange >= 0.8 * R / bm) & np.isfinite(hi) & np.isfinite(lo)
        with np.errstate(invalid="ignore"):
            width = np.where(np.isfinite(hi) & np.isfinite(lo), hi - lo, np.nan)
        valid &= width > 0
        c = df.close.to_numpy()
        buf = p["buffer"] * np.nan_to_num(width)
        long_sig = valid & (c > hi + buf)
        short_sig = valid & (c < lo - buf)
        entry = direction_filter(long_sig, short_sig, p["direction"])
        entry = np.where(first_per_session(entry != 0, df), entry, 0).astype(np.int8)
        stop = p["stop_mult"] * width
        target = p["target_r"] * stop if p["target_r"] > 0 else np.full(len(df), np.nan)
        return Signals(entry=entry, stop=np.where(valid, stop, np.nan), target=target,
                       max_bars=max(1, p["hold_min"] // bm))
