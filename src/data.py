"""Data download, caching, validation, and holdout-locked loading.

Layers
------
1. ingest(): download monthly 1m zips from the Binance archive (sha256-verified),
   normalise timestamps (the archive switched from ms to us in 2025), write one
   Parquet file per symbol, plus a 5m file resampled from 1m.
2. quality_report(): structural checks (gaps, duplicates, OHLC consistency, bad
   prints, timezone/alignment). For the locked holdout it reports COUNTS ONLY:
   no prices, returns or anything a strategy could learn from.
3. load_bars(): the only function research code may use. It refuses any date on
   or after the holdout start unless unlock_holdout() was called by Phase 6.
"""
from __future__ import annotations

import hashlib
import io
import json
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

from . import config as C

COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]


class HoldoutLockedError(RuntimeError):
    """Raised when research code asks for data inside the locked holdout."""


_HOLDOUT_UNLOCKED = False
HOLDOUT_LOG = C.RESULTS_DIR / "holdout_access.log"


def unlock_holdout(reason: str) -> None:
    """Phase 6 only. Every unlock is appended to results/holdout_access.log."""
    global _HOLDOUT_UNLOCKED
    if not reason.startswith("PHASE6:"):
        raise HoldoutLockedError("unlock_holdout must be called by the Phase 6 runner")
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(HOLDOUT_LOG, "a") as f:
        f.write(f"{datetime.now(timezone.utc).isoformat()}\t{reason}\n")
    _HOLDOUT_UNLOCKED = True


def lock_holdout() -> None:
    global _HOLDOUT_UNLOCKED
    _HOLDOUT_UNLOCKED = False


def holdout_start() -> pd.Timestamp:
    return pd.Timestamp(C.HOLDOUT[0], tz="UTC")


# ---------------------------------------------------------------------------- download
def _months(start: str, end: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(start[:7], end[:7], freq="M")]


def _fetch(url: str, retries: int = 4) -> bytes:
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(2 ** i)
    raise RuntimeError("unreachable")


def download_month(symbol: str, month: str) -> Path:
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{symbol}-1m-{month}.zip"
    dest = C.RAW_DIR / name
    if dest.exists():
        return dest
    base = f"{C.BINANCE_ARCHIVE}/data/spot/monthly/klines/{symbol}/1m/{name}"
    blob = _fetch(base)
    want = _fetch(base + ".CHECKSUM").decode().split()[0].strip()
    got = hashlib.sha256(blob).hexdigest()
    if got != want:
        raise IOError(f"checksum mismatch for {name}")
    dest.write_bytes(blob)
    return dest


def _parse_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    first = raw.split(b"\n", 1)[0]
    header = 0 if not first[:1].isdigit() else None
    df = pd.read_csv(io.BytesIO(raw), header=header, names=COLS if header is None else None)
    df.columns = COLS
    ot = df["open_time"].astype("int64")
    # archive timestamps are ms before 2025 and us from 2025 onward
    ot = np.where(ot > 10**14, ot // 1000, ot)
    df["ts"] = pd.to_datetime(ot, unit="ms", utc=True)
    return df[["ts", "open", "high", "low", "close", "volume", "quote_volume", "trades",
               "taker_buy_base"]].astype({"trades": "int64"})


def ingest(symbols=None, verbose=True) -> None:
    symbols = symbols or C.SYMBOLS
    C.PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    months = _months(C.DATA_START, C.DATA_END)
    for sym in symbols:
        out = C.PARQUET_DIR / f"{sym}_1m.parquet"
        if out.exists():
            if verbose:
                print(f"{sym}: cached")
            continue
        frames = []
        for m in months:
            frames.append(_parse_zip(download_month(sym, m)))
        df = pd.concat(frames, ignore_index=True)
        df = df[(df.ts >= pd.Timestamp(C.DATA_START, tz="UTC")) &
                (df.ts < pd.Timestamp(C.DATA_END, tz="UTC") + pd.Timedelta(days=1))]
        df = clean_1m(df)
        df.to_parquet(out, index=False)
        resample_5m(df).to_parquet(C.PARQUET_DIR / f"{sym}_5m.parquet", index=False)
        if verbose:
            print(f"{sym}: {len(df):,} 1m bars written")


# ---------------------------------------------------------------------------- cleaning
SPIKE_MIN_PCT = 0.02      # a wick must exceed 2% beyond the body ...
SPIKE_MULT = 25.0         # ... and 25x the trailing median bar range to be a bad print


def clean_1m(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate timestamps; flag & clip isolated wick spikes (bad prints).

    Bars are never forward-filled: a missing minute stays missing.
    """
    df = df.sort_values("ts").drop_duplicates("ts", keep="first").reset_index(drop=True)
    body_hi = df[["open", "close"]].max(axis=1)
    body_lo = df[["open", "close"]].min(axis=1)
    rng = (df.high - df.low) / df.close
    med = rng.rolling(1440, min_periods=60).median().shift(1).fillna(rng.median())
    up = df.high / body_hi - 1
    dn = 1 - df.low / body_lo
    cap = np.maximum(SPIKE_MIN_PCT, SPIKE_MULT * med)
    # isolated: the wick also towers over both neighbouring bars (a real crash/squeeze
    # shows up in adjacent bars too, and is kept). Using the next bar here is data
    # cleaning, not signal generation, so it introduces no lookahead into strategies.
    nb_hi = np.maximum(df.high.shift(1).fillna(df.high), df.high.shift(-1).fillna(df.high))
    nb_lo = np.minimum(df.low.shift(1).fillna(df.low), df.low.shift(-1).fillna(df.low))
    bad_up = (up > cap) & (df.high > np.maximum(nb_hi, body_hi) * (1 + cap))
    bad_dn = (dn > cap) & (df.low < np.minimum(nb_lo, body_lo) * (1 - cap))
    df["bad_print"] = (bad_up | bad_dn)
    df.loc[bad_up, "high"] = body_hi[bad_up] * (1 + med[bad_up])
    df.loc[bad_dn, "low"] = body_lo[bad_dn] * (1 - med[bad_dn])
    return df


def resample_5m(df1: pd.DataFrame) -> pd.DataFrame:
    g = df1.set_index("ts").resample("5min", label="left", closed="left")
    out = pd.DataFrame({
        "open": g.open.first(), "high": g.high.max(), "low": g.low.min(),
        "close": g.close.last(), "volume": g.volume.sum(),
        "quote_volume": g.quote_volume.sum(), "trades": g.trades.sum(),
        "taker_buy_base": g.taker_buy_base.sum(), "n_1m": g.open.count(),
        "bad_print": g.bad_print.max(),
    })
    out = out[out.n_1m > 0].reset_index()
    out["bad_print"] = out.bad_print.astype(bool)
    return out


# ---------------------------------------------------------------------------- loading
def load_bars(symbol: str, bar: str = "5m", start: str | None = None,
              end: str | None = None) -> pd.DataFrame:
    """Load bars in [start, end] (dates, inclusive). Refuses holdout dates while locked."""
    start_ts = pd.Timestamp(start or C.DATA_START, tz="UTC")
    end_ts = pd.Timestamp(end or C.DATA_END, tz="UTC") + pd.Timedelta(days=1)
    if not _HOLDOUT_UNLOCKED and end_ts > holdout_start():
        raise HoldoutLockedError(
            f"requested data up to {end_ts.date()} but the holdout starts "
            f"{holdout_start().date()} and is locked until Phase 6")
    path = C.PARQUET_DIR / f"{symbol}_{bar}.parquet"
    # filter at the Parquet layer so holdout rows are never materialised while locked
    ds = pads.dataset(path)
    t = ds.to_table(filter=(pads.field("ts") >= start_ts) & (pads.field("ts") < end_ts))
    df = t.to_pandas()
    df["date"] = df.ts.dt.floor("D")
    df.attrs["symbol"] = symbol
    df.attrs["bar"] = bar
    return df.reset_index(drop=True)


def load_split(symbol: str, bar: str, split: str) -> pd.DataFrame:
    rng = {"insample": C.INSAMPLE, "validation": C.VALIDATION,
           "research": (C.INSAMPLE[0], C.VALIDATION[1]), "holdout": C.HOLDOUT}[split]
    return load_bars(symbol, bar, *rng)


# ---------------------------------------------------------------------------- quality
def _qc_raw(path: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Internal QC read. Not exported to research code; used only for counts."""
    ds = pads.dataset(path)
    return ds.to_table(filter=(pads.field("ts") >= start) & (pads.field("ts") < end)).to_pandas()


def _qc_counts(df: pd.DataFrame, freq_min: int, start, end) -> dict:
    expected = int((end - start) / pd.Timedelta(minutes=freq_min))
    ts = df.ts
    diffs = ts.diff().dt.total_seconds().div(60).fillna(freq_min)
    gaps = diffs[diffs > freq_min]
    per_day = df.groupby(ts.dt.floor("D")).size()
    all_days = pd.date_range(start, end - pd.Timedelta(days=1), freq="D", tz="UTC")
    per_day = per_day.reindex(all_days, fill_value=0)
    full = 1440 // freq_min
    return {
        "bars": len(df),
        "expected": expected,
        "coverage_pct": round(100 * len(df) / expected, 3),
        "duplicate_ts": int(ts.duplicated().sum()),
        "non_monotonic": int((ts.diff().dt.total_seconds() <= 0).sum()),
        "misaligned_ts": int((ts.dt.second != 0).sum() + (ts.dt.minute % freq_min != 0).sum()),
        "tz": str(ts.dt.tz),
        "gap_count": int(len(gaps)),
        "missing_bars": int((gaps / freq_min - 1).sum()),
        "largest_gap_min": float(gaps.max()) if len(gaps) else 0.0,
        "days_lt95pct": int((per_day < 0.95 * full).sum()),
        "days_total": len(all_days),
        "ohlc_inconsistent": int(((df.high < df[["open", "close"]].max(axis=1)) |
                                  (df.low > df[["open", "close"]].min(axis=1)) |
                                  (df.low <= 0)).sum()),
        "zero_volume_bars": int((df.volume == 0).sum()),
        "bad_prints_clipped": int(df.bad_print.sum()),
    }


def bad_days(symbol: str, bar: str = "1m", threshold: float = 0.95) -> set:
    """UTC days with < threshold of expected bars (exchange outages). Excluded from trading."""
    path = C.PARQUET_DIR / f"{symbol}_1m.parquet"
    end = holdout_start() if not _HOLDOUT_UNLOCKED else pd.Timestamp(C.DATA_END, tz="UTC") + pd.Timedelta(days=1)
    df = _qc_raw(path, pd.Timestamp(C.DATA_START, tz="UTC"), end)
    per_day = df.groupby(df.ts.dt.floor("D")).size()
    return set(per_day[per_day < threshold * 1440].index)


def quality_report(symbols=None) -> dict:
    symbols = symbols or C.SYMBOLS
    report = {}
    segs = {"insample": C.INSAMPLE, "validation": C.VALIDATION, "holdout(counts only)": C.HOLDOUT}
    for sym in symbols:
        report[sym] = {}
        for bar, fmin in (("1m", 1), ("5m", 5)):
            path = C.PARQUET_DIR / f"{sym}_{bar}.parquet"
            for seg, (a, b) in segs.items():
                s = pd.Timestamp(a, tz="UTC")
                e = pd.Timestamp(b, tz="UTC") + pd.Timedelta(days=1)
                df = _qc_raw(path, s, e)
                report[sym][f"{bar}/{seg}"] = _qc_counts(df, fmin, s, e)
        # research-period detail (never the holdout): worst gaps and flagged prints
        s = pd.Timestamp(C.DATA_START, tz="UTC")
        df = _qc_raw(C.PARQUET_DIR / f"{sym}_1m.parquet", s, holdout_start())
        d = df.ts.diff()
        big = d.nlargest(5)
        report[sym]["largest_gaps_research"] = [
            f"{(df.ts[i] - d[i]).strftime('%Y-%m-%d %H:%M')} -> {df.ts[i].strftime('%Y-%m-%d %H:%M')} "
            f"({int(d[i].total_seconds() // 60)} min)" for i in big.index]
        report[sym]["bad_print_examples_research"] = [
            t.strftime("%Y-%m-%d %H:%M") for t in df.ts[df.bad_print].head(5)]
        # 5m resample sanity: bars built from incomplete minutes
        d5 = _qc_raw(C.PARQUET_DIR / f"{sym}_5m.parquet", s, holdout_start())
        report[sym]["5m_bars_with_missing_1m_research"] = int((d5.n_1m < 5).sum())
    (C.RESULTS_DIR / "data_quality.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def print_quality_summary(report: dict) -> None:
    keys = ["bars", "coverage_pct", "duplicate_ts", "non_monotonic", "misaligned_ts", "tz",
            "gap_count", "missing_bars", "largest_gap_min", "days_lt95pct",
            "ohlc_inconsistent", "zero_volume_bars", "bad_prints_clipped"]
    for sym, r in report.items():
        print(f"\n=== {sym} ===")
        segs = [k for k in r if "/" in k]
        rows = pd.DataFrame({k: r[k] for k in segs}).loc[keys]
        print(rows.to_string())
        print("largest gaps (research period):")
        for g in r["largest_gaps_research"]:
            print("   ", g)
        print("bad-print examples (research period):", r["bad_print_examples_research"] or "none")
        print("5m bars built from <5 one-minute bars (research period):",
              r["5m_bars_with_missing_1m_research"])
