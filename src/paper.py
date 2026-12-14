"""Paper-trading forward test. SIMULATION ONLY: no broker, no exchange account, no orders.

* Virtual account: PAPER_CAPITAL (default $1,000), same cost model as the lab.
* Data: Binance's public DAILY kline archive (published ~1 day after each UTC day ends;
  the live API is not reachable from this environment). Each new completed UTC day is
  simulated bar by bar with the event-driven engine, so the strategy only ever sees bars
  that had closed at that moment. Sessions are independent (flat by UTC close), so
  day-by-day simulation with equity carried forward is exact.
* What it trades: only a strategy that passed Phases 4-6 (the `winner_found` record in
  the trial DB). With no validated strategy the account stays flat and logs why.
* State: results/paper/ (state.json, trades.csv, equity.csv). Rerunning is idempotent:
  already-simulated days are skipped.

Run:  python -m src.paper          (process every new day available)
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C
from . import data, engine
from .strategies import registry
from .trialdb import TrialDB

PAPER_DIR = C.RESULTS_DIR / "paper"
STORE_DIR = C.DATA_DIR / "paper"
PAPER_CAPITAL = 1_000.0
PAPER_START = "2026-12-14"        # first UTC day the paper account may trade
WARMUP_DAYS = 45                  # history kept for indicator warm-up
STATE = PAPER_DIR / "state.json"


# ------------------------------------------------------------------ data
def _daily_url(sym, day):
    return f"{C.BINANCE_ARCHIVE}/data/spot/daily/klines/{sym}/1m/{sym}-1m-{day}.zip"


def fetch_day(sym: str, day: str) -> pd.DataFrame | None:
    """One completed UTC day of 1m bars, sha256-verified; None if not published yet."""
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    cache = STORE_DIR / f"{sym}-1m-{day}.zip"
    if not cache.exists():
        try:
            blob = data._fetch(_daily_url(sym, day), retries=2)
            want = data._fetch(_daily_url(sym, day) + ".CHECKSUM", retries=2).decode().split()[0]
        except Exception:
            return None
        if hashlib.sha256(blob).hexdigest() != want:
            raise IOError(f"checksum mismatch {sym} {day}")
        cache.write_bytes(blob)
    return data._parse_zip(cache)


def history(sym: str, end_day: str, bar: str) -> pd.DataFrame | None:
    days = pd.date_range(pd.Timestamp(end_day) - pd.Timedelta(days=WARMUP_DAYS), end_day, freq="D")
    frames = []
    for d in days:
        f = fetch_day(sym, d.date().isoformat())
        if f is not None:
            frames.append(f)
    if not frames or frames[-1].ts.iloc[0].date().isoformat() != end_day:
        return None
    df = data.clean_1m(pd.concat(frames, ignore_index=True))
    df["bad_print"] = df.bad_print.astype(bool)
    if bar == "5m":
        df = data.resample_5m(df)
    df["date"] = df.ts.dt.floor("D")
    df.attrs.update(symbol=sym, bar=bar)
    return df.reset_index(drop=True)


# ------------------------------------------------------------------ state
def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"capital": PAPER_CAPITAL, "equity": PAPER_CAPITAL, "last_day": None,
            "strategy": None, "created": datetime.now(timezone.utc).isoformat()}


def save_state(st):
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=2, default=str))


def validated_strategy(db: TrialDB) -> dict | None:
    wf = C.RESULTS_DIR / "winner.json"
    if wf.exists():
        return json.loads(wf.read_text())
    ck = db.kv_get("winner_found")
    if not ck:
        return None
    row = db.con.execute("SELECT family, params, bar, detail FROM candidates "
                         "WHERE config_key=? AND phase='phase6' AND passed=1", (ck,)).fetchone()
    if row is None:
        return None
    detail = json.loads(row[3])
    return {"config_key": ck, "family": row[0], "params": json.loads(row[1]), "bar": row[2],
            "symbols": detail["passing_symbols"]}


def _append(path, df):
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


# ------------------------------------------------------------------ simulation
def simulate_day(strat: dict, day: str, equity: float) -> tuple[float, list, str]:
    """Run one UTC day for each symbol with an equal share of equity."""
    syms = strat["symbols"]
    share = equity / len(syms)
    cls = registry()[strat["family"]]
    new_eq, rows = 0.0, []
    for sym in syms:
        df = history(sym, day, strat["bar"])
        if df is None:
            return equity, [], f"data for {day} not yet published"
        sig = cls().signals(df, strat["params"])
        a = int(pd.DatetimeIndex(df.ts).searchsorted(pd.Timestamp(day, tz="UTC")))
        sub = df.iloc[a:].reset_index(drop=True)
        sub.attrs.update(symbol=sym, bar=strat["bar"])
        per_day = len(sub) / (1440 / {"1m": 1, "5m": 5}[strat["bar"]])
        if per_day < 0.95:
            new_eq += share
            continue                                  # exchange outage day: stay flat
        m = engine.make_market(sub)
        s = engine.Signals(sig.entry[a:], sig.stop[a:], sig.target[a:],
                           None if sig.exit is None else sig.exit[a:], sig.max_bars)
        r = engine.run_event(m, s, capital=share)
        for t in r.trades.itertuples():
            rows.append(dict(day=day, symbol=sym, side="long" if t.side > 0 else "short",
                             entry_time=m.ts[t.entry_i], exit_time=m.ts[t.exit_i],
                             qty=t.qty, entry_px=t.entry_px, exit_px=t.exit_px,
                             gross=t.gross, cost=t.cost, net=t.net,
                             reason=engine.REASONS[int(t.reason)]))
        new_eq += share + float(r.trades.net.sum())
    return new_eq, rows, "ok"


def run(today: str | None = None, verbose=True) -> dict:
    db = TrialDB()
    st = load_state()
    strat = validated_strategy(db)
    st["strategy"] = strat
    today = today or datetime.now(timezone.utc).date().isoformat()
    first = st["last_day"] and (pd.Timestamp(st["last_day"]) + pd.Timedelta(days=1))
    first = first or pd.Timestamp(PAPER_START)
    days = [d.date().isoformat() for d in pd.date_range(first, pd.Timestamp(today) - pd.Timedelta(days=1))]
    for day in days:
        if strat is None:
            if fetch_day("BTCUSDT", day) is None:
                break                                # not published yet; try next run
            note = "flat: no strategy has passed Phases 4-6"
            eq = st["equity"]
        else:
            eq, rows, note = simulate_day(strat, day, st["equity"])
            if note != "ok":
                break
            if rows:
                _append(PAPER_DIR / "trades.csv", pd.DataFrame(rows))
        _append(PAPER_DIR / "equity.csv", pd.DataFrame([dict(
            day=day, equity=round(eq, 2), pnl=round(eq - st["equity"], 2), note=note,
            strategy=strat["config_key"] if strat else "")]))
        st["equity"], st["last_day"] = eq, day
        save_state(st)
        if verbose:
            print(f"{day}: equity ${eq:,.2f}  ({note})")
    if verbose and not days:
        print("nothing new to simulate")
    save_state(st)
    return st


if __name__ == "__main__":
    run()
