"""Parameter search on the IN-SAMPLE period only.

A *trial* = one (family, params, bar size) configuration. Each trial is evaluated on
every symbol and each (trial, symbol) evaluation is logged to SQLite. The search is
resumable: finished evaluations are looked up by key and never recomputed, and the
Optuna study lives in SQLite too.

Stages per family: (1) seeded random sample of the grid (coarse), then
(2) Optuna TPE refining around promising regions. Both count against MAX_TRIALS.
"""
from __future__ import annotations

import json
import random
import time
import traceback
from functools import lru_cache

import numpy as np
import optuna

from . import config as C
from . import data, engine
from .strategies import registry
from .trialdb import TrialDB, config_key

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ------------------------------------------------------------------ data cache
@lru_cache(maxsize=None)
def bad_days(symbol):
    return frozenset(data.bad_days(symbol))


@lru_cache(maxsize=None)
def dataset(symbol: str, bar: str, period: str):
    """(df, Market) for a split. 'research' = in-sample + validation (never holdout)."""
    df = data.load_split(symbol, bar, period)
    return df, engine.make_market(df, set(bad_days(symbol)))


def slice_market(m: engine.Market, start, end) -> tuple[engine.Market, slice]:
    import pandas as pd
    a = m.ts.searchsorted(pd.Timestamp(start, tz="UTC"))
    b = m.ts.searchsorted(pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1))
    sl = slice(a, b)
    sub = engine.Market(ts=m.ts[sl], o=m.o[sl], h=m.h[sl], l=m.l[sl], c=m.c[sl], v=m.v[sl],
                        day=m.day[sl], last_bar=m.last_bar[sl], can_trade=m.can_trade[sl],
                        symbol=m.symbol, bar=m.bar)
    return sub, sl


def slice_signals(s: engine.Signals, sl: slice) -> engine.Signals:
    return engine.Signals(entry=s.entry[sl], stop=s.stop[sl], target=s.target[sl],
                          exit=None if s.exit is None else s.exit[sl], max_bars=s.max_bars)


# ------------------------------------------------------------------ evaluation
def evaluate(db: TrialDB, family: str, params: dict, bar: str, symbol: str,
             period: str = "insample", stage: str = "search", costs: C.CostModel = C.DEFAULT_COSTS):
    """Evaluate one (config, symbol) on a period; cached in the DB."""
    key = db.trial_key(family, params, bar, symbol, period, stage, costs.multiplier)
    hit = db.get(key)
    if hit is not None:
        return hit["metrics"] if hit["status"] == "ok" else None
    try:
        df, m = dataset(symbol, bar, period)
        sig = registry()[family]().signals(df, params)
        met = engine.run_fast(m, sig, costs).metrics()
        db.log(family, params, bar, symbol, period, stage, met, cost_mult=costs.multiplier)
        return met
    except Exception as e:  # log failures too: they are trials
        db.log(family, params, bar, symbol, period, stage, None,
               error=f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}",
               cost_mult=costs.multiplier)
        return None


def score(mets: list) -> float:
    """Search objective: median in-sample Sharpe across symbols, heavily penalised
    when a symbol has too few trades. Simple and hard to game."""
    vals = []
    for m in mets:
        if m is None:
            vals.append(-10.0)
            continue
        s = m["sharpe"]
        if m["trades"] < C.GATES["min_trades"]:
            s -= 5.0
        vals.append(s)
    return float(np.median(vals))


def evaluate_config(db, family, params, bar, stage="search"):
    mets = [evaluate(db, family, params, bar, sym, "insample", stage) for sym in C.SYMBOLS]
    return score(mets), mets


# ------------------------------------------------------------------ search driver
def budget_left(db: TrialDB, max_trials: int) -> int:
    return max_trials - db.n_configs("search")


def search_family(db: TrialDB, family: str, n_random: int, n_tpe: int, max_trials: int,
                  stop_flag=None, verbose=True, study_suffix: str = ""):
    cls = registry()[family]
    rng = random.Random(f"{C.SEED}-{family}")
    space = dict(cls.space, bar=C.BAR_SIZES)
    full = cls.grid_size() * len(C.BAR_SIZES)
    t0 = time.time()

    # ---- stage 1: deterministic random sample of the grid (resumes by skipping done keys)
    seen = set()
    order = []
    while len(order) < min(n_random, full):
        p = {k: rng.choice(v) for k, v in space.items()}
        k = json.dumps(p, sort_keys=True, default=str)
        if k not in seen:
            seen.add(k); order.append(p)
    done_random = 0
    for p in order:
        if budget_left(db, max_trials) <= 0 or (stop_flag and stop_flag()):
            break
        bar = p.pop("bar")
        evaluate_config(db, family, p, bar)
        done_random += 1
    if verbose:
        print(f"  [{family}] random: {done_random} configs in {time.time()-t0:.0f}s")

    # ---- stage 2: Optuna TPE refinement (study persisted for resume)
    storage = f"sqlite:///{C.RESULTS_DIR / 'optuna.db'}"
    study = optuna.create_study(study_name=f"{family}{study_suffix}", storage=storage, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=C.SEED, n_startup_trials=0),
                                load_if_exists=True)
    # seed TPE with the random-stage results it has not seen yet
    if not study.trials:
        dist = {k: optuna.distributions.CategoricalDistribution(v) for k, v in space.items()}
        rows = db.con.execute("SELECT DISTINCT params, bar FROM trials WHERE family=? AND stage='search'",
                              (family,)).fetchall()
        for ps, bar in rows:
            pp = json.loads(ps)
            sc, _ = evaluate_config(db, family, pp, bar)
            vals = dict(pp, bar=bar)
            if all(vals[k] in space[k] for k in space):
                study.add_trial(optuna.trial.create_trial(params=vals, distributions=dist, value=sc))
    done_tpe = sum(1 for t in study.trials if t.user_attrs.get("tpe"))
    while done_tpe < n_tpe:
        if budget_left(db, max_trials) <= 0 or (stop_flag and stop_flag()):
            break
        tr = study.ask()
        p = {k: tr.suggest_categorical(k, v) for k, v in space.items()}
        bar = p.pop("bar")
        sc, _ = evaluate_config(db, family, p, bar)
        tr.set_user_attr("tpe", True)
        study.tell(tr, sc)
        done_tpe += 1
    if verbose:
        best = study.best_trial
        print(f"  [{family}] TPE: {done_tpe} configs; best median IS Sharpe {best.value:.2f} "
              f"{best.params}  ({time.time()-t0:.0f}s total)")
