"""Phase 4 (screening gates), Phase 5 (robustness / multiple testing), Phase 6 (holdout).

Unit of evaluation: a configuration (family, params, bar) on a symbol. A configuration
advances only if at least GATES['min_symbols'] symbols pass every gate.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from . import data, engine
from .search import dataset, evaluate, slice_market, slice_signals
from .strategies import registry
from .trialdb import TrialDB, config_key

G = C.GATES


# ============================================================================ helpers
def is_gate(m: dict | None) -> dict:
    if m is None:
        return {"ok": False, "why": "error"}
    checks = {
        "trades": m["trades"] >= G["min_trades"],
        "profit_factor": m["profit_factor"] is not None and m["profit_factor"] >= G["min_profit_factor"],
        "sharpe": m["sharpe"] >= G["min_sharpe"],
        "max_dd": m["max_dd"] <= G["max_drawdown"],
    }
    return {"ok": all(checks.values()), "failed": [k for k, v in checks.items() if not v]}


def daily_returns(r: engine.Result) -> np.ndarray:
    eq = r.daily_equity().to_numpy()
    return eq / np.r_[r.capital, eq[:-1]] - 1


def sharpe_of(dret: np.ndarray) -> float:
    sd = dret.std(ddof=1) if len(dret) > 1 else 0
    return float(dret.mean() / sd * np.sqrt(C.PERIODS_PER_YEAR)) if sd > 0 else 0.0


_SIG_CACHE: dict = {}


def research_signals(family, params, bar, symbol):
    """Signals over in-sample + validation (causal, so slicing == computing with warm-up)."""
    k = (family, json.dumps(params, sort_keys=True), bar, symbol)
    if k not in _SIG_CACHE:
        if len(_SIG_CACHE) > 64:
            _SIG_CACHE.clear()
        df, _ = dataset(symbol, bar, "research")
        _SIG_CACHE[k] = registry()[family]().signals(df, params)
    return _SIG_CACHE[k]


def run_window(family, params, bar, symbol, start, end, costs=C.DEFAULT_COSTS,
               event=False) -> engine.Result:
    _, m = dataset(symbol, bar, "research")
    sub, sl = slice_market(m, start, end)
    s = slice_signals(research_signals(family, params, bar, symbol), sl)
    return (engine.run_event if event else engine.run_fast)(sub, s, costs)


# ============================================================================ walk-forward
def wf_windows():
    starts = pd.date_range(C.VALIDATION[0], C.VALIDATION[1], freq=f"{C.WF_TEST_MONTHS}MS")
    out = []
    for s in starts:
        e = min(s + pd.DateOffset(months=C.WF_TEST_MONTHS) - pd.Timedelta(days=1),
                pd.Timestamp(C.VALIDATION[1]))
        ts = s - pd.DateOffset(months=C.WF_TRAIN_MONTHS)
        out.append((ts.date().isoformat(), (s - pd.Timedelta(days=1)).date().isoformat(),
                    s.date().isoformat(), e.date().isoformat()))
    return out


def walk_forward(db: TrialDB, family, params, bar, symbol) -> dict:
    """Rolling re-optimisation over the candidate's one-step neighbourhood, chosen on
    the trailing train window by Sharpe, then tested on the next unseen window."""
    cls = registry()[family]
    pool = [params] + cls.neighbours(params)
    windows, stitched = [], []
    for tr_a, tr_b, te_a, te_b in wf_windows():
        best, best_sr = params, -np.inf
        for p in pool:
            r = run_window(family, p, bar, symbol, tr_a, tr_b)
            met = r.metrics()
            db.log(family, p, bar, symbol, f"wf_train_{te_a}", "wf", met)
            if met["sharpe"] > best_sr + 1e-12:
                best, best_sr = p, met["sharpe"]
        r = run_window(family, best, bar, symbol, te_a, te_b)
        met = r.metrics()
        db.log(family, best, bar, symbol, f"wf_test_{te_a}", "wf", met)
        stitched.append(daily_returns(r))
        windows.append(dict(test=f"{te_a}..{te_b}", params_changed=best != params,
                            net_pnl=met["net_pnl"], sharpe=met["sharpe"], trades=met["trades"]))
    dret = np.concatenate(stitched)
    eq = np.cumprod(1 + dret)
    pos = np.mean([w["net_pnl"] > 0 for w in windows])
    return dict(windows=windows, frac_positive=float(pos),
                stitched_return=float(eq[-1] - 1), stitched_sharpe=sharpe_of(dret),
                stitched_max_dd=float(((np.maximum.accumulate(eq) - eq) / np.maximum.accumulate(eq)).max()),
                ok=bool(pos >= G["min_wf_positive_frac"] and eq[-1] > 1))


# ============================================================================ Phase 4
def phase4(db: TrialDB, family, params, bar, verbose=False) -> dict:
    cls = registry()[family]
    out = {"family": family, "params": params, "bar": bar, "symbols": {}}
    for sym in C.SYMBOLS:
        m = evaluate(db, family, params, bar, sym, "insample", "search")
        d = {"is": m, "is_gate": is_gate(m)}
        out["symbols"][sym] = d
    qual = [s for s, d in out["symbols"].items() if d["is_gate"]["ok"]]
    out["is_qualified"] = qual
    if len(qual) < G["min_symbols"]:
        out.update(passed=False, stopped_at="is_gates", passing_symbols=qual)
        return out
    passing = []
    for sym in qual:
        d = out["symbols"][sym]
        # parameter stability
        nb = cls.neighbours(params)
        nbm = [evaluate(db, family, p, bar, sym, "insample", "stability") for p in nb]
        frac = np.mean([x is not None and x["net_pnl"] > 0 for x in nbm]) if nb else 0.0
        d["stability"] = dict(n=len(nb), frac_profitable=float(frac),
                              ok=bool(frac >= C.MIN_NEIGHBOUR_PROFITABLE))
        # cost stress
        sm = evaluate(db, family, params, bar, sym, "insample", "stress",
                      C.CostModel(multiplier=C.STRESS_COST_MULT))
        d["stress"] = dict(net_pnl=sm["net_pnl"] if sm else None, sharpe=sm["sharpe"] if sm else None,
                           ok=bool(sm and sm["net_pnl"] > 0))
        if not (d["stability"]["ok"] and d["stress"]["ok"]):
            continue
        # walk-forward + frozen validation
        d["wf"] = walk_forward(db, family, params, bar, sym)
        vm = evaluate(db, family, params, bar, sym, "validation", "frozen_val")
        d["frozen_validation"] = vm
        if d["wf"]["ok"]:
            passing.append(sym)
    out["passing_symbols"] = passing
    out["passed"] = len(passing) >= G["min_symbols"]
    out["stopped_at"] = None if out["passed"] else "robustness"
    return out


# ============================================================================ Phase 5
def deflated_sharpe(dret: np.ndarray, n_trials: int, sr_var: float) -> dict:
    """Bailey & Lopez de Prado (2014). All Sharpe ratios per-period (daily)."""
    T = len(dret)
    sr = dret.mean() / dret.std(ddof=1)
    g3 = stats.skew(dret)
    g4 = stats.kurtosis(dret, fisher=False)
    emc = 0.5772156649
    N = max(int(n_trials), 2)
    sr0 = np.sqrt(sr_var) * ((1 - emc) * stats.norm.ppf(1 - 1 / N)
                             + emc * stats.norm.ppf(1 - 1 / (N * np.e)))
    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    dsr = stats.norm.cdf((sr - sr0) * np.sqrt(T - 1) / denom)
    psr0 = stats.norm.cdf(sr * np.sqrt(T - 1) / denom)
    return dict(sr_daily=float(sr), sr_annual=float(sr * np.sqrt(C.PERIODS_PER_YEAR)),
                sr0_daily=float(sr0), sr0_annual=float(sr0 * np.sqrt(C.PERIODS_PER_YEAR)),
                n_trials=N, sr_var=float(sr_var), skew=float(g3), kurt=float(g4), T=T,
                psr_vs_zero=float(psr0), dsr=float(dsr))


def monte_carlo(trades: pd.DataFrame, capital: float, n=1000, seed=C.SEED) -> dict:
    eq_before = np.r_[capital, trades.equity.to_numpy()[:-1]]
    r = trades.net.to_numpy() / eq_before          # per-trade return on equity
    rng = np.random.default_rng(seed)
    dds, rets = [], []
    for _ in range(n):
        perm = rng.permutation(r)                   # order reshuffle -> drawdown distribution
        eq = np.cumprod(1 + perm)
        pk = np.maximum.accumulate(np.r_[1.0, eq])
        dds.append(((pk - np.r_[1.0, eq]) / pk).max())
        boot = rng.choice(r, size=len(r), replace=True)   # bootstrap -> return distribution
        rets.append(np.prod(1 + boot) - 1)
    dds, rets = np.array(dds), np.array(rets)
    return dict(n=n, dd_p50=float(np.median(dds)), dd_p95=float(np.percentile(dds, 95)),
                ret_p5=float(np.percentile(rets, 5)), ret_p50=float(np.median(rets)),
                prob_loss=float((rets <= 0).mean()))


def phase5(db: TrialDB, family, params, bar, symbols) -> dict:
    n_total = db.n_trials_total()
    sr_var_trials = float(np.var(db.sr_daily_all(), ddof=1))
    out = {"n_trials_total": n_total, "dsr_method": C.DSR_METHOD, "symbols": {}}
    passing = []
    for sym in symbols:
        r = run_window(family, params, bar, sym, *C.INSAMPLE)
        dret = daily_returns(r)
        dsr_noise = deflated_sharpe(dret, n_total, 1.0 / (len(dret) - 1))
        dsr_trials = deflated_sharpe(dret, n_total, sr_var_trials)
        dsr = dsr_noise if C.DSR_METHOD == "noise" else dsr_trials
        mc = monte_carlo(r.trades, r.capital)
        t = r.trades.sort_values("net", ascending=False)
        k = int(np.ceil(len(t) * C.TOP_TRADE_TRIM))
        trimmed = float(t.net.iloc[k:].sum())
        agree = {}
        for nm, (a, b) in {"insample": C.INSAMPLE, "validation": C.VALIDATION}.items():
            f = run_window(family, params, bar, sym, a, b)
            e = run_window(family, params, bar, sym, a, b, event=True)
            agree[nm] = dict(fast_net=float(f.trades.net.sum()), event_net=float(e.trades.net.sum()),
                             fast_trades=len(f.trades), event_trades=len(e.trades),
                             ok=bool(len(f.trades) == len(e.trades) and
                                     np.isclose(f.trades.net.sum(), e.trades.net.sum(), rtol=1e-6, atol=1e-6)))
        d = dict(dsr=dsr, dsr_noise=dsr_noise, dsr_trials=dsr_trials, monte_carlo=mc, trimmed_net=trimmed, trim_k=k,
                 event_agree=agree,
                 ok=bool(dsr["dsr"] >= G["min_dsr"] and trimmed > 0 and
                         all(v["ok"] for v in agree.values())))
        out["symbols"][sym] = d
        if d["ok"]:
            passing.append(sym)
    out["passing_symbols"] = passing
    out["passed"] = len(passing) >= G["min_symbols"]
    return out


# ============================================================================ Phase 6
def phase6(db: TrialDB, family, params, bar, symbols) -> dict:
    """Run ONCE on the locked holdout with frozen params. A second call returns the
    recorded result and never recomputes."""
    ck = config_key(family, params, bar)
    prior = db.kv_get(f"holdout:{ck}")
    if prior is not None:
        prior["note"] = "holdout already consumed; returning the recorded result"
        return prior
    data.unlock_holdout(f"PHASE6: {family} {bar} {json.dumps(params, sort_keys=True)} {symbols}")
    try:
        res = {"symbols": {}}
        hp = C.HOLDOUT_PASS
        for sym in symbols:
            df = data.load_split(sym, bar, "holdout")
            bd = set(data.bad_days(sym))
            m = engine.make_market(df, bd)
            # warm-up: compute signals on validation+holdout so rolling features are primed,
            # then score only holdout bars (signals are causal, verified by tests)
            warm = data.load_bars(sym, bar, C.VALIDATION[0], C.HOLDOUT[1])
            sig_full = registry()[family]().signals(warm, params)
            off = len(warm) - len(df)
            sig = slice_signals(sig_full, slice(off, None))
            r = engine.run_fast(m, sig)
            met = r.metrics()
            db.log(family, params, bar, sym, "holdout", "holdout", met)
            ok = (met["net_pnl"] > hp["min_net_pnl"] and met["sharpe"] >= hp["min_sharpe"]
                  and met["max_dd"] <= hp["max_drawdown"]
                  and (met["profit_factor"] or 0) >= hp["min_profit_factor"])
            res["symbols"][sym] = dict(metrics=met, ok=bool(ok))
            res.setdefault("_results", {})[sym] = r
        passing = [s for s, d in res["symbols"].items() if d["ok"]]
        res["passing_symbols"] = passing
        res["passed"] = len(passing) >= G["min_symbols"]
        results = res.pop("_results")
        db.kv_set(f"holdout:{ck}", res)
        res["_results"] = results
        return res
    finally:
        data.lock_holdout()
