"""One-command pipeline:  python -m src.run [--families a,b] [--max-trials N] [--no-holdout]

Phases: search (in-sample) -> Phase 4 gates -> Phase 5 robustness -> Phase 6 holdout
(only for Phase-5 survivors, once each) -> report. Everything is resumable: rerunning the
same command skips finished work (trial log, Optuna studies and phase results are in SQLite).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import config as C
from . import search, validate
from .strategies import registry
from .trialdb import TrialDB, config_key


def screened_candidates(db: TrialDB, limit: int = 60):
    """Configs with >= min_symbols symbols passing the in-sample gates, best first."""
    G = C.GATES
    rows = db.con.execute(
        """SELECT config_key, family, params, bar,
                  SUM(trades >= ? AND profit_factor >= ? AND sharpe >= ? AND max_dd <= ?) AS nq,
                  AVG(sharpe) AS avg_sr
           FROM trials WHERE stage='search' AND period='insample' AND status='ok'
           GROUP BY config_key HAVING nq >= ? ORDER BY avg_sr DESC LIMIT ?""",
        (G["min_trades"], G["min_profit_factor"], G["min_sharpe"], G["max_drawdown"],
         G["min_symbols"], limit)).fetchall()
    return [(fam, json.loads(p), bar) for _, fam, p, bar, _, _ in rows]


def stage_done(db, key):
    return db.kv_get(key) is not None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default=",".join(registry()))
    ap.add_argument("--max-trials", type=int, default=C.MAX_TRIALS)
    ap.add_argument("--random-per-family", type=int, default=None)
    ap.add_argument("--tpe-per-family", type=int, default=None)
    ap.add_argument("--no-holdout", action="store_true", help="stop after Phase 5")
    ap.add_argument("--search-only", action="store_true",
                    help="search only (parallel workers); validate later so DSR uses the final N")
    ap.add_argument("--study-suffix", default="",
                    help="start fresh Optuna studies (seeded from the trial log) under a new name")
    ap.add_argument("--validate-only", action="store_true",
                    help="Phases 4-6 for all searched families, then the report")
    a = ap.parse_args(argv)
    fams = [f for f in a.families.split(",") if f]
    db = TrialDB()
    per_fam = a.max_trials // max(len(fams), 1)
    n_rand = a.random_per_family or per_fam // 2
    n_tpe = a.tpe_per_family or per_fam - n_rand
    t0 = time.time()

    if a.validate_only:
        _validate_and_holdout(db, fams_done=fams, holdout=not a.no_holdout)
        from . import report
        report.build(db, holdout_enabled=not a.no_holdout)
        return

    # The stop condition (a strategy passing 4-6) is checked between families: the batch
    # that is running when a winner appears is finished, as specified.
    for fam in fams:
        if db.kv_get("winner_found"):
            print(f"winner already found; skipping search for {fam}")
            continue
        print(f"== search {fam}  (budget left {search.budget_left(db, a.max_trials)})")
        search.search_family(db, fam, n_rand, n_tpe, a.max_trials, study_suffix=a.study_suffix)
        db.kv_set(f"searched:{fam}", True)
        if not a.search_only:
            _validate_and_holdout(db, fams_done=[fam], holdout=not a.no_holdout)

    print(f"\ntrial configs searched: {db.n_configs('search')}, "
          f"total logged evaluations (DSR N): {db.n_trials_total()}, {time.time()-t0:.0f}s")
    if not a.search_only:
        from . import report
        report.build(db, holdout_enabled=not a.no_holdout)


def _validate_and_holdout(db: TrialDB, fams_done, holdout: bool):
    cands = [c for c in screened_candidates(db) if c[0] in fams_done]
    print(f"   Phase 4: {len(cands)} configs pass in-sample gates on >= {C.GATES['min_symbols']} symbols")
    for fam, p, bar in cands:
        ck = config_key(fam, p, bar)
        r4 = db.kv_get(f"p4:{ck}")
        if r4 is None:
            r4 = validate.phase4(db, fam, p, bar)
            db.kv_set(f"p4:{ck}", r4)
            db.set_candidate(fam, p, bar, "phase4", r4["passed"], r4)
        if not r4["passed"]:
            continue
        r5 = db.kv_get(f"p5:{ck}")
        if r5 is None:
            r5 = validate.phase5(db, fam, p, bar, r4["passing_symbols"])
            db.kv_set(f"p5:{ck}", r5)
            db.set_candidate(fam, p, bar, "phase5", r5["passed"], r5)
        print(f"   Phase 5 {fam} {bar} {p}: {'PASS' if r5['passed'] else 'fail'}")
        if not r5["passed"] or not holdout:
            continue
        r6 = validate.phase6(db, fam, p, bar, r5["passing_symbols"])
        r6.pop("_results", None)
        db.set_candidate(fam, p, bar, "phase6", r6["passed"], r6)
        print(f"   Phase 6 HOLDOUT {fam} {bar} {p}: {'PASS' if r6['passed'] else 'FAIL'}")
        if r6["passed"]:
            db.kv_set("winner_found", ck)
            # frozen spec for the paper account (committed, so a fresh clone can trade it)
            (C.RESULTS_DIR / "winner.json").write_text(json.dumps(dict(
                config_key=ck, family=fam, params=p, bar=bar,
                symbols=r6["passing_symbols"]), indent=2))


if __name__ == "__main__":
    main()
