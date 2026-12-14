# Day-trading strategy research lab

Research only: it backtests intraday strategies on historical data and a simulated
paper account. It never connects to a broker or exchange account and never places orders.

## Rerun everything (one command)

```bash
pip install -r requirements.txt && python -m src.phase0 && python -m pytest -q && python -m src.run
```

* `src.phase0` downloads Binance 1-minute spot klines (sha256-verified), builds the
  Parquet cache, and prints the data-quality summary.
* `pytest` runs the lookahead, engine-agreement, cost and session tests.
* `src.run` searches every family in-sample, then applies Phases 4-6 and writes
  `results/report.md`. It is resumable: rerun the same command after a crash.

Faster, in parallel (what produced the committed results):

```bash
python -m src.run --families orb,volspike --search-only &   # one worker per group
python -m src.run --families vwap_mr,ma_mom --search-only &
python -m src.run --families vwap_trend,tod --search-only &
python -m src.run --families gap,meanrev --search-only &
wait && python -m src.run --validate-only
```

The committed results also include a second TPE pass (`--tpe-per-family 125 --study-suffix=-v2`)
run after a metric fix; see `results/LAB_NOTES.md`.

Paper account (simulated, $1,000): `python -m src.paper` processes every newly published UTC day.
It only trades a strategy that passed Phases 4-6 (`results/winner.json`); otherwise it stays flat.

## Layout

| Path | What |
|---|---|
| `src/config.py` | market, splits, costs, gates; edit first |
| `src/data.py` | download, cleaning, quality report, holdout lock |
| `src/engine.py` | fast numba engine + event-driven engine, metrics |
| `src/strategies/` | 8 families, each with a declared parameter space |
| `src/search.py` | random + Optuna TPE search, every trial logged to SQLite |
| `src/validate.py` | Phase 4 gates, walk-forward, Phase 5 (DSR, Monte Carlo), Phase 6 holdout |
| `src/report.py` | report, charts, leaderboard |
| `src/paper.py` | simulated forward test |
| `results/` | `report.md`, `leaderboard.csv`, charts, `trials.db`, `LAB_NOTES.md`, `paper/` |

## Rules enforced in code

* Signals use only completed bars; fills at the next bar's open (tests prove it, including
  a deliberately cheating strategy that the truncation test must catch).
* Every position is closed by the end of its UTC day.
* The holdout (Sep 2025 - Nov 2026) cannot be loaded until Phase 6; every unlock is logged in
  `results/holdout_access.log`, and each configuration can be run on it only once.
