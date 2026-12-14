"""Central configuration. Edit here first.

Market choice: crypto spot from the Binance public kline archive. Alpaca and Polygon
are not reachable from the environment this lab was built in, and the Binance archive
needs no API keys. The archive is read through its official S3 bucket endpoint.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # keys (if any) are read from env vars; never printed

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PARQUET_DIR = DATA_DIR / "parquet"
RESULTS_DIR = ROOT / "results"
DB_PATH = RESULTS_DIR / "trials.db"

# ---------------------------------------------------------------- market / data
MARKET = "crypto"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
BAR_SIZES = ["1m", "5m"]
# Common span for every symbol (SOLUSDT lists on Binance in Aug 2020).
DATA_START = "2020-09-01"
DATA_END = "2026-11-30"  # inclusive, last complete month in the archive
BINANCE_ARCHIVE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"

# "Session" for 24/7 crypto: one UTC calendar day. Every position is flat by the
# last bar of the UTC day; no position is ever carried across 00:00 UTC.
SESSION_TZ = "UTC"

# ---------------------------------------------------------------- splits (chronological)
# 75 months total: 45 / 15 / 15 = 60% / 20% / 20%
INSAMPLE = ("2020-09-01", "2024-05-31")
VALIDATION = ("2024-06-01", "2025-08-31")
HOLDOUT = ("2025-09-01", "2026-11-30")  # LOCKED until Phase 6 (enforced in data.py)

# ---------------------------------------------------------------- capital / costs
STARTING_CAPITAL = 100_000.0
RISK_PER_TRADE = 0.01          # fraction of equity risked per trade (sized by stop distance)
MAX_LEVERAGE = 1.0             # spot: notional may not exceed equity

TICK_SIZE = {"BTCUSDT": 0.01, "ETHUSDT": 0.01, "SOLUSDT": 0.01}


@dataclass(frozen=True)
class CostModel:
    taker_fee: float = 0.0010     # Binance spot VIP0 taker, 0.10% per side
    half_spread: float = 0.0001   # 1 bp crossing half the spread, per side
    slippage_pct: float = 0.0002  # 0.02% per side ...
    slippage_ticks: float = 1.0   # ... or 1 tick, whichever is larger
    multiplier: float = 1.0       # 2.0 = cost stress test

    def per_side_frac(self, price: float, tick: float) -> float:
        slip = max(self.slippage_pct, self.slippage_ticks * tick / price)
        return self.multiplier * (self.taker_fee + self.half_spread + slip)


DEFAULT_COSTS = CostModel()

# ---------------------------------------------------------------- search budget
MAX_TRIALS = 5000
SEED = 42

# ---------------------------------------------------------------- gates (Phase 4/5)
GATES = dict(
    min_trades=200,
    min_profit_factor=1.3,
    min_sharpe=1.0,
    max_drawdown=0.20,
    min_wf_positive_frac=0.60,
    min_symbols=2,
    min_dsr=0.95,
)

SHORT_BORROW_DAILY = 0.0002    # 2 bp/day margin borrow on short notional, charged per bar held
PERIODS_PER_YEAR = 365         # crypto trades every day; Sharpe annualised with sqrt(365)

# Neighbour-stability gate: share of one-step parameter neighbours that must also be
# net profitable (in-sample, same symbol) and the cost multiplier for the stress test.
MIN_NEIGHBOUR_PROFITABLE = 0.80
STRESS_COST_MULT = 2.0
TOP_TRADE_TRIM = 0.05

# Walk-forward on the validation period: 12-month rolling train, 3-month test windows.
WF_TRAIN_MONTHS = 12
WF_TEST_MONTHS = 3

# Phase 6 pass criteria, PRE-REGISTERED before any holdout access. On each of the
# finalist's qualifying symbols (and at least MIN_SYMBOLS of them):
HOLDOUT_PASS = dict(min_net_pnl=0.0, min_sharpe=0.5, max_drawdown=0.20, min_profit_factor=1.1)

# Deflated Sharpe variance of trial Sharpes (decided with the user 2026-12-14, before the
# main search): "noise" = sampling variance of the Sharpe estimator under the null,
# 1/(T-1) per day, with N = every logged trial. "trials" = literal cross-trial variance
# (reported alongside; it is dominated by cost-drag differences between trials).
DSR_METHOD = "noise"
