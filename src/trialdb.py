"""SQLite log of every trial (failures included) + checkpoint/resume support."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time

import numpy as np

from . import config as C

SCHEMA = """
CREATE TABLE IF NOT EXISTS trials (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  key TEXT UNIQUE,
  config_key TEXT,
  family TEXT, params TEXT, bar TEXT, symbol TEXT, period TEXT, stage TEXT,
  cost_mult REAL, status TEXT, error TEXT, created REAL,
  trades INTEGER, net_pnl REAL, sharpe REAL, sortino REAL, max_dd REAL,
  profit_factor REAL, win_rate REAL, sr_daily REAL, metrics TEXT
);
CREATE INDEX IF NOT EXISTS ix_cfg ON trials(config_key);
CREATE INDEX IF NOT EXISTS ix_stage ON trials(stage, period);
CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS candidates (
  config_key TEXT PRIMARY KEY, family TEXT, params TEXT, bar TEXT,
  phase TEXT, passed INTEGER, detail TEXT, updated REAL
);
"""


def _clean(v):
    if isinstance(v, (np.floating, float)):
        v = float(v)
        return None if not np.isfinite(v) else v
    if isinstance(v, np.integer):
        return int(v)
    return v


def config_key(family: str, params: dict, bar: str) -> str:
    s = json.dumps([family, bar, sorted(params.items())], default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:16]


class TrialDB:
    def __init__(self, path=C.DB_PATH):
        C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path, timeout=60)
        self.con.executescript(SCHEMA)
        self.con.execute("PRAGMA journal_mode=WAL")

    # ------------------------------------------------------------------ trials
    @staticmethod
    def trial_key(family, params, bar, symbol, period, stage, cost_mult=1.0):
        return hashlib.sha1(json.dumps([config_key(family, params, bar), symbol, period,
                                        stage, cost_mult]).encode()).hexdigest()

    def get(self, key):
        r = self.con.execute("SELECT status, metrics FROM trials WHERE key=?", (key,)).fetchone()
        if r is None:
            return None
        return {"status": r[0], "metrics": json.loads(r[1]) if r[1] else None}

    def log(self, family, params, bar, symbol, period, stage, metrics=None, error=None,
            cost_mult=1.0):
        key = self.trial_key(family, params, bar, symbol, period, stage, cost_mult)
        m = {k: _clean(v) for k, v in (metrics or {}).items()}
        sr_daily = (m.get("sharpe") or 0.0) / np.sqrt(C.PERIODS_PER_YEAR) if metrics else None
        self.con.execute(
            """INSERT OR REPLACE INTO trials (key, config_key, family, params, bar, symbol, period,
               stage, cost_mult, status, error, created, trades, net_pnl, sharpe, sortino, max_dd,
               profit_factor, win_rate, sr_daily, metrics)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (key, config_key(family, params, bar), family, json.dumps(params), bar, symbol,
             period, stage, cost_mult, "error" if error else "ok", error, time.time(),
             m.get("trades"), m.get("net_pnl"), m.get("sharpe"), m.get("sortino"),
             m.get("max_dd"), m.get("profit_factor"), m.get("win_rate"), sr_daily,
             json.dumps(m)))
        self.con.commit()

    def n_configs(self, stage="search") -> int:
        return self.con.execute("SELECT COUNT(DISTINCT config_key) FROM trials WHERE stage=?",
                                (stage,)).fetchone()[0]

    def n_trials_total(self) -> int:
        """Every logged evaluation of a parameter set on a symbol, any stage
        (excluding pure cost-stress re-runs). Used as N in the Deflated Sharpe Ratio."""
        return self.con.execute(
            "SELECT COUNT(*) FROM trials WHERE cost_mult=1.0 AND period != 'holdout'").fetchone()[0]

    def sr_daily_all(self) -> np.ndarray:
        rows = self.con.execute(
            "SELECT sr_daily FROM trials WHERE status='ok' AND trades>0 AND cost_mult=1.0 "
            "AND period != 'holdout'").fetchall()
        return np.array([r[0] for r in rows if r[0] is not None])

    # ------------------------------------------------------------------ kv / candidates
    def kv_get(self, k, default=None):
        r = self.con.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(r[0]) if r else default

    def kv_set(self, k, v):
        self.con.execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (k, json.dumps(v, default=str)))
        self.con.commit()

    def set_candidate(self, family, params, bar, phase, passed, detail):
        self.con.execute("INSERT OR REPLACE INTO candidates VALUES (?,?,?,?,?,?,?,?)",
                         (config_key(family, params, bar), family, json.dumps(params), bar,
                          phase, int(passed), json.dumps(detail, default=_json_default),
                          time.time()))
        self.con.commit()


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return _clean(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
