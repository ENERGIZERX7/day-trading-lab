"""Report builder (expanded in a later step)."""
import json

import pandas as pd

from . import config as C


def leaderboard(db, n=50) -> pd.DataFrame:
    q = """SELECT family, bar, params, symbol, trades, net_pnl, sharpe, profit_factor, max_dd
           FROM trials WHERE stage='search' AND period='insample' AND status='ok'"""
    t = pd.read_sql(q, db.con)
    if t.empty:
        return t
    g = t.groupby(["family", "bar", "params"]).agg(
        is_sharpe_median=("sharpe", "median"), is_sharpe_min=("sharpe", "min"),
        is_pf_median=("profit_factor", "median"), is_trades_min=("trades", "min"),
        is_maxdd_max=("max_dd", "max"), is_net_total=("net_pnl", "sum")).reset_index()
    return g.sort_values("is_sharpe_median", ascending=False).head(n)


def build(db, holdout_enabled=True):
    lb = leaderboard(db)
    lb.to_csv(C.RESULTS_DIR / "leaderboard.csv", index=False)
    print(lb.head(10).to_string(index=False))
