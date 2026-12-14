"""results/report.md, charts, and leaderboard.csv."""
from __future__ import annotations

import inspect
import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from . import data, engine
from .strategies import registry

# validated categorical slots 1-3 (light surface); text inks; lines are direct-labelled
SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEG_FILL = {"in-sample": "#ffffff", "validation": "#f4f4f4", "holdout": "#e9e9e9"}


# ============================================================================ tables
def leaderboard(db, n=50) -> pd.DataFrame:
    q = """SELECT family, bar, params, symbol, trades, net_pnl, sharpe, profit_factor, max_dd, metrics
           FROM trials WHERE stage='search' AND period='insample' AND status='ok'"""
    t = pd.read_sql(q, db.con)
    if t.empty:
        return t
    t["gross"] = t.metrics.map(lambda s: json.loads(s).get("gross_pnl"))
    t["cost"] = t.metrics.map(lambda s: json.loads(s).get("total_cost"))
    G = C.GATES
    t["is_gate"] = ((t.trades >= G["min_trades"]) & (t.profit_factor >= G["min_profit_factor"])
                    & (t.sharpe >= G["min_sharpe"]) & (t.max_dd <= G["max_drawdown"]))
    g = t.groupby(["family", "bar", "params"]).agg(
        is_sharpe_median=("sharpe", "median"), is_sharpe_min=("sharpe", "min"),
        is_sharpe_max=("sharpe", "max"), is_pf_median=("profit_factor", "median"),
        is_trades_min=("trades", "min"), is_maxdd_max=("max_dd", "max"),
        is_net_total=("net_pnl", "sum"), is_gross_total=("gross", "sum"),
        is_cost_total=("cost", "sum"), symbols_passing_is_gates=("is_gate", "sum")).reset_index()
    return g.sort_values("is_sharpe_median", ascending=False).head(n)


def family_summary(db) -> pd.DataFrame:
    lb = leaderboard(db, n=10**9)
    rows = []
    for fam, g_all in lb.groupby("family"):
        # rank only configs that trade enough to be judged (>= min_trades on every symbol)
        g = g_all[g_all.is_trades_min >= C.GATES["min_trades"]]
        if g.empty:
            continue
        best = g.iloc[0]
        rows.append(dict(
            family=fam, configs=len(g_all), configs_200plus_trades=len(g),
            best_median_is_sharpe=round(best.is_sharpe_median, 2),
            best_config_gross=round(best.is_gross_total), best_config_cost=round(best.is_cost_total),
            share_gross_positive=f"{(g.is_gross_total > 0).mean():.0%}",
            share_net_positive=f"{(g.is_net_total > 0).mean():.0%}",
            configs_is_gates_2plus=int((g.symbols_passing_is_gates >= C.GATES["min_symbols"]).sum())))
    return pd.DataFrame(rows).sort_values("best_median_is_sharpe", ascending=False)


def kv_prefix(db, prefix):
    rows = db.con.execute("SELECT k, v FROM kv WHERE k LIKE ?", (prefix + "%",)).fetchall()
    return {k[len(prefix):]: json.loads(v) for k, v in rows}


# ============================================================================ charts
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _segments(ax, segs, ymax):
    for name, (a, b) in segs.items():
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=SEG_FILL[name], zorder=0, linewidth=0)
        ax.text(pd.Timestamp(a) + (pd.Timestamp(b) - pd.Timestamp(a)) / 2, 0.985, name,
                ha="center", va="top", fontsize=9, color=INK2, transform=ax.get_xaxis_transform())


def equity_series(family, params, bar, sym, periods) -> pd.Series:
    """Daily equity per period, chained (each period starts from the last equity)."""
    out, cap = [], C.STARTING_CAPITAL
    for a, b in periods:
        df = data.load_bars(sym, bar, a, b)
        m = engine.make_market(df, data.bad_days(sym))
        r = engine.run_fast(m, registry()[family]().signals(df, params), capital=cap)
        eq = r.daily_equity()
        out.append(eq)
        cap = float(eq.iloc[-1])
    return pd.concat(out)


def charts(family, params, bar, symbols, include_holdout: bool, title: str):
    periods = {"in-sample": C.INSAMPLE, "validation": C.VALIDATION}
    if include_holdout:
        periods["holdout"] = C.HOLDOUT
        data.unlock_holdout(f"PHASE6: report re-render of frozen params {family} {bar}")
    try:
        curves = {s: equity_series(family, params, bar, s, list(periods.values())) for s in symbols}
    finally:
        data.lock_holdout()
    pd.DataFrame(curves).to_csv(C.RESULTS_DIR / "equity_curves.csv")   # table view of both charts

    for kind in ("equity", "drawdown"):
        fig, ax = plt.subplots(figsize=(11, 4.6), dpi=150)
        _style(ax)
        ymax = -np.inf
        ends = []
        for i, (s, eq) in enumerate(curves.items()):
            y = eq / 1000 if kind == "equity" else -100 * (1 - eq / eq.cummax())
            ax.plot(eq.index, y, color=SERIES[i], linewidth=2, label=s)
            ymax = max(ymax, float(np.nanmax(y)))
            ends.append((float(y.iloc[-1]), s, eq.index[-1]))
        lo, hi = ax.get_ylim()
        _segments(ax, periods, hi)
        for yv, s, x in ends:
            ax.annotate(f"{s}", (x, yv), xytext=(6, 0), textcoords="offset points",
                        fontsize=9, color=INK, va="center")
        ax.set_ylabel("Equity ($ thousands)" if kind == "equity" else "Drawdown from peak (%)",
                      color=INK2, fontsize=9)
        if kind == "equity":
            ax.axhline(C.STARTING_CAPITAL / 1000, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 0.93), ncol=len(curves))
        ax.set_ylim(lo, hi + (hi - lo) * 0.12)          # headroom for period labels + legend
        ax.set_title(f"{title} - {'equity' if kind == 'equity' else 'drawdown'} (after costs)",
                     loc="left", fontsize=11, color=INK)
        fig.tight_layout()
        fig.savefig(C.RESULTS_DIR / f"{kind}_curve.png")
        plt.close(fig)


def family_chart(fs: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    _style(ax)
    fs = fs.sort_values("best_median_is_sharpe")
    ax.barh(fs.family, fs.best_median_is_sharpe, color=SERIES[0], height=0.6)
    ax.axvline(C.GATES["min_sharpe"], color=INK, linewidth=1, linestyle=(0, (3, 3)))
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.text(C.GATES["min_sharpe"], len(fs) - 0.4, " gate: Sharpe 1.0", fontsize=8, color=INK)
    for y, v in enumerate(fs.best_median_is_sharpe):
        ax.text(v, y, f" {v:.2f}" if v >= 0 else f"{v:.2f} ", va="center",
                ha="left" if v >= 0 else "right", fontsize=8, color=INK)
    ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
    lo = min(0.0, fs.best_median_is_sharpe.min()); hi = max(C.GATES["min_sharpe"], fs.best_median_is_sharpe.max())
    ax.set_xlim(lo - 0.25 * (hi - lo) - 0.1, hi + 0.25 * (hi - lo))
    ax.set_xlabel("Best configuration's median in-sample Sharpe across 3 symbols (after costs)",
                  fontsize=9, color=INK2)
    ax.set_title("Best result per strategy family", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(C.RESULTS_DIR / "family_best_sharpe.png")
    plt.close(fig)


# ============================================================================ report
def _fmt(m: dict | None, keys=("net_pnl", "cagr", "sharpe", "sortino", "max_dd", "profit_factor",
                               "win_rate", "trades", "trades_per_day", "exposure", "cost_pct_gross")):
    if not m:
        return {k: "-" for k in keys}
    f = {"net_pnl": "${:,.0f}", "cagr": "{:.1%}", "sharpe": "{:.2f}", "sortino": "{:.2f}",
         "max_dd": "{:.1%}", "profit_factor": "{:.2f}", "win_rate": "{:.1%}", "trades": "{:,}",
         "trades_per_day": "{:.2f}", "exposure": "{:.1%}", "cost_pct_gross": "{:.0%}"}
    return {k: (f[k].format(m[k]) if m.get(k) is not None else "-") for k in keys}


def build(db, holdout_enabled=True):
    C.RESULTS_DIR.mkdir(exist_ok=True)
    lb = leaderboard(db)
    lb.to_csv(C.RESULTS_DIR / "leaderboard.csv", index=False)
    fs = family_summary(db)
    if not fs.empty:
        family_chart(fs)
    p4, p5, p6 = kv_prefix(db, "p4:"), kv_prefix(db, "p5:"), kv_prefix(db, "holdout:")
    winner_key = db.kv_get("winner_found")
    n_cfg = db.n_configs("search")
    n_total = db.n_trials_total()
    is_pass = sum(1 for v in p4.values()) if p4 else 0
    p4_pass = [k for k, v in p4.items() if v["passed"]]
    p5_pass = [k for k, v in p5.items() if v["passed"]]
    p6_pass = [k for k, v in p6.items() if v["passed"]]

    L = []
    w = L.append
    w("# Day-trading strategy research lab: report\n")
    w(f"_Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC._\n")
    w("## Verdict\n")
    if winner_key:
        w(f"**A strategy passed every gate (Phases 4-6).** Config `{winner_key}`; details below. "
          "Passing is evidence, not proof: read the overfitting section.\n")
    else:
        w("**No strategy passed.** Nothing survived the full set of out-of-sample and "
          "multiple-testing checks after realistic costs. The bar was not lowered to produce a winner.\n")
    w("| Stage | Configurations |\n|---|---|")
    w(f"| Searched in-sample (trials) | {n_cfg:,} |")
    w(f"| Passed in-sample gates on >= {C.GATES['min_symbols']} symbols (entered Phase 4) | {is_pass} |")
    w(f"| Passed Phase 4 (stability, 2x costs, walk-forward) | {len(p4_pass)} |")
    w(f"| Passed Phase 5 (DSR, top-5% trim, engine re-check) | {len(p5_pass)} |")
    w(f"| Run on the locked holdout (Phase 6) | {len(p6)} |")
    w(f"| Passed the holdout | {len(p6_pass)} |\n")
    w(f"Total logged evaluations (N for the Deflated Sharpe Ratio): **{n_total:,}**.\n")

    w("## Setup\n")
    cm = C.DEFAULT_COSTS
    w(f"- Market: Binance spot {', '.join(C.SYMBOLS)}; bars {', '.join(C.BAR_SIZES)}; "
      f"{C.DATA_START} to {C.DATA_END}. Session = UTC day; flat by 23:59 UTC.")
    w(f"- Splits: in-sample {C.INSAMPLE[0]}..{C.INSAMPLE[1]}, validation {C.VALIDATION[0]}..{C.VALIDATION[1]}, "
      f"holdout {C.HOLDOUT[0]}..{C.HOLDOUT[1]} (locked in code until Phase 6).")
    w(f"- Costs per side: taker fee {cm.taker_fee:.2%} + half-spread {cm.half_spread:.2%} + "
      f"max({cm.slippage_pct:.2%}, {cm.slippage_ticks:g} tick) slippage; shorts pay "
      f"{C.SHORT_BORROW_DAILY:.2%}/day borrow. About 0.26% per round trip.")
    w(f"- Sizing: {C.RISK_PER_TRADE:.0%} of equity at risk per trade over the stop distance, "
      f"max {C.MAX_LEVERAGE:g}x notional. Starting capital ${C.STARTING_CAPITAL:,.0f}.")
    w(f"- Fills: signal at bar close, fill at next bar open; stop assumed before target inside a bar.")
    w(f"- Gates: {C.GATES}; neighbour stability >= {C.MIN_NEIGHBOUR_PROFITABLE:.0%} profitable; "
      f"{C.STRESS_COST_MULT:g}x cost stress; walk-forward {C.WF_TRAIN_MONTHS}m train / {C.WF_TEST_MONTHS}m test.")
    w(f"- Deflated Sharpe method: `{C.DSR_METHOD}` (see LAB_NOTES.md); both versions are reported.")
    w(f"- Holdout pass criteria (pre-registered): {C.HOLDOUT_PASS}.\n")

    w("## Results by strategy family\n")
    w("![best Sharpe per family](family_best_sharpe.png)\n")
    if not fs.empty:
        w(fs.to_markdown(index=False))
    w("\nRanked among configurations with >= 200 in-sample trades on every symbol (fewer trades "
      "cannot pass the gates). `best_config_gross` / `best_config_cost`: that configuration's "
      "in-sample P&L before costs and its total costs, summed over the 3 symbols. Shares are over all "
      "configurations of the family.\n")

    if p4:
        w("## Candidates that entered Phase 4\n")
        w("| Family | Bar | Params | IS-qualified symbols | Phase 4 | Stopped at / passing symbols |")
        w("|---|---|---|---|---|---|")
        for k, v in p4.items():
            w(f"| {v['family']} | {v['bar']} | `{json.dumps(v['params'])}` | {', '.join(v['is_qualified'])} | "
              f"{'pass' if v['passed'] else 'fail'} | {v.get('stopped_at') or ', '.join(v['passing_symbols'])} |")
        w("")

    focus = None
    if winner_key:
        focus = ("winner", winner_key)
    elif p5:
        focus = ("best Phase 5 candidate (did not pass everything)", next(iter(p5)))
    elif p4:
        focus = ("best Phase 4 candidate (did not pass)", next(iter(p4)))
    if focus is None:
        # nothing entered Phase 4: chart the closest miss (best median in-sample Sharpe among
        # configs with >= min_trades on every symbol), research period only
        full = leaderboard(db, n=10**9)
        full = full[full.is_trades_min >= C.GATES["min_trades"]]
        if not full.empty:
            b = full.iloc[0]
            params = json.loads(b.params)
            w("## Closest miss (failed the in-sample gates)\n")
            w(f"Family `{b.family}`, {b.bar} bars, `{json.dumps(params)}`: median in-sample Sharpe "
              f"{b.is_sharpe_median:.2f} (range {b.is_sharpe_min:.2f} to {b.is_sharpe_max:.2f}), "
              f"median profit factor {b.is_pf_median:.2f}, worst max drawdown {b.is_maxdd_max:.1%}; "
              f"gross ${b.is_gross_total:,.0f} vs costs ${b.is_cost_total:,.0f} over 3 symbols. "
              "Shown for context only; it is not a candidate.\n")
            try:
                charts(b.family, params, b.bar, C.SYMBOLS, include_holdout=False,
                       title=f"Closest miss: {b.family} {b.bar} (research period; holdout untouched)")
                w("![equity](equity_curve.png)\n\n![drawdown](drawdown_curve.png)\n")
                w("Chart data: `equity_curves.csv`.\n")
            except Exception as e:
                w(f"_Charts could not be drawn: {e}_\n")
    if focus is not None:
        label, ck = focus
        v4 = p4[ck]
        fam, params, bar = v4["family"], v4["params"], v4["bar"]
        syms = (p6.get(ck) or {}).get("passing_symbols") or v4.get("passing_symbols") or v4["is_qualified"]
        w(f"## Detail: {label}\n")
        w(f"**Family `{fam}`, {bar} bars, symbols {', '.join(syms)}.**\n")
        w("Rules (plain English):\n")
        w("> " + inspect.getdoc(registry()[fam]).replace("\n", "\n> ") + "\n")
        w("Parameters:\n\n| Parameter | Value |\n|---|---|")
        for pk, pv in params.items():
            w(f"| {pk} | {pv} |")
        w("")
        rows = []
        for s in syms:
            d = v4["symbols"][s]
            rows.append(("in-sample", s, _fmt(d["is"])))
            if d.get("frozen_validation"):
                rows.append(("validation (frozen)", s, _fmt(d["frozen_validation"])))
            if ck in p6 and s in p6[ck]["symbols"]:
                rows.append(("HOLDOUT", s, _fmt(p6[ck]["symbols"][s]["metrics"])))
        if rows:
            keys = list(rows[0][2])
            w("| Period | Symbol | " + " | ".join(keys) + " |")
            w("|---|---|" + "---|" * len(keys))
            for per, s, f in rows:
                w(f"| {per} | {s} | " + " | ".join(f[k] for k in keys) + " |")
            w("")
        w("Walk-forward (re-optimised over the one-step neighbourhood on 12 months, tested on the next 3):\n")
        for s in syms:
            wf = v4["symbols"][s].get("wf")
            if wf:
                w(f"- {s}: {wf['frac_positive']:.0%} of windows profitable; stitched return "
                  f"{wf['stitched_return']:.1%}, Sharpe {wf['stitched_sharpe']:.2f}, max DD {wf['stitched_max_dd']:.1%}.")
        w("")
        if ck in p5:
            w("Robustness (Phase 5):\n")
            w("| Symbol | DSR (noise) | DSR (trial var.) | SR ann. | SR0 ann. (noise) | MC DD p95 | "
              "MC return p5 | P(loss) | net without top 5% trades | engines agree |")
            w("|---|---|---|---|---|---|---|---|---|---|")
            for s, d in p5[ck]["symbols"].items():
                mc = d["monte_carlo"]
                w(f"| {s} | {d['dsr_noise']['dsr']:.3f} | {d['dsr_trials']['dsr']:.3f} | "
                  f"{d['dsr']['sr_annual']:.2f} | {d['dsr_noise']['sr0_annual']:.2f} | {mc['dd_p95']:.1%} | "
                  f"{mc['ret_p5']:.1%} | {mc['prob_loss']:.0%} | ${d['trimmed_net']:,.0f} | "
                  f"{all(x['ok'] for x in d['event_agree'].values())} |")
            w("")
        try:
            charts(fam, params, bar, syms, include_holdout=ck in p6,
                   title=f"{fam} {bar}" + ("" if ck in p6 else " (research period; holdout untouched)"))
            w("![equity](equity_curve.png)\n\n![drawdown](drawdown_curve.png)\n")
            w("Chart data: `equity_curves.csv`.\n")
        except Exception as e:  # charts are secondary; never hide the verdict
            w(f"_Charts could not be drawn: {e}_\n")

    w("## How this could still be overfit\n")
    w("- **Selection across many trials.** Thousands of configurations were tried. The Deflated Sharpe "
      "Ratio corrects for that only approximately. Its `noise` variant assumes trial Sharpes vary only "
      "by estimation noise; the literal cross-trial variant is far stricter. Correlated trials make N "
      "an overcount, so DSR errs on the strict side.")
    w("- **Researcher degrees of freedom outside the log.** Family design, parameter grids, cost model, "
      "gates and the DSR variant were chosen by people looking at the in-sample results of the first family "
      "(ORB). That choice set is not in N.")
    w("- **Regime dependence.** 2020-2026 crypto covers a bubble, a crash and a recovery; edges that exist "
      "in one regime can vanish. Three symbols are highly correlated, so 'works on 2 symbols' is weaker "
      "evidence than it sounds.")
    w("- **Execution model.** Next-open fills with fixed slippage ignore queue position, partial fills, "
      "latency and market impact; 1-minute bars hide intrabar order of stop vs target (stop assumed first).")
    w("- **The holdout is one sample.** 15 months is short for an intraday Sharpe; passing it once can be luck, "
      "and failing it once can be bad luck. Forward paper trading on new data is the next test.\n")
    w("## Lab notes\n")
    notes = C.RESULTS_DIR / "LAB_NOTES.md"
    if notes.exists():
        w(notes.read_text().split("\n", 1)[1])
    (C.RESULTS_DIR / "report.md").write_text("\n".join(L))
    print(f"report written: {C.RESULTS_DIR / 'report.md'}")
