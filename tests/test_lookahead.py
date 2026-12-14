"""Lookahead-bias tests.

1. Engine: an entry signalled on bar i fills at open[i+1], never at close[i].
2. Engine: a strategy that peeks one bar ahead is wildly profitable; the same rule
   shifted to use only completed bars is not. (Proves the engine does not hide or
   neutralise lookahead: the strategy layer must be causal, and test 3 checks that.)
3. Strategy layer, every family: signals computed on data[:k] equal the first k
   signals computed on the full data (truncation test). A deliberately cheating
   strategy must FAIL this check.
4. No position survives a session boundary.
"""
import random

import numpy as np
import pytest

from src import engine
from src.config import CostModel
from src.engine import Signals
from src.strategies import registry
from src.strategies.base import Strategy

from .conftest import synth

ZERO = CostModel(taker_fee=0, half_spread=0, slippage_pct=0, slippage_ticks=0)


def test_fill_at_next_open():
    df = synth(1)
    df.loc[10, "close"] = 100.0
    df.loc[11, "open"] = 123.0       # very different from close[10]
    df.loc[11, ["high", "low"]] = [124.0, 122.0]
    m = engine.make_market(df)
    e = np.zeros(m.n, np.int8); e[10] = 1
    s = Signals(entry=e, stop=np.full(m.n, 50.0), target=np.full(m.n, np.nan), max_bars=1)
    for run in (engine.run_fast, engine.run_event):
        t = run(m, s, ZERO).trades
        assert t.entry_i.iloc[0] == 11
        assert t.entry_px.iloc[0] == pytest.approx(123.0)


class PeekAhead(Strategy):
    """Cheats: trades in the direction of the NEXT bar's body."""
    name = "peek"
    space = {"lag": [0]}

    def signals(self, df, p):
        o, c = df.open.to_numpy(), df.close.to_numpy()
        nxt = np.r_[np.sign(c[1:] - o[1:]), 0]
        prev = np.sign(c - o)                     # causal twin: this bar's body
        d = nxt if p["lag"] == 0 else prev
        n = len(df)
        return Signals(entry=d.astype(np.int8), stop=0.01 * c,
                       target=np.full(n, np.nan), max_bars=1)


def truncation_consistent(strat, df, p, cuts) -> bool:
    full = strat.signals(df, p)
    for k in cuts:
        part = strat.signals(df.iloc[:k].copy(), p)
        for name in ("entry", "stop", "target"):
            a, b = getattr(full, name)[:k], getattr(part, name)
            if not np.allclose(np.nan_to_num(a, nan=-7.7), np.nan_to_num(b, nan=-7.7)):
                return False
        if full.exit is not None and not np.array_equal(full.exit[:k], part.exit):
            return False
    return True


def test_peeking_strategy_is_profitable_and_causal_twin_is_not(btc5):
    m = engine.make_market(btc5)
    cheat = engine.run_fast(m, PeekAhead().signals(btc5, {"lag": 0}), ZERO).metrics()
    honest = engine.run_fast(m, PeekAhead().signals(btc5, {"lag": 1}), ZERO).metrics()
    assert cheat["win_rate"] > 0.9 and cheat["total_return"] > 1.0
    assert honest["win_rate"] < 0.6 and honest["total_return"] < cheat["total_return"] / 10


def test_truncation_detects_cheater(btc5):
    cuts = [500, 2000, 4321]
    assert not truncation_consistent(PeekAhead(), btc5, {"lag": 0}, cuts)
    assert truncation_consistent(PeekAhead(), btc5, {"lag": 1}, cuts)


@pytest.mark.parametrize("cls", list(registry().values()), ids=lambda c: c.name)
def test_every_family_is_causal(cls, btc5):
    rng = random.Random(1)
    cuts = sorted(rng.sample(range(300, len(btc5) - 1), 6)) + [len(btc5) // 2 + 1]
    strat = cls()
    for _ in range(6):
        p = cls.sample(rng)
        assert truncation_consistent(strat, btc5, p, cuts), (cls.name, p)


@pytest.mark.parametrize("cls", list(registry().values()), ids=lambda c: c.name)
def test_flat_by_session_close(cls, btc5):
    m = engine.make_market(btc5)
    rng = random.Random(2)
    for _ in range(4):
        t = engine.run_fast(m, cls().signals(btc5, cls.sample(rng))).trades
        if len(t):
            # independent of the engine's own day ids: compare calendar dates directly
            d_in = btc5.ts.dt.date.to_numpy()[t.entry_i.to_numpy()]
            d_out = btc5.ts.dt.date.to_numpy()[t.exit_i.to_numpy()]
            assert (d_in == d_out).all()


def test_session_ids_match_calendar(btc5):
    m = engine.make_market(btc5)
    assert len(np.unique(m.day)) == btc5.ts.dt.date.nunique()
    assert m.last_bar.sum() == btc5.ts.dt.date.nunique()
    last = btc5.ts[m.last_bar]
    assert ((last.dt.hour == 23) & (last.dt.minute == 55)).mean() > 0.99
