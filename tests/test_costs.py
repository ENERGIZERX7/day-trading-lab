"""Cost model: hand-computed single trade, zero-cost identity, 2x stress."""
import numpy as np
import pytest

from src import engine
from src.config import CostModel
from src.engine import Signals

from .conftest import synth


def one_trade(costs, side=1):
    df = synth(1)
    for col in ("open", "high", "low", "close"):
        df[col] = 100.0
    df.loc[11, ["open", "high", "low", "close"]] = [100.0, 100.5, 99.9, 100.2]
    df.loc[12, ["open", "high", "low", "close"]] = [101.0, 101.0, 101.0, 101.0]
    m = engine.make_market(df)
    e = np.zeros(m.n, np.int8); e[10] = side
    s = Signals(e, np.full(m.n, 2.0), np.full(m.n, np.nan), max_bars=1)
    return engine.run_fast(m, s, costs).trades.iloc[0], engine.run_event(m, s, costs).trades.iloc[0]


def test_hand_computed_long():
    c = CostModel(taker_fee=0.001, half_spread=0.0001, slippage_pct=0.0002, slippage_ticks=1)
    for t in one_trade(c):
        # sized: 1% of 100k / stop 2.0 = 500 units, capped at 100k/100 = 1000 -> 500
        assert t.qty == pytest.approx(500)
        assert t.entry_px == 100.0 and t.exit_px == 101.0      # held 1 bar -> exit next open
        buy = 100.0 * (1 + 0.0001 + 0.0002)                    # 0.02% > 1 tick (0.01%)
        sell = 101.0 * (1 - 0.0001 - 0.0002)
        net = 500 * (sell - buy) - 0.001 * 500 * (buy + sell)
        assert t.net == pytest.approx(net, rel=1e-12)
        assert t.gross == pytest.approx(500.0)
        assert t.cost == pytest.approx(500.0 - net)


def test_tick_floor_applies_when_larger():
    c = CostModel(taker_fee=0, half_spread=0, slippage_pct=0.0001, slippage_ticks=5)  # 5*0.01/100=0.05%
    t, _ = one_trade(c)
    buy, sell = 100.0 * 1.0005, 101.0 * (1 - 0.05 / 101)
    assert t.net == pytest.approx(500 * (sell - buy))


def test_zero_cost_identity():
    t, _ = one_trade(CostModel(0, 0, 0, 0))
    assert t.net == pytest.approx(t.gross) and t.cost == pytest.approx(0)


def test_short_pays_borrow():
    t, _ = one_trade(CostModel(0, 0, 0, 0), side=-1)
    assert t.gross == pytest.approx(-500.0)
    assert t.cost > 0                                         # borrow only


def test_double_costs():
    base = CostModel()
    t1, _ = one_trade(base)
    t2, _ = one_trade(CostModel(multiplier=2.0))
    assert t2.cost == pytest.approx(2 * t1.cost, rel=0.01)
