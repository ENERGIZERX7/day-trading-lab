"""The fast (numba) and event-driven engines must agree."""
import random

import numpy as np
import pytest

from src import engine
from src.engine import Signals
from src.strategies import registry

from .conftest import synth


def random_signals(m, seed):
    rng = np.random.default_rng(seed)
    n = m.n
    entry = rng.choice([-1, 0, 0, 0, 0, 0, 0, 0, 1], n).astype(np.int8)
    stop = m.c * rng.uniform(0.001, 0.01, n)
    target = np.where(rng.random(n) < 0.3, np.nan, stop * rng.uniform(0.5, 3, n))
    ex = rng.random(n) < 0.05
    return Signals(entry, stop, target, ex, max_bars=int(rng.integers(1, 50)))


def assert_agree(a, b, rel=1e-9):
    ta, tb = a.trades, b.trades
    assert len(ta) == len(tb)
    for col in ("entry_i", "exit_i", "side", "reason"):
        assert np.array_equal(ta[col].to_numpy(), tb[col].to_numpy()), col
    for col in ("qty", "entry_px", "exit_px", "net", "equity"):
        np.testing.assert_allclose(ta[col].to_numpy(), tb[col].to_numpy(), rtol=rel, err_msg=col)
    np.testing.assert_array_equal(a.in_pos, b.in_pos)


@pytest.mark.parametrize("seed", range(5))
def test_agree_random_signals_synthetic(seed):
    m = engine.make_market(synth(10, seed=seed))
    s = random_signals(m, seed)
    assert_agree(engine.run_fast(m, s), engine.run_event(m, s))


@pytest.mark.parametrize("seed", range(3))
def test_agree_random_signals_real(btc5, seed):
    m = engine.make_market(btc5)
    s = random_signals(m, seed)
    assert_agree(engine.run_fast(m, s), engine.run_event(m, s))


@pytest.mark.parametrize("cls", list(registry().values()), ids=lambda c: c.name)
def test_agree_strategy_families(cls, btc5):
    m = engine.make_market(btc5)
    rng = random.Random(3)
    for _ in range(3):
        s = cls().signals(btc5, cls.sample(rng))
        a, b = engine.run_fast(m, s), engine.run_event(m, s)
        assert_agree(a, b)
        assert abs(a.metrics()["sharpe"] - b.metrics()["sharpe"]) < 1e-6
