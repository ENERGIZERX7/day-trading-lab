"""Positive and negative controls for the multiple-testing statistics."""
import numpy as np
import pandas as pd

from src import validate

T, N = 1369, 15000


def daily(sr_annual, seed):
    rng = np.random.default_rng(seed)
    mu = sr_annual / np.sqrt(365) * 0.01
    return rng.normal(mu, 0.01, T)


def test_dsr_rejects_noise_even_best_of_many():
    # best of 200 pure-noise strategies must not pass at N=15000
    best = max((daily(0.0, s) for s in range(200)), key=lambda r: r.mean() / r.std())
    assert validate.deflated_sharpe(best, N, 1 / (T - 1))["dsr"] < 0.95


def test_dsr_accepts_a_strong_real_edge():
    passes = [validate.deflated_sharpe(daily(4.0, s), N, 1 / (T - 1))["dsr"] >= 0.95 for s in range(50)]
    assert np.mean(passes) > 0.8


def test_monte_carlo_shapes():
    tr = pd.DataFrame({"net": [100.0, -50, 80, -40] * 50})
    tr["equity"] = 100_000 + tr.net.cumsum()
    mc = validate.monte_carlo(tr, 100_000, n=200)
    assert 0 <= mc["dd_p50"] <= mc["dd_p95"] < 1
    assert mc["ret_p5"] <= mc["ret_p50"]
