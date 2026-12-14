import numpy as np
import pandas as pd
import pytest

from src import data, engine


def synth(n_days=3, bar="5m", seed=0, start="2022-01-03"):
    """Synthetic random-walk bars with UTC sessions."""
    step = {"1m": 1, "5m": 5}[bar]
    ts = pd.date_range(start, periods=n_days * 1440 // step, freq=f"{step}min", tz="UTC")
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, len(ts))))
    o = np.r_[100.0, c[:-1]] * (1 + rng.normal(0, 0.0005, len(ts)))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.001, len(ts))))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.001, len(ts))))
    df = pd.DataFrame(dict(ts=ts, open=o, high=h, low=l, close=c,
                           volume=rng.uniform(1, 10, len(ts))))
    df["date"] = df.ts.dt.floor("D")
    df.attrs.update(symbol="BTCUSDT", bar=bar)
    return df


@pytest.fixture(scope="session")
def btc5():
    """A slice of real in-sample data (never touches validation/holdout)."""
    df = data.load_bars("BTCUSDT", "5m", "2022-01-01", "2022-06-30")
    return df
