import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bot.config import load_config  # noqa: E402


@pytest.fixture
def cfg():
    return load_config()


def make_daily(n=400, seed=0, drift=0.0005, start="2024-01-01", vol=0.012):
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, vol, n)
    close = 100 * np.exp(np.cumsum(rets))
    open_ = close * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    idx = pd.date_range(start, periods=n, freq="D", tz="UTC") + pd.Timedelta(hours=5)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": 1e6}, index=idx)


def make_intraday(days=30, seed=1):
    from bot.data import add_session_columns

    rng = np.random.default_rng(seed)
    frames = []
    for d in pd.bdate_range("2026-09-01", periods=days):
        idx = pd.date_range(d + pd.Timedelta(hours=9, minutes=30), periods=26, freq="15min", tz="America/New_York")
        r = rng.normal(0.0002, 0.002, 26)
        close = 100 * np.exp(np.cumsum(r)) * (1 + 0.001 * len(frames))
        open_ = np.r_[close[0] / (1 + r[0]), close[:-1]]
        high = np.maximum(open_, close) * 1.001
        low = np.minimum(open_, close) * 0.999
        frames.append(pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": 1e5},
                                   index=idx.tz_convert("UTC")))
    return add_session_columns(pd.concat(frames))


make_daily_fn = make_daily
make_intraday_fn = make_intraday
