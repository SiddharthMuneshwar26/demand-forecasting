"""Rolling-origin windows never let training data overlap the future."""

import pandas as pd
import pytest

from forecasting.backtest import make_windows, split_window
from forecasting.data import split_holdout


def test_windows_layout(weekly):
    dates = weekly.ds
    wins = make_windows(dates, n_windows=6, h=8, step=8)
    u = sorted(dates.unique())
    assert len(wins) == 6
    assert wins[-1].test_dates[-1] == u[-1]  # ends at the last available week
    for w in wins:
        assert len(w.test_dates) == 8
        assert w.cutoff < min(w.test_dates)
    for a, b in zip(wins, wins[1:], strict=False):
        assert max(a.test_dates) < min(b.test_dates)  # step = h -> non-overlapping test windows
        assert b.cutoff > a.cutoff  # expanding window


def test_split_has_no_future_rows(weekly):
    for w in make_windows(weekly.ds, 6, 8, 8):
        train, test = split_window(weekly, w)
        assert train.ds.max() == w.cutoff
        assert train.ds.max() < test.ds.min()
        assert set(test.ds.unique()) == set(w.test_dates)


def test_not_enough_history():
    with pytest.raises(ValueError):
        make_windows(pd.date_range("2020-01-04", periods=20, freq="W-SAT"), 6, 8, 8)


def test_holdout_is_after_backtest(weekly):
    dev, hold, start = split_holdout(weekly, 8)
    wins = make_windows(dev.ds, 6, 8, 8)
    assert hold.ds.nunique() == 8
    assert max(wins[-1].test_dates) < start
