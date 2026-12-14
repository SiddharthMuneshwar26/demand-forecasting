"""Rolling-origin backtesting (time-series cross-validation) with an expanding training window.

Window layout for n_windows=6, h=8, step=8 on the development data (holdout already removed)::

    train ..................... | w1 (8) |
    train ............................. | w2 (8) |
    ...
    train ............................................. | w6 (8) |  <- ends at last dev week

Every model is refit from scratch at each cutoff and only sees data with ``ds <= cutoff``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import Forecaster

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Window:
    """One backtest fold."""

    window: int
    cutoff: pd.Timestamp  # last training date (inclusive)
    test_dates: tuple[pd.Timestamp, ...]


def make_windows(dates: pd.Series | np.ndarray, n_windows: int, h: int, step: int) -> list[Window]:
    """Cutoffs so that the last window ends exactly at the last available date."""
    u = np.sort(pd.to_datetime(pd.Series(dates)).unique())
    n = len(u)
    needed = h + step * (n_windows - 1)
    if needed >= n:
        raise ValueError(f"Not enough history: need > {needed} periods, have {n}")
    windows = []
    for i in range(n_windows):
        test_start = n - h - step * (n_windows - 1 - i)
        cutoff = pd.Timestamp(u[test_start - 1])
        test = tuple(pd.Timestamp(d) for d in u[test_start : test_start + h])
        windows.append(Window(i + 1, cutoff, test))
    return windows


def split_window(df: pd.DataFrame, w: Window) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training part (ds <= cutoff) and test part (the window's h dates)."""
    train = df[df["ds"] <= w.cutoff]
    test = df[df["ds"].isin(w.test_dates)]
    return train, test


def run_backtest(
    df: pd.DataFrame,
    model_factories: dict[str, Callable[[], Forecaster]],
    windows: list[Window],
    h: int,
    level: list[int] | None = None,
    on_model_done: Callable[[str, pd.DataFrame, float], None] | None = None,
) -> pd.DataFrame:
    """Fit/predict every model on every window.

    Returns one row per (unique_id, ds, window) with ``y``, ``cutoff``, ``h_step`` and one column
    per model (+ interval columns where available).
    """
    base_parts = []
    for w in windows:
        _, test = split_window(df, w)
        t = test[["unique_id", "ds", "y"]].copy()
        t["window"] = w.window
        t["cutoff"] = w.cutoff
        t["h_step"] = t["ds"].map({d: i + 1 for i, d in enumerate(w.test_dates)})
        base_parts.append(t)
    result = pd.concat(base_parts, ignore_index=True)

    for name, factory in model_factories.items():
        t0 = time.time()
        parts = []
        for w in windows:
            train, test = split_window(df, w)
            future = test.drop(columns=["y"])
            model = factory().fit(train)
            fc = model.predict(h, future, level=level)
            fc["window"] = w.window
            parts.append(fc)
        fc_all = pd.concat(parts, ignore_index=True)
        elapsed = time.time() - t0
        log.info("backtest %-28s %6.1fs", name, elapsed)
        result = result.merge(fc_all, on=["unique_id", "ds", "window"], how="left")
        if on_model_done is not None:
            on_model_done(name, result, elapsed)
    return result


def model_columns(bt: pd.DataFrame) -> list[str]:
    """Point-forecast columns in a backtest frame."""
    fixed = {"unique_id", "ds", "y", "window", "cutoff", "h_step"}
    return [c for c in bt.columns if c not in fixed and "-lo-" not in c and "-hi-" not in c]
