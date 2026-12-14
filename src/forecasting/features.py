"""Feature engineering: Fourier terms, calendar features and the mlforecast feature pipeline.

Leakage rules
-------------
* Lags start at 1 week, so the feature row for week t only sees y up to t-1.
* Rolling mean / std are computed on the *lag-1* series (mlforecast ``lag_transforms`` keyed by lag 1),
  so the window for week t covers t-1 ... t-w.
* For multi-step (recursive) forecasting, mlforecast feeds its own predictions back in as lags.
* Exogenous features (price, events, SNAP) are "known-future" regressors: their value for week t is
  known in advance (planned prices, the event calendar), so using the value at t is not leakage.
* Price indices are divided by a *shifted* trailing mean (see data.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean, RollingStd
from mlforecast.target_transforms import LocalStandardScaler

WEEKS_PER_YEAR = 365.25 / 7
_EPOCH = pd.Timestamp("2000-01-01")


def week_of_year(dates: pd.DatetimeIndex) -> np.ndarray:
    """ISO week number (1-53)."""
    return pd.DatetimeIndex(dates).isocalendar().week.to_numpy().astype(int)


def month(dates: pd.DatetimeIndex) -> np.ndarray:
    return pd.DatetimeIndex(dates).month.to_numpy()


def quarter(dates: pd.DatetimeIndex) -> np.ndarray:
    return pd.DatetimeIndex(dates).quarter.to_numpy()


def year(dates: pd.DatetimeIndex) -> np.ndarray:
    return pd.DatetimeIndex(dates).year.to_numpy()


DATE_FEATURES = {"week": week_of_year, "month": month, "quarter": quarter, "year": year}


def fourier_terms(ds: pd.Series | pd.DatetimeIndex, k: int, period: float = WEEKS_PER_YEAR) -> pd.DataFrame:
    """Deterministic yearly Fourier terms computed from the calendar date itself.

    Because they depend only on the date (not on where a training set starts), the same function
    produces consistent values for training and for any future horizon.
    """
    t = (pd.to_datetime(pd.Series(ds)).reset_index(drop=True) - _EPOCH).dt.days.to_numpy() / 7.0
    out = {}
    for i in range(1, k + 1):
        out[f"sin{i}"] = np.sin(2 * np.pi * i * t / period)
        out[f"cos{i}"] = np.cos(2 * np.pi * i * t / period)
    return pd.DataFrame(out)


def add_fourier(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Append Fourier columns to a frame that has a ``ds`` column."""
    f = fourier_terms(df["ds"], k)
    f.index = df.index
    return pd.concat([df, f], axis=1)


def lag_transforms(windows: list[int]) -> dict[int, list[Any]]:
    """Rolling mean and std over `windows`, applied to lag 1 (i.e. strictly past values)."""
    tfms: list[Any] = []
    for w in windows:
        tfms += [RollingMean(window_size=w), RollingStd(window_size=w)]
    return {1: tfms}


def make_mlforecast(
    models: dict[str, Any],
    freq: str,
    lags: list[int],
    rolling_windows: list[int],
    date_features: list[str],
    scale: bool = True,
) -> MLForecast:
    """Build the global ML forecaster (recursive multi-step) with the project's feature recipe."""
    return MLForecast(
        models=models,
        freq=freq,
        lags=lags,
        lag_transforms=lag_transforms(rolling_windows),
        date_features=[DATE_FEATURES[d] for d in date_features],
        target_transforms=[LocalStandardScaler()] if scale else None,
        num_threads=1,
    )


def to_categoricals(df: pd.DataFrame, cols: list[str], categories: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Cast static id columns to pandas categoricals with a fixed category list (stable codes)."""
    df = df.copy()
    for c in cols:
        cats = categories[c] if categories and c in categories else sorted(df[c].astype(str).unique())
        df[c] = pd.Categorical(df[c].astype(str), categories=cats)
    return df
