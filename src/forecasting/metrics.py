"""Forecast accuracy metrics.

Conventions
-----------
* ``WAPE  = sum|y - yhat| / sum|y|``  (volume-weighted; robust to zeros; the headline metric)
* ``Bias  = sum(yhat - y) / sum(y)``  (positive = over-forecast -> excess stock;
  negative = under-forecast -> stock-outs)
* ``MAPE`` skips observations with ``y == 0`` (division by zero) and reports how many were skipped.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def _arr(x: Iterable[float]) -> np.ndarray:
    return np.asarray(x, dtype=float)


def mae(y: Iterable[float], yhat: Iterable[float]) -> float:
    """Mean absolute error."""
    y, yhat = _arr(y), _arr(yhat)
    return float(np.mean(np.abs(y - yhat)))


def rmse(y: Iterable[float], yhat: Iterable[float]) -> float:
    """Root mean squared error."""
    y, yhat = _arr(y), _arr(yhat)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def mape(y: Iterable[float], yhat: Iterable[float]) -> tuple[float, int]:
    """Mean absolute percentage error (in %), skipping y == 0.

    Returns ``(mape, n_excluded)``. If every actual is zero, MAPE is NaN.
    """
    y, yhat = _arr(y), _arr(yhat)
    mask = y != 0
    n_excluded = int((~mask).sum())
    if not mask.any():
        return float("nan"), n_excluded
    return float(np.mean(np.abs((y[mask] - yhat[mask]) / y[mask])) * 100), n_excluded


def wape(y: Iterable[float], yhat: Iterable[float]) -> float:
    """Weighted absolute percentage error (in %): sum|y - yhat| / sum|y|."""
    y, yhat = _arr(y), _arr(yhat)
    denom = np.sum(np.abs(y))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.abs(y - yhat)) / denom * 100)


def bias(y: Iterable[float], yhat: Iterable[float]) -> float:
    """Forecast bias (in %): sum(yhat - y) / sum(y). Positive = over-forecast."""
    y, yhat = _arr(y), _arr(yhat)
    denom = np.sum(y)
    if denom == 0:
        return float("nan")
    return float(np.sum(yhat - y) / denom * 100)


def smape(y: Iterable[float], yhat: Iterable[float]) -> float:
    """Symmetric MAPE (in %, 0-200). Pairs where both y and yhat are 0 count as 0 error."""
    y, yhat = _arr(y), _arr(yhat)
    denom = np.abs(y) + np.abs(yhat)
    ratio = np.where(denom == 0, 0.0, 2 * np.abs(y - yhat) / np.where(denom == 0, 1, denom))
    return float(np.mean(ratio) * 100)


def coverage(y: Iterable[float], lo: Iterable[float], hi: Iterable[float]) -> float:
    """Share (in %) of actuals that fall inside [lo, hi]."""
    y, lo, hi = _arr(y), _arr(lo), _arr(hi)
    return float(np.mean((y >= lo) & (y <= hi)) * 100)


def all_metrics(y: Iterable[float], yhat: Iterable[float]) -> dict[str, float]:
    """Every metric at once, as a flat dict."""
    m, n_ex = mape(y, yhat)
    return {
        "WAPE": wape(y, yhat),
        "Bias": bias(y, yhat),
        "MAE": mae(y, yhat),
        "RMSE": rmse(y, yhat),
        "MAPE": m,
        "MAPE_excluded": n_ex,
        "sMAPE": smape(y, yhat),
        "n": int(len(_arr(y))),
    }


def evaluate(df: pd.DataFrame, models: list[str], by: list[str] | None = None, y_col: str = "y") -> pd.DataFrame:
    """Compute all metrics for every model column, optionally per group.

    Returns a long table: [*by, model, WAPE, Bias, MAE, RMSE, MAPE, MAPE_excluded, sMAPE, n].
    """
    rows = []
    groups = [((), df)] if not by else df.groupby(by, observed=True)
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        for m in models:
            if m not in g.columns:
                continue
            sub = g[[y_col, m]].dropna()
            rec = dict(zip(by or [], key, strict=False))
            rec["model"] = m
            rec.update(all_metrics(sub[y_col], sub[m]))
            rows.append(rec)
    return pd.DataFrame(rows)
