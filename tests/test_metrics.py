"""Metrics checked against hand-computed values (including zeros in the actuals)."""

import math

import numpy as np
import pandas as pd
import pytest

from forecasting.metrics import all_metrics, bias, coverage, evaluate, mae, mape, rmse, smape, wape

Y = [10, 0, 20, 30]
YHAT = [12, 1, 18, 33]
# abs errors: 2, 1, 2, 3 (sum 8); signed errors: +2, +1, -2, +3 (sum 4); sum(y) = 60


def test_mae_rmse():
    assert mae(Y, YHAT) == pytest.approx(2.0)
    assert rmse(Y, YHAT) == pytest.approx(math.sqrt((4 + 1 + 4 + 9) / 4))


def test_wape_handles_zero_actuals():
    assert wape(Y, YHAT) == pytest.approx(8 / 60 * 100)


def test_bias_sign_positive_means_over_forecast():
    assert bias(Y, YHAT) == pytest.approx(4 / 60 * 100)
    assert bias([10, 10], [8, 8]) == pytest.approx(-20.0)


def test_mape_skips_zeros_and_counts_them():
    value, excluded = mape(Y, YHAT)
    assert excluded == 1
    assert value == pytest.approx((0.2 + 0.1 + 0.1) / 3 * 100)


def test_all_zero_actuals():
    value, excluded = mape([0, 0], [1, 2])
    assert math.isnan(value) and excluded == 2
    assert math.isnan(wape([0, 0], [1, 2]))


def test_smape():
    expected = np.mean([4 / 22, 2 / 1, 4 / 38, 6 / 63]) * 100
    assert smape(Y, YHAT) == pytest.approx(expected)
    assert smape([0], [0]) == 0.0


def test_coverage():
    assert coverage([1, 2, 3, 4], [0, 0, 0, 5], [2, 2, 2, 6]) == pytest.approx(50.0)


def test_all_metrics_keys():
    m = all_metrics(Y, YHAT)
    assert {"WAPE", "Bias", "MAE", "RMSE", "MAPE", "MAPE_excluded", "sMAPE", "n"} <= set(m)
    assert m["n"] == 4


def test_evaluate_groups():
    df = pd.DataFrame({"g": ["a", "a", "b", "b"], "y": Y, "m1": YHAT})
    out = evaluate(df, ["m1"], by=["g"])
    a = out[out.g == "a"].iloc[0]
    assert a.WAPE == pytest.approx(3 / 10 * 100)
