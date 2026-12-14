"""Features for week t must only use information available before t (except known-future regressors)."""

import numpy as np
import pandas as pd

from forecasting.data import build_exog
from forecasting.features import fourier_terms, make_mlforecast

LAGS = [1, 2, 4, 8, 13, 26, 52]


def _features(df: pd.DataFrame) -> pd.DataFrame:
    mlf = make_mlforecast({}, "W-SAT", LAGS, [4, 13, 26], ["week", "month"], scale=False)
    return mlf.preprocess(df[["unique_id", "ds", "y"]], dropna=False)


def test_lag_features_equal_past_values(weekly):
    df = weekly[weekly.unique_id == weekly.unique_id.iloc[0]].sort_values("ds").reset_index(drop=True)
    feats = _features(df)
    t = 120
    assert feats.loc[t, "lag1"] == df.loc[t - 1, "y"]
    assert feats.loc[t, "lag52"] == df.loc[t - 52, "y"]
    roll = [c for c in feats.columns if "rolling_mean" in c and "4" in c][0]
    assert np.isclose(feats.loc[t, roll], df.loc[t - 4 : t - 1, "y"].mean())


def test_changing_the_future_does_not_change_past_features(weekly):
    df = weekly[weekly.unique_id == weekly.unique_id.iloc[0]].sort_values("ds").reset_index(drop=True)
    t = 150
    before = _features(df).drop(columns=["y"]).loc[: t]
    df2 = df.copy()
    df2.loc[t:, "y"] = df2.loc[t:, "y"] * 10 + 999  # change y at t and later
    after = _features(df2).drop(columns=["y"]).loc[: t]
    pd.testing.assert_frame_equal(before, after)


def test_price_index_uses_only_past_prices(base_cfg):
    weeks = pd.date_range("2020-01-04", periods=30, freq="W-SAT")
    weekly = pd.DataFrame({"unique_id": "CA_1__FOODS_1", "ds": weeks, "store_id": "CA_1", "state_id": "CA",
                           "dept_id": "FOODS_1", "wm_yr_wk": np.arange(11101, 11131)})
    prices = pd.DataFrame({"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": np.arange(11101, 11131), "sell_price": 2.0})
    cal = pd.DataFrame({"date": pd.date_range("2020-01-04", periods=210), "wm_yr_wk": np.repeat(np.arange(11101, 11131), 7)})
    for c in ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]:
        cal[c] = None
    for s in ["CA", "TX", "WI"]:
        cal[f"snap_{s}"] = 0
    base = build_exog(weekly, prices, cal, base_cfg)
    prices2 = prices.copy()
    prices2.loc[prices2.wm_yr_wk >= 11120, "sell_price"] = 9.0  # future price change at week index 19
    changed = build_exog(weekly, prices2, cal, base_cfg)
    pd.testing.assert_series_equal(base.price_index[:19], changed.price_index[:19])
    assert changed.price_index[19] > 1  # the week itself sees its own (known, planned) price


def test_fourier_terms_depend_only_on_date():
    a = fourier_terms(pd.date_range("2015-01-03", periods=10, freq="W-SAT"), 2)
    b = fourier_terms(pd.date_range("2014-01-04", periods=62, freq="W-SAT"), 2).tail(10).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
