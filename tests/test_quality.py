"""Data-quality checks must catch injected problems."""

import numpy as np
import pandas as pd

from forecasting.quality import run_checks


def _base(weekly):
    return weekly[["unique_id", "ds", "y"]].copy()


def test_clean_sample_passes(weekly, exog):
    assert run_checks(_base(weekly), exog, expected_series=4).status == "pass"


def test_duplicates_fail(weekly):
    df = _base(weekly)
    bad = pd.concat([df, df.iloc[[5]]])
    rep = run_checks(bad)
    assert rep.status == "fail" and any(c.name == "duplicates" and c.status == "fail" for c in rep.checks)


def test_negative_and_null_fail(weekly):
    df = _base(weekly)
    df.loc[df.index[3], "y"] = -5
    df.loc[df.index[7], "y"] = np.nan
    names = {c.name for c in run_checks(df).checks if c.status == "fail"}
    assert {"negative_values", "null_target"} <= names


def test_missing_week_fails(weekly):
    df = _base(weekly).drop(index=_base(weekly).index[10])
    names = {c.name for c in run_checks(df).checks if c.status == "fail"}
    assert "missing_weeks" in names


def test_missing_columns_fail(weekly):
    rep = run_checks(_base(weekly).drop(columns=["y"]))
    assert rep.status == "fail" and rep.checks[0].name == "schema"


def test_series_count_and_exog(weekly, exog):
    ex = exog.copy()
    ex.loc[ex.index[0], "price"] = np.nan
    names = {c.name for c in run_checks(_base(weekly), ex, expected_series=70).checks if c.status == "fail"}
    assert {"series_count", "exog_complete"} <= names


def test_volume_shift(weekly):
    df = _base(weekly)
    new = df[df.ds == df.ds.max()].assign(y=lambda x: x.y * 3)
    rep = run_checks(new, reference=df)
    assert any(c.name == "volume_sanity" and c.status == "fail" for c in rep.checks)
