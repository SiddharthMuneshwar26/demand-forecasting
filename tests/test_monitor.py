"""Drift (PSI/KS) and accuracy monitoring."""

import numpy as np
import pandas as pd

from forecasting.monitor import accuracy_checks, drift_checks, psi


def test_psi_identical_is_zero_and_shift_is_large():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 5000)) < 0.02
    assert psi(ref, rng.normal(1.5, 1, 5000)) > 0.2


def test_drift_checks_flag_shift(base_cfg):
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"price": rng.normal(5, 0.2, 2000)})
    cur = pd.DataFrame({"price": rng.normal(6, 0.2, 300)})
    checks, tbl = drift_checks(ref, cur, ["price"], base_cfg)
    assert checks[0].status == "fail" and tbl.PSI.iloc[0] > 0.2


def test_accuracy_check_fails_on_degradation(base_cfg):
    fc = pd.DataFrame({"ds": pd.date_range("2020-01-04", periods=4, freq="W-SAT"), "y": [100.0] * 4, "m": [130.0] * 4})
    checks, trail = accuracy_checks(fc, "m", backtest_wape=10.0, cfg=base_cfg)
    status = {c.name: c.status for c in checks}
    assert status["accuracy_wape"] == "fail" and status["accuracy_bias"] == "fail"
    assert len(trail) == 4


def test_accuracy_check_passes_when_good(base_cfg):
    fc = pd.DataFrame({"ds": pd.date_range("2020-01-04", periods=2, freq="W-SAT"), "y": [100.0, 100.0], "m": [97.0, 102.0]})
    checks, _ = accuracy_checks(fc, "m", backtest_wape=5.0, cfg=base_cfg)
    assert all(c.status == "pass" for c in checks)
