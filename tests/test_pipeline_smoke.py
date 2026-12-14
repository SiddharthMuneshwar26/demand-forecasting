"""CLI smoke test on the committed 4-series sample: tune -> backtest -> train -> forecast -> monitor -> retrain.

Also exercises the production fallbacks with real (not mocked) components where possible.
"""

import pandas as pd
from typer.testing import CliRunner

from forecasting import pipeline as P
from forecasting.cli import app

runner = CliRunner()


def _run(*args):
    res = runner.invoke(app, list(args), catch_exceptions=False)
    assert res.exit_code == 0, res.output
    return res.output


def test_end_to_end_cli(project):
    _run("tune", "--n-trials", "2")
    out = _run("backtest", "--models", "Naive,SeasonalNaive,MSTL_ETS,LightGBM_tuned", "--n-jobs", "1")
    assert "champion:" in out
    lb = pd.read_csv("reports/leaderboard.csv")
    assert {"SeasonalNaive", "MSTL_ETS", "LightGBM_tuned", "Ensemble"} <= set(lb.model)
    _run("train", "--n-jobs", "1")
    _run("forecast")
    fc = pd.read_csv("reports/forecasts/forecast_2016-03-26.csv")
    assert len(fc) == 4 * 8 and fc.yhat.notna().all() and (fc.model_used != "SeasonalNaive").all()
    out = _run("monitor")
    assert "overall:" in out
    out = _run("retrain", "--n-jobs", "1")
    assert any(k in out for k in ("promote", "keep_champion", "fallback"))


def test_forecast_falls_back_without_champion(project):
    r = P.step_forecast(project)  # empty registry -> loading @champion fails
    assert r["used"] == "fallback_SeasonalNaive"
    fc = pd.read_csv(r["path"])
    assert (fc.model_used == "SeasonalNaive").all() and (fc.yhat == fc.SeasonalNaive).all()


def test_forecast_falls_back_on_bad_data(project):
    r = P.step_forecast(project, inject_dq_failure=True)
    assert r["used"] == "fallback_SeasonalNaive" and "data-quality" in r["reason"]


def test_retrain_falls_back_on_pipeline_error(project, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("simulated outage")

    monkeypatch.setattr(P, "run_checks", boom)
    r = P.step_retrain(project, n_jobs=1)
    assert r["decision"].action == "fallback" and "simulated outage" in r["decision"].reason
    assert list((P.Path("reports/forecasts")).glob("fallback_forecast_*.csv"))
