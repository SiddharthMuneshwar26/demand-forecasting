"""Shared fixtures: a tiny real-data sample (4 series sub-sampled from the processed M5 table)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def weekly() -> pd.DataFrame:
    return pd.read_csv(FIX / "sample_weekly.csv", parse_dates=["ds"])


@pytest.fixture(scope="session")
def exog() -> pd.DataFrame:
    return pd.read_csv(FIX / "sample_exog.csv", parse_dates=["ds"])


@pytest.fixture(scope="session")
def base_cfg() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, weekly: pd.DataFrame, exog: pd.DataFrame, base_cfg: dict) -> dict:
    """A throw-away project folder with the sample data already 'prepared' and a fast config."""
    cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
    cfg["tuning"]["n_trials"] = 2
    cfg["models"]["run_prophet"] = False
    cfg["models"]["conformal_windows"] = 2
    cfg["models"]["lgbm_params"]["n_estimators"] = 50
    cfg["retrain"]["candidates"] = ["MSTL_ETS", "LightGBM_tuned", "Ensemble"]
    (tmp_path / "data" / "processed").mkdir(parents=True)
    weekly.to_parquet(tmp_path / cfg["data"]["weekly_file"], index=False)
    exog.to_parquet(tmp_path / cfg["data"]["exog_file"], index=False)
    for d in cfg["paths"].values():
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    with open(tmp_path / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh)
    monkeypatch.chdir(tmp_path)
    yield cfg
    shutil.rmtree(tmp_path / "mlruns", ignore_errors=True)
