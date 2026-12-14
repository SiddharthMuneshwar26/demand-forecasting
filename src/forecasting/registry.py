"""MLflow tracking + Model Registry helpers (champion / challenger aliases).

Local backend: ``sqlite:///mlflow.db`` (needed for the Model Registry). Open the UI with::

    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from .models import Forecaster  # noqa: E402

log = logging.getLogger(__name__)


def init_mlflow(cfg: dict[str, Any]) -> None:
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])


def log_frame(df: pd.DataFrame, name: str, artifact_path: str = "tables") -> None:
    """Log a DataFrame as a CSV artifact of the active run."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / name
        df.to_csv(p, index=False)
        mlflow.log_artifact(str(p), artifact_path)


def log_metrics_prefixed(metrics: dict[str, float], prefix: str = "") -> None:
    clean = {f"{prefix}{k}": float(v) for k, v in metrics.items() if v is not None and pd.notna(v)}
    mlflow.log_metrics(clean)


class ForecasterModel(mlflow.pyfunc.PythonModel):
    """pyfunc wrapper: input = future exogenous frame for the horizon, output = point forecasts."""

    def __init__(self, forecaster: Forecaster, meta: dict[str, Any]) -> None:
        self.forecaster = forecaster
        self.meta = meta

    def predict(self, context: Any, model_input: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
        h = int(model_input["ds"].nunique())
        return self.forecaster.predict(h, model_input)


def register_forecaster(
    forecaster: Forecaster, cfg: dict[str, Any], alias: str, meta: dict[str, Any], input_example: pd.DataFrame | None = None
) -> str:
    """Log the fitted forecaster as a pyfunc model in the active run, register it and set an alias.

    Returns the new model version number (string).
    """
    name = cfg["mlflow"]["registered_model"]
    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=ForecasterModel(forecaster, meta),
        registered_model_name=name,
        pip_requirements=["statsforecast", "mlforecast", "lightgbm", "xgboost", "pandas"],
    )
    version = str(info.registered_model_version)
    client = MlflowClient()
    for k, v in meta.items():
        client.set_model_version_tag(name, version, k, str(v))
    client.set_registered_model_alias(name, alias, version)
    log.info("registered %s v%s with alias @%s", name, version, alias)
    return version


def set_alias(cfg: dict[str, Any], alias: str, version: str) -> None:
    MlflowClient().set_registered_model_alias(cfg["mlflow"]["registered_model"], alias, version)


def alias_version(cfg: dict[str, Any], alias: str) -> Any:
    """ModelVersion for an alias, or None if it does not exist."""
    try:
        return MlflowClient().get_model_version_by_alias(cfg["mlflow"]["registered_model"], alias)
    except Exception:  # noqa: BLE001 - mlflow raises a generic RestException when missing
        return None


def load_alias(cfg: dict[str, Any], alias: str) -> tuple[Forecaster, dict[str, Any], str]:
    """Load the forecaster behind ``models:/<name>@<alias>``. Returns (forecaster, tags, version)."""
    name = cfg["mlflow"]["registered_model"]
    mv = MlflowClient().get_model_version_by_alias(name, alias)
    model = mlflow.pyfunc.load_model(f"models:/{name}@{alias}")
    wrapper: ForecasterModel = model.unwrap_python_model()
    return wrapper.forecaster, dict(mv.tags), str(mv.version)
