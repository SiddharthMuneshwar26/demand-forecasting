"""Optuna hyper-parameter search for the global LightGBM model.

Objective = mean WAPE over the FIRST `tuning_windows` backtest windows only. The remaining windows are
never seen by the tuner, so their scores stay an honest estimate of tuned performance.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import optuna
import pandas as pd

from .backtest import Window, run_backtest
from .metrics import wape
from .models import build_model

log = logging.getLogger(__name__)


def suggest_params(trial: optuna.Trial) -> dict[str, Any]:
    """LightGBM search space."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1500, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "objective": trial.suggest_categorical("objective", ["l2", "l1", "huber"]),
    }


def window_wape(bt: pd.DataFrame, model: str) -> float:
    """Mean over windows of the pooled WAPE within each window."""
    return float(bt.groupby("window").apply(lambda g: wape(g["y"], g[model]), include_groups=False).mean())


def tune(df: pd.DataFrame, windows: list[Window], cfg: dict[str, Any], n_trials: int, mlflow_cb: Any = None) -> tuple[dict[str, Any], optuna.Study]:
    """Run the study; returns (best_params, study)."""
    h = cfg["forecast"]["horizon"]
    sampler = optuna.samplers.TPESampler(seed=cfg["seed"])
    study = optuna.create_study(direction="minimize", sampler=sampler, study_name="lgbm_wape")
    # Seed the study with the hand-picked defaults so tuning can only match or beat them
    study.enqueue_trial({k: v for k, v in cfg["models"]["lgbm_params"].items() if k in {
        "n_estimators", "learning_rate", "num_leaves", "min_child_samples", "subsample", "colsample_bytree", "reg_lambda", "objective"}})

    def objective(trial: optuna.Trial) -> float:
        params = {**suggest_params(trial), "verbosity": -1}
        model_cfg = {**cfg, "models": {**cfg["models"], "conformal_windows": 0}}
        bt = run_backtest(df, {"LightGBM_tuned": lambda: build_model("LightGBM_tuned", model_cfg, params=params)}, windows, h)
        score = window_wape(bt, "LightGBM_tuned")
        if mlflow_cb:
            mlflow_cb(trial.number, params, score)
        return score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = {**study.best_params, "subsample_freq": 1, "verbosity": -1}
    log.info("best WAPE %.3f with %s", study.best_value, best)
    return best, study


def save_params(params: dict[str, Any], path: str | Path, extra: dict[str, Any] | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"params": params, **(extra or {})}, fh, indent=2)


def load_params(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)["params"]
