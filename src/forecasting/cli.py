"""Command-line entry points: prepare, tune, backtest, train, forecast, monitor, retrain, all.

Usage (from the project root)::

    demand-forecast prepare
    demand-forecast tune --n-trials 30
    demand-forecast backtest
    demand-forecast train
    demand-forecast forecast
    demand-forecast monitor
    demand-forecast retrain
"""

from __future__ import annotations

import logging
import os
import warnings

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings("ignore")

import typer  # noqa: E402

from . import pipeline as P  # noqa: E402
from .config import load_config  # noqa: E402

app = typer.Typer(add_completion=False, help="Weekly store x department demand forecasting (M5).")
CFG = typer.Option("config.yaml", "--config", "-c", help="Path to config.yaml")
JOBS = typer.Option(8, "--n-jobs", help="Parallel processes for statistical models / Prophet")


def _setup(config: str) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("cmdstanpy", "prophet", "mlflow", "alembic", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return load_config(config)


@app.command()
def prepare(config: str = CFG) -> None:
    """Download M5, aggregate to store x dept x week, build exogenous features, write the data-quality report."""
    typer.echo(P.step_prepare(_setup(config)))


@app.command()
def tune(config: str = CFG, n_trials: int = typer.Option(None, help="Override tuning.n_trials")) -> None:
    """Optuna search for LightGBM on the first backtest windows."""
    r = P.step_tune(_setup(config), n_trials)
    typer.echo(f"best WAPE {r['best_wape']:.3f} (default {r['default_wape']:.3f})")


@app.command()
def backtest(config: str = CFG, models: str = typer.Option(None, help="Comma-separated model names"), n_jobs: int = JOBS) -> None:
    """Rolling-origin backtest of all models + leaderboard, FVA, slices and plots."""
    r = P.step_backtest(_setup(config), models.split(",") if models else None, n_jobs)
    typer.echo(r["leaderboard"][["model", "WAPE", "Bias", "MAE", "RMSE", "MAPE"]].round(2).to_string(index=False))
    typer.echo(f"champion: {r['champion']['model']}")


@app.command()
def train(config: str = CFG, n_jobs: int = JOBS) -> None:
    """Fit the backtest winner on all data before 'today' and register it as @champion."""
    typer.echo(P.step_train(_setup(config), n_jobs))


@app.command()
def forecast(config: str = CFG, inject_dq_failure: bool = typer.Option(False, help="Corrupt input to demo the fallback")) -> None:
    """Forecast the next 8 weeks with @champion (SeasonalNaive fallback on any failure)."""
    typer.echo(P.step_forecast(_setup(config), inject_dq_failure))


@app.command()
def monitor(config: str = CFG) -> None:
    """Score the served forecast against arrived actuals; data quality and drift checks."""
    r = P.step_monitor(_setup(config))
    typer.echo(r["checks"].to_string(index=False))
    typer.echo(f"overall: {r['status']}")


@app.command()
def retrain(config: str = CFG, n_jobs: int = JOBS) -> None:
    """Retrain, validate challenger vs champion, promote / keep / fall back."""
    r = P.step_retrain(_setup(config), n_jobs)
    typer.echo(f"{r['decision'].action}: {r['decision'].reason}")


@app.command(name="all")
def run_all(config: str = CFG, n_jobs: int = JOBS) -> None:
    """Run every step in order."""
    cfg = _setup(config)
    P.step_prepare(cfg)
    P.step_tune(cfg)
    P.step_backtest(cfg, None, n_jobs)
    P.step_train(cfg, n_jobs)
    P.step_forecast(cfg)
    P.step_monitor(cfg)
    P.step_retrain(cfg, n_jobs)


if __name__ == "__main__":
    app()
