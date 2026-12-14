# Weekly retail demand forecasting (M5 / Walmart)

![CI](https://github.com/SiddharthMuneshwar26/demand-forecasting/actions/workflows/ci.yml/badge.svg)

An end-to-end, production-style forecasting project: **weekly unit demand for 70 store x department
series**, 8 weeks ahead. It covers data quality checks, statistical, ML and ensemble models, rolling-origin
backtesting, error analysis, MLflow tracking and model registry, monitoring, and automated retraining with a fallback.

> Every number in this README comes from an actual run (`bash scripts/run_all.sh`). The full set is in
> [RESULTS.md](RESULTS.md), which is generated from the files in `reports/`.

## Business problem

A retailer's supply chain team needs a forecast of **how many units each store will sell in each department over
the next 8 weeks**. It feeds inventory and replenishment planning (orders, safety stock, labour). The accuracy
metric that matters is **volume-weighted error (WAPE)**: a 10% error on FOODS_3 (49% of all units) matters far more
than the same error on a tiny department. **Bias** matters too. Systematic under-forecasting means stock-outs and
lost sales. Systematic over-forecasting means excess inventory and markdowns.

## Data

[M5 Forecasting](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Walmart): daily unit sales for
30,490 items in 10 stores in 3 US states (CA, TX, WI), Jan 2011 - May 2016, with **sell prices**, an **event
calendar** (sporting, cultural, national, religious) and **SNAP** (food-stamp) days per state. Downloaded from
Nixtla's public mirror of the competition files.

Preparation (`src/forecasting/data.py`, memory-safe): read the wide file with `int16` day columns, **aggregate to
store x department before melting** (70 rows instead of 59M), then roll up daily to **Walmart weeks** (Saturday
start) and drop the final 2-day partial week. Result: **70 series x 277 weeks = 19,390 rows, 66.8M units**.

Known-future regressors per series-week: mean price, two price indices (vs a *shifted* trailing 13-week mean, so
no leakage), event-day count and type flags, SNAP days for the store's state, and holiday-week flags (Christmas,
Thanksgiving, Super Bowl, other major holidays). The data-quality report is in
[reports/data_quality.md](reports/data_quality.md). There are no missing weeks or negative values. 24 zero-sales
store-days are all on 25 December (store closures). 8.5% of weeks were flagged as STL/IQR outliers and kept, not deleted.

## Approach

| Step | What |
|---|---|
| EDA | [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb): trend (+4.6%/yr), seasonality, STL, ACF/PACF, ADF + KPSS, price / event / SNAP effects |
| Validation | **Rolling-origin backtest**: 6 windows x 8 weeks, step 8, expanding window. The **last 8 weeks are a holdout**, scored once at the end |
| Baselines | Naive, SeasonalNaive (52), WindowAverage (8) |
| Statistical | AutoETS, MSTL (STL + ETS), AutoARIMA with Fourier terms, ARIMAX with Fourier + price/SNAP/holiday regressors (the SARIMAX-style model), Prophet with event/SNAP/price regressors |
| ML | **One global LightGBM** over all 70 series (mlforecast, recursive): lags 1-52, rolling mean/std, calendar, static ids, known-future regressors. XGBoost with the same features for comparison |
| Tuning | Optuna, 30 trials, objective = WAPE on backtest windows 1-4 only |
| Ensemble | Mean of the best statistical model (MSTL_ETS) and tuned LightGBM |
| Metrics | WAPE (headline), Bias, MAE, RMSE, MAPE (zeros skipped and counted), sMAPE, 80% interval coverage, FVA vs SeasonalNaive |
| MLOps | MLflow (sqlite) runs + **Model Registry with `@champion` / `@challenger` aliases**, monitoring (accuracy, data quality, PSI/KS drift), retrain with promote/keep/fallback |

## Results (6-window backtest, mean over windows)

| model | WAPE % | Bias % | MAE | RMSE | FVA vs SeasonalNaive |
|---|---:|---:|---:|---:|---:|
| **Ensemble (MSTL_ETS + LightGBM_tuned)** | **7.04** | -1.24 | 276.2 | 491.9 | 53.2% |
| LightGBM_tuned | 7.25 | -1.06 | 283.5 | 509.8 | 51.9% |
| MSTL_ETS | 7.85 | -1.41 | 308.4 | 548.4 | 47.8% |
| LightGBM (default params) | 7.93 | +0.18 | 309.6 | 562.5 | 47.4% |
| XGBoost | 8.04 | -0.11 | 314.1 | 577.2 | 46.6% |
| ARIMAX (Fourier + exog) | 8.10 | -1.13 | 317.5 | 549.6 | 46.2% |
| AutoARIMA + Fourier | 8.48 | -0.59 | 331.9 | 589.6 | 43.7% |
| Prophet | 9.66 | -3.28 | 378.9 | 688.0 | 35.9% |
| AutoETS (non-seasonal) | 9.79 | -1.13 | 383.3 | 700.3 | 35.0% |
| WindowAverage | 10.07 | -2.14 | 395.7 | 728.9 | 33.1% |
| Naive | 11.68 | -0.73 | 455.8 | 852.2 | 22.5% |
| SeasonalNaive | 15.06 | -8.24 | 589.3 | 991.2 | - |

**Final holdout (8 weeks, scored once):** champion ensemble **WAPE 7.83%, bias -2.70%** vs SeasonalNaive
**16.42%, -14.11%**. Holdout error is higher than backtest error (7.04%) but within the 20% monitoring tolerance.

Other findings:
- **Ablation:** dropping all known-future regressors raises tuned LightGBM WAPE from 7.25% to 7.97%, and it was
  worse in all 6 windows. Dropping only price: 7.47%. Dropping lags 26/52: 7.39%.
- **Tuning:** WAPE on the tuning windows fell from 7.94% to 7.32%. On windows 5-6, which the tuner never saw,
  it fell from 7.90% to 7.10%.
- **Error by horizon:** 5.35% one week ahead rising to 8.51% eight weeks ahead.
- **Hardest slices:** HOBBIES_2 (16.0% WAPE, 0.8% of volume) and store CA_2 (10.5%, after a level shift in 2015).
- **Intervals:** the 80% intervals are too narrow. LightGBM conformal coverage was 66.9% in backtest and 66.1% on
  the holdout.
- **Retraining:** on the newest window, tuned LightGBM alone (7.58%) beat the ensemble champion (7.83%). The policy
  promoted it (registry v1 -> v2).

![actual vs forecast](reports/figures/actual_vs_forecast.png)
![WAPE by horizon](reports/figures/wape_by_horizon.png)

## How to run

```powershell
# Windows PowerShell (Python 3.12)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -r requirements-optional.txt   # Prophet (optional)
pip install -e . --no-deps

demand-forecast prepare      # downloads M5 (~48 MB) into data/raw, writes data/processed + reports/data_quality.md
demand-forecast tune         # Optuna (about 1.5 min)
demand-forecast backtest     # all models x 6 windows + reports/figures (about 3 min)
demand-forecast train        # fit champion, register in MLflow as demand_forecaster@champion
demand-forecast forecast     # "today" = start of holdout; writes reports/forecasts/
demand-forecast forecast --inject-dq-failure   # see the SeasonalNaive fallback fire
demand-forecast monitor      # reports/monitoring_report.md (+ holdout score)
demand-forecast retrain      # reports/retrain_report.md (promote / keep / fallback)

pytest -q                    # 39 tests, uses only tests/fixtures (no big download)
ruff check src tests databricks
python scripts/make_results.py   # regenerate RESULTS.md from reports/
```

Or run everything in order with `bash scripts/run_all.sh` (Git Bash). Total runtime is about 5.5 minutes on a laptop.

**MLflow UI:** `mlflow ui --backend-store-uri sqlite:///mlflow.db` and open http://127.0.0.1:5000. You will see
one parent run per pipeline step, with a child run per model in `backtest`. Registered models are under
*Models -> demand_forecaster* (aliases `champion`, `challenger`).

## Project structure

```
config.yaml                    every setting (horizon, windows, features, thresholds, MLflow names)
src/forecasting/
  data.py        download, memory-safe aggregation, weekly table, exogenous features
  quality.py     data-quality checks (pass/warn/fail) + STL/IQR outlier flags
  features.py    lags / rolling / calendar / Fourier features (mlforecast recipe)
  models.py      one fit/predict interface for baselines, stats, Prophet, LightGBM/XGBoost, ensemble
  backtest.py    rolling-origin windows and the backtest loop
  metrics.py     MAE, RMSE, MAPE, WAPE, Bias, sMAPE, coverage
  tune.py        Optuna search
  registry.py    MLflow logging, pyfunc wrapper, registry aliases
  monitor.py     accuracy, PSI, KS drift checks
  retrain.py     promote / keep / fallback decision policy
  reporting.py   leaderboard, FVA, slices, plots
  pipeline.py    the CLI steps
  cli.py         typer entry point: demand-forecast <step>
notebooks/       01_eda.ipynb, 02_model_results.ipynb (read outputs only)
tests/           pytest (metrics, leakage, windows, data quality, drift, retrain policy, CLI smoke + fallbacks)
reports/         generated tables, figures, forecasts, monitoring / retrain reports
databricks/      notebook source, Jobs JSON, step-by-step guide (prepared, not yet run on Databricks)
.github/workflows/ci.yml       ruff + pytest on every push / PR
```

## Documentation

- [RESULTS.md](RESULTS.md): every table (leaderboard, FVA, slices, bias, ablation, tuning, coverage, holdout, monitoring, retrain)
- [DECISIONS.md](DECISIONS.md): every choice and why, plus what was skipped
- [MODEL_CARD.md](MODEL_CARD.md): intended use, assumptions, limitations, monitoring and fallback policy
- [INTERVIEW_NOTES.md](INTERVIEW_NOTES.md): walkthrough script and Q&A
- [databricks/README.md](databricks/README.md): how to run on Databricks Free Edition

## Databricks

`databricks/` holds a Databricks notebook (Delta tables `main.forecasting.*`, Databricks MLflow, Unity Catalog
model `main.forecasting.demand_forecaster@champion`) and a Jobs/Workflows definition (prepare -> train -> forecast ->
monitor, weekly). **It was prepared for Databricks and the same code was tested locally. It has not been run on
a Databricks workspace.**

## Limitations

- Aggregated level (store x department, weekly). Item-level, intermittent demand is a different problem.
- Sales are not demand: M5 has no stock-out flags, so lost sales during stock-outs are invisible (censored demand).
- Exogenous regressors (prices, events, SNAP) are assumed **known in advance**. That is true for a planned
  calendar and planned prices, but a real deployment must use the price plan as it was known at forecast time.
- M5 is US grocery and general merchandise, not tyres. The method transfers; the numbers and drivers do not.
- One holdout window of 8 weeks is a small sample. Intervals are under-calibrated (see RESULTS.md section 7).

## Repository

https://github.com/SiddharthMuneshwar26/demand-forecasting (CI: ruff + pytest on every push).
