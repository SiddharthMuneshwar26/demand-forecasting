# Running the pipeline on Databricks (Free Edition)

> Status: **prepared for Databricks, not yet run on Databricks.** Everything here mirrors the local
> pipeline, which was run end to end. Treat this folder as a ready-to-try deployment, not as evidence.

## What maps to what

| Local | Databricks |
|---|---|
| `data/processed/*.parquet` | Unity Catalog **Volume** `/Volumes/main/forecasting/raw/` -> **Delta tables** `main.forecasting.weekly_sales`, `main.forecasting.weekly_exog` |
| `mlflow.db` (sqlite) | Databricks-managed MLflow tracking |
| local Model Registry, alias `champion` | **Unity Catalog** model `main.forecasting.demand_forecaster`, alias `@champion` |
| `reports/forecasts/*.csv` | Delta table `main.forecasting.forecasts` (append, one `origin` per run) |
| `demand-forecast monitor` | Delta table `main.forecasting.forecast_monitoring` |
| CLI steps | **Job / Workflow** `job.json`: prepare -> train -> forecast -> monitor, weekly schedule |

## Steps

1. **Sign up** for Databricks Free Edition and open the workspace (serverless compute only, which is all this needs).
2. **Create the catalog objects** (SQL editor). On Free Edition the default catalog may be named after
   your workspace instead of `main`; if so, pass that name through the `catalog` widget / job parameter.
   ```sql
   CREATE SCHEMA IF NOT EXISTS main.forecasting;
   CREATE VOLUME IF NOT EXISTS main.forecasting.raw;
   ```
3. **Upload data**: run `demand-forecast prepare` locally, then upload `data/processed/weekly.parquet` and
   `data/processed/exog.parquet` to the volume (Catalog Explorer -> `main.forecasting.raw` -> Upload).
4. **Add the repo as a Git folder**: Workspace -> Create -> Git folder -> paste the GitHub URL. The notebook
   imports `src/forecasting` from the Git folder, so the same code runs locally and on Databricks.
   Also commit `reports/best_params.json` (it is in the repo) so the tuned LightGBM parameters are used.
5. **Run interactively first**: open `databricks/forecast_pipeline`, set widget `task = all`, Run all.
   Check: the Delta tables exist, the MLflow experiment shows a run, and Catalog Explorer shows
   `demand_forecaster` with alias `champion`.
6. **Create the Job**: Workflows -> Jobs -> Create -> "Edit as JSON" (or `databricks jobs create --json @databricks/job.json`
   with the Databricks CLI). Update `git_source.git_url` if your fork differs. The schedule is created **paused**;
   unpause it to run every Monday 06:00 IST.

## Notes / differences from local

- Prophet and the statistical models are not part of the Databricks job (LightGBM is the deployed model; it was
  the strongest single model locally). The SeasonalNaive fallback is kept.
- Unity Catalog requires a model **signature**; the notebook infers it from the future-exogenous input frame.
- For larger data you would replace the pandas training with `applyInPandas` per group (local models) or keep
  the global LightGBM on a single node - 70 series x 277 weeks is tiny.
