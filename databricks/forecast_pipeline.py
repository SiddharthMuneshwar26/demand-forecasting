# Databricks notebook source
# ruff: noqa: F821, E402
# MAGIC %md
# MAGIC # Demand forecasting pipeline on Databricks
# MAGIC
# MAGIC Prepared for Databricks (Free Edition / any Unity Catalog workspace) and **tested locally only**.
# MAGIC Run it from a **Git folder** that contains this repository so `src/forecasting` can be imported.
# MAGIC
# MAGIC The `task` widget selects a step so the same notebook backs every task of the Job in `job.json`:
# MAGIC `prepare` -> `train` -> `forecast` -> `monitor`.

# COMMAND ----------

# MAGIC %pip install -q statsforecast==2.1.1 mlforecast==1.1.0 utilsforecast==0.2.17 lightgbm==4.7.0 optuna==5.1.0 pyyaml typer tabulate

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import sys

import mlflow
import pandas as pd

dbutils.widgets.text("task", "all")
dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "forecasting")
dbutils.widgets.text("volume_path", "/Volumes/main/forecasting/raw")
TASK = dbutils.widgets.get("task")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
VOLUME = dbutils.widgets.get("volume_path")

SALES_TABLE = f"{CATALOG}.{SCHEMA}.weekly_sales"        # three-level Unity Catalog names
EXOG_TABLE = f"{CATALOG}.{SCHEMA}.weekly_exog"
FORECAST_TABLE = f"{CATALOG}.{SCHEMA}.forecasts"
MONITOR_TABLE = f"{CATALOG}.{SCHEMA}.forecast_monitoring"
UC_MODEL = f"{CATALOG}.{SCHEMA}.demand_forecaster"

# Make the repo's package importable (Git folder layout: <repo>/databricks/this_notebook)
repo_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
sys.path.insert(0, os.path.join(repo_root, "src"))
from forecasting.config import load_config
from forecasting.metrics import all_metrics
from forecasting.models import build_model
from forecasting.registry import ForecasterModel

cfg = load_config(os.path.join(repo_root, "config.yaml"))
H = cfg["forecast"]["horizon"]
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

# COMMAND ----------

# MAGIC %md ## 1. prepare - processed parquet (from `demand-forecast prepare`) -> Delta tables

# COMMAND ----------

if TASK in ("prepare", "all"):
    weekly = pd.read_parquet(f"{VOLUME}/weekly.parquet")
    exog = pd.read_parquet(f"{VOLUME}/exog.parquet")
    spark.createDataFrame(weekly).write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(SALES_TABLE)
    spark.createDataFrame(exog).write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(EXOG_TABLE)
    print(spark.table(SALES_TABLE).count(), "rows written to", SALES_TABLE)

# COMMAND ----------


def load_frame() -> pd.DataFrame:
    weekly = spark.table(SALES_TABLE).toPandas()
    exog = spark.table(EXOG_TABLE).toPandas()
    cols = ["unique_id", "ds", "y", "store_id", "state_id", "dept_id", "cat_id"]
    df = weekly[cols].merge(exog, on=["unique_id", "ds"]).sort_values(["unique_id", "ds"])
    df["ds"] = pd.to_datetime(df["ds"])
    return df.reset_index(drop=True)


def split(df: pd.DataFrame):
    dates = sorted(df.ds.unique())
    start = pd.Timestamp(dates[-cfg["forecast"]["holdout_weeks"]])  # "today" = start of the holdout
    return df[df.ds < start], df[df.ds >= start], start


# COMMAND ----------

# MAGIC %md ## 2. train - tuned LightGBM (global model) -> Databricks MLflow -> Unity Catalog model registry

# COMMAND ----------

if TASK in ("train", "all"):
    import json

    mlflow.set_registry_uri("databricks-uc")
    df = load_frame()
    dev, hold, start = split(df)
    params_path = os.path.join(repo_root, cfg["tuning"]["params_file"])
    params = json.load(open(params_path))["params"] if os.path.exists(params_path) else None
    with mlflow.start_run(run_name="train_lightgbm_databricks"):
        model = build_model("LightGBM_tuned", cfg, params=params).fit(dev)
        future = hold.drop(columns=["y"])
        example = future.head(5)
        pred = model.predict(H, future)
        sig = mlflow.models.infer_signature(future, pred)  # Unity Catalog requires a signature
        mlflow.log_params(params or cfg["models"]["lgbm_params"])
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=ForecasterModel(model, {"model_name": "LightGBM_tuned"}),
            code_paths=[os.path.join(repo_root, "src", "forecasting")],
            signature=sig,
            input_example=example,
            registered_model_name=UC_MODEL,
        )
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(UC_MODEL, "champion", info.registered_model_version)
    print("registered", UC_MODEL, "version", info.registered_model_version, "@champion")

# COMMAND ----------

# MAGIC %md ## 3. forecast - load `@champion` from Unity Catalog, write forecasts to Delta (SeasonalNaive fallback)

# COMMAND ----------

if TASK in ("forecast", "all"):
    mlflow.set_registry_uri("databricks-uc")
    df = load_frame()
    dev, hold, start = split(df)
    future = hold.drop(columns=["y"])
    try:
        champion = mlflow.pyfunc.load_model(f"models:/{UC_MODEL}@champion")
        fc = champion.predict(future)
        fc = fc.rename(columns={c: "yhat" for c in fc.columns if c not in ("unique_id", "ds") and "-lo-" not in c and "-hi-" not in c})
        fc["model_used"] = "champion"
    except Exception as exc:  # fallback policy
        print("FALLBACK to SeasonalNaive:", exc)
        sn = build_model("SeasonalNaive", cfg).fit(dev)
        fc = sn.predict(H, future).rename(columns={"SeasonalNaive": "yhat"})[["unique_id", "ds", "yhat"]]
        fc["model_used"] = "SeasonalNaive_fallback"
    fc["origin"] = start
    spark.createDataFrame(fc[["unique_id", "ds", "yhat", "model_used", "origin"]]).write.format("delta").mode("append").saveAsTable(FORECAST_TABLE)
    display(spark.table(FORECAST_TABLE).orderBy("unique_id", "ds").limit(20))

# COMMAND ----------

# MAGIC %md ## 4. monitor - accuracy of the latest forecast vs actuals, written to a Delta monitoring table

# COMMAND ----------

if TASK in ("monitor", "all"):
    df = load_frame()
    fc = spark.table(FORECAST_TABLE).toPandas()
    fc["ds"] = pd.to_datetime(fc["ds"])
    latest = fc[fc.origin == fc.origin.max()]
    ev = latest.merge(df[["unique_id", "ds", "y"]], on=["unique_id", "ds"])
    m = all_metrics(ev["y"], ev["yhat"])
    limit = cfg["monitoring"]
    status = "fail" if (abs(m["Bias"]) > limit["bias_limit"] * 100) else "pass"
    row = pd.DataFrame([{"origin": latest.origin.max(), "WAPE": m["WAPE"], "Bias": m["Bias"], "MAE": m["MAE"], "status": status,
                         "checked_at": pd.Timestamp.now()}])
    spark.createDataFrame(row).write.format("delta").mode("append").saveAsTable(MONITOR_TABLE)
    display(spark.table(MONITOR_TABLE))
