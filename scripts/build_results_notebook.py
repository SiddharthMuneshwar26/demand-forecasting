"""Builds notebooks/02_model_results.ipynb - reads reports/ only (no training, no hidden state)."""

from pathlib import Path

import nbformat as nbf

c = [
    nbf.v4.new_markdown_cell("# 02 - Model results\n\nThis notebook only **reads** artefacts written by the pipeline "
                             "(`reports/*.csv`, `reports/backtest_forecasts.parquet`) and plots them. Re-run the pipeline "
                             "(`bash scripts/run_all.sh`) to refresh."),
    nbf.v4.new_code_cell("""import os, json; os.chdir("..") if os.path.basename(os.getcwd()) == "notebooks" else None
import pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display
pd.set_option("display.width", 200); pd.set_option("display.precision", 2)
champ = json.load(open("reports/champion.json")); champ"""),
    nbf.v4.new_markdown_cell("## Leaderboard (6 rolling-origin windows) and Forecast Value Added"),
    nbf.v4.new_code_cell("""lb = pd.read_csv("reports/leaderboard.csv"); lb"""),
    nbf.v4.new_code_cell("""ax = lb.set_index("model")["WAPE"].sort_values().plot.barh(figsize=(8, 5), color="#4C72B0")
ax.invert_yaxis(); ax.set_xlabel("WAPE % (mean over 6 windows)"); ax.set_title("Backtest leaderboard"); plt.tight_layout(); plt.show()"""),
    nbf.v4.new_markdown_cell("## Honest check: windows 5-6 only (not used by the tuner)"),
    nbf.v4.new_code_cell("""pd.read_csv("reports/leaderboard_untuned_windows.csv")[["model", "WAPE", "Bias"]]"""),
    nbf.v4.new_markdown_cell("## Per-window WAPE and ablation"),
    nbf.v4.new_code_cell("""pw = pd.read_csv("reports/wape_by_window_all_models.csv").set_index("window")
pw[["Ensemble", "LightGBM_tuned", "MSTL_ETS", "LightGBM", "SARIMAX_Fourier_Exog", "Prophet", "SeasonalNaive"]].plot(marker="o", figsize=(10, 4), title="WAPE by backtest window"); plt.ylabel("WAPE %"); plt.show()
pd.read_csv("reports/ablation.csv")"""),
    nbf.v4.new_markdown_cell("## Slices: region, product, horizon"),
    nbf.v4.new_code_cell("""for s in ["state_id", "dept_id", "h_step", "store_id"]:
    display(pd.read_csv(f"reports/slice_{s}.csv"))"""),
    nbf.v4.new_code_cell("""for f in ["actual_vs_forecast", "wape_by_horizon", "wape_by_dept", "residuals", "feature_importance"]:
    display(Image(f"reports/figures/{f}.png"))"""),
    nbf.v4.new_markdown_cell("## Tuning trace"),
    nbf.v4.new_code_cell("""t = pd.read_csv("reports/optuna_trials.csv")
ax = t.plot(x="number", y="value", marker="o", figsize=(9, 3.5), legend=False, title="Optuna trials: mean WAPE on windows 1-4")
ax.plot(t.number, t.value.cummin(), color="red", label="best so far"); ax.legend(); plt.ylabel("WAPE %"); plt.show()"""),
    nbf.v4.new_markdown_cell("## Holdout (evaluated once) and production simulation"),
    nbf.v4.new_code_cell("""display(pd.read_csv("reports/holdout_results.csv"))
fc = pd.read_csv("reports/forecasts/forecast_2016-03-26.csv", parse_dates=["ds"])
w = pd.read_parquet("data/processed/weekly.parquet")
tot = w.groupby("ds").y.sum(); f = fc.groupby("ds")[["yhat", "SeasonalNaive"]].sum()
ax = tot[tot.index >= "2015-06-01"].plot(figsize=(10, 4), color="k", label="actual (all 70 series)")
f.yhat.plot(ax=ax, label="champion forecast"); f.SeasonalNaive.plot(ax=ax, ls="--", label="SeasonalNaive")
ax.axvline(pd.Timestamp("2016-03-26"), color="grey", ls=":"); ax.legend(); ax.set_title("Holdout: total units, forecast from 2016-03-26"); plt.show()"""),
    nbf.v4.new_code_cell("""print(open("reports/monitoring_report.md").read()[:2500])
print(open("reports/retrain_report.md").read())"""),
]
nb = nbf.v4.new_notebook(); nb["cells"] = c
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, Path("notebooks/02_model_results.ipynb")); print("ok")
