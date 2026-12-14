"""Builds notebooks/01_eda.ipynb (code + takeaways). Execute with:
    jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
"""

import json
import sys
from pathlib import Path

import nbformat as nbf

TAKEAWAYS = json.loads(Path("scripts/eda_takeaways.json").read_text(encoding="utf-8")) if Path("scripts/eda_takeaways.json").exists() else {}


def md(key: str, default: str = "_Takeaways are written after running the notebook._") -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(TAKEAWAYS.get(key, default))


cells = [
    nbf.v4.new_markdown_cell(
        "# 01 - Exploratory data analysis\n\nWeekly unit sales per **store x department** (70 series) from the M5 "
        "Walmart dataset, Jan 2011 - May 2016. Reads `data/processed/*.parquet` produced by `demand-forecast prepare`. "
        "Figures are also saved to `reports/figures/`."
    ),
    nbf.v4.new_code_cell(
        """import warnings; warnings.filterwarnings("ignore")
import os; os.chdir("..") if os.path.basename(os.getcwd()) == "notebooks" else None
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
pd.set_option("display.width", 160); sns.set_theme(style="whitegrid")
FIG = "reports/figures"
w = pd.read_parquet("data/processed/weekly.parquet"); ex = pd.read_parquet("data/processed/exog.parquet")
df = w.merge(ex, on=["unique_id", "ds"])
print(df.shape, df.unique_id.nunique(), "series", df.ds.min().date(), "->", df.ds.max().date())"""
    ),
    nbf.v4.new_markdown_cell("## 1. Trend: total, by state, by category"),
    nbf.v4.new_code_cell(
        """fig, ax = plt.subplots(3, 1, figsize=(12, 10))
tot = df.groupby("ds").y.sum(); ax[0].plot(tot.index, tot.values / 1e3); ax[0].set_title("Total weekly units (thousands)")
df.groupby(["ds", "state_id"]).y.sum().unstack().div(1e3).plot(ax=ax[1], title="By state (thousands)")
df.groupby(["ds", "cat_id"]).y.sum().unstack().div(1e3).plot(ax=ax[2], title="By category (thousands)")
plt.tight_layout(); plt.savefig(f"{FIG}/eda_trend.png", dpi=110); plt.show()
yearly = df[df.ds.dt.year.between(2012, 2015)].groupby(df.ds.dt.year).y.sum()
print("Full-year totals (units):"); print(yearly.to_string()); print("CAGR 2012->2015: %.1f%%" % ((yearly.iloc[-1] / yearly.iloc[0]) ** (1/3) * 100 - 100))
share = df.groupby("dept_id").y.sum().sort_values(ascending=False) / df.y.sum() * 100
print("\\nVolume share by department (%):"); print(share.round(1).to_string())"""
    ),
    md("trend"),
    nbf.v4.new_markdown_cell("## 2. Seasonality: week-of-year profile and STL decomposition"),
    nbf.v4.new_code_cell(
        """d = df.copy(); d["woy"] = d.ds.dt.isocalendar().week.astype(int); d["year"] = d.ds.dt.year
cat_y = d.groupby(["cat_id", "year", "woy"]).y.sum().reset_index()
cat_y["idx"] = cat_y.y / cat_y.groupby(["cat_id", "year"]).y.transform("mean")
prof = cat_y[cat_y.year.between(2012, 2015)].groupby(["cat_id", "woy"]).idx.mean().unstack(0)
ax = prof.plot(figsize=(12, 4), title="Seasonal index by week of year (1 = average week), 2012-2015")
plt.savefig(f"{FIG}/eda_week_of_year.png", dpi=110); plt.show()
print(prof.agg(["min", "idxmin", "max", "idxmax"]).round(2))"""
    ),
    nbf.v4.new_code_cell(
        """reps = ["CA_3__FOODS_3", "TX_2__HOUSEHOLD_1", "WI_3__HOBBIES_1"]
fig, axes = plt.subplots(4, 3, figsize=(15, 9), sharex=True)
strength = {}
for j, uid in enumerate(reps):
    s = df[df.unique_id == uid].set_index("ds").y
    r = STL(s, period=52, robust=True).fit()
    for i, (name, comp) in enumerate([("observed", s), ("trend", r.trend), ("seasonal", r.seasonal), ("resid", r.resid)]):
        axes[i, j].plot(comp); axes[i, j].set_title(f"{uid} - {name}" if i == 0 else name, fontsize=9)
    strength[uid] = {"trend_strength": max(0, 1 - r.resid.var() / (r.trend + r.resid).var()),
                     "seasonal_strength": max(0, 1 - r.resid.var() / (r.seasonal + r.resid).var())}
plt.tight_layout(); plt.savefig(f"{FIG}/eda_stl.png", dpi=110); plt.show()
print(pd.DataFrame(strength).T.round(2))"""
    ),
    md("seasonality"),
    nbf.v4.new_markdown_cell("## 3. Autocorrelation and stationarity (ADF + KPSS)\n\n"
                             "- **ADF** null hypothesis: the series has a unit root (non-stationary). Small p -> reject -> stationary.\n"
                             "- **KPSS** null hypothesis: the series is (level-)stationary. Small p -> reject -> non-stationary.\n"
                             "Using both avoids trusting one low-power test."),
    nbf.v4.new_code_cell(
        """uid = "CA_1__FOODS_3"; s = df[df.unique_id == uid].set_index("ds").y
fig, ax = plt.subplots(2, 2, figsize=(13, 6))
plot_acf(s, lags=60, ax=ax[0, 0], title=f"ACF {uid}"); plot_pacf(s, lags=60, ax=ax[0, 1], title=f"PACF {uid}", method="ywm")
plot_acf(s.diff().dropna(), lags=60, ax=ax[1, 0], title="ACF first difference"); plot_pacf(s.diff().dropna(), lags=60, ax=ax[1, 1], title="PACF first difference", method="ywm")
plt.tight_layout(); plt.savefig(f"{FIG}/eda_acf_pacf.png", dpi=110); plt.show()"""
    ),
    nbf.v4.new_code_cell(
        """from statsmodels.tools.sm_exceptions import InterpolationWarning
warnings.simplefilter("ignore", InterpolationWarning)
rows = []
for uid in ["CA_1__FOODS_3", "CA_3__FOODS_3", "TX_2__HOUSEHOLD_1", "WI_3__HOBBIES_1"]:
    s = df[df.unique_id == uid].set_index("ds").y
    for name, x in [("raw", s), ("first diff", s.diff()), ("seasonal diff (52)", s.diff(52))]:
        x = x.dropna()
        adf_p = adfuller(x, autolag="AIC")[1]
        kpss_p = kpss(x, regression="c", nlags="auto")[1]
        verdict = ("stationary" if adf_p < 0.05 and kpss_p > 0.05 else
                   "non-stationary" if adf_p >= 0.05 and kpss_p <= 0.05 else "mixed")
        rows.append({"series": uid, "transform": name, "ADF p": round(adf_p, 4), "KPSS p": round(kpss_p, 4), "verdict": verdict})
st = pd.DataFrame(rows); st.to_csv("reports/eda_stationarity.csv", index=False); st
# note: statsmodels caps KPSS p-values to [0.01, 0.10]"""
    ),
    md("stationarity"),
    nbf.v4.new_markdown_cell("## 4. Drivers: price, events, SNAP\n\nTo compare across series we use `y_rel` = units / centred "
                             "9-week rolling median of the same series (removes level, trend and most seasonality)."),
    nbf.v4.new_code_cell(
        """df = df.sort_values(["unique_id", "ds"])
df["y_rel"] = df.y / df.groupby("unique_id").y.transform(lambda s: s.rolling(9, center=True, min_periods=5).median())
corr = df.groupby("dept_id")[["y_rel", "price_index_item", "price_index"]].corr().xs("y_rel", level=1)[["price_index_item", "price_index"]]
print("Correlation of y_rel with price indices, by department:"); print(corr.round(3))
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
f3 = df[df.dept_id == "FOODS_3"]
ax[0].scatter(f3.price_index_item, f3.y_rel, s=4, alpha=0.4); ax[0].set_xlabel("price_index_item (<1 = discount)"); ax[0].set_ylabel("y_rel"); ax[0].set_title("FOODS_3: promo price vs relative sales")
df.groupby("ds").price.mean().plot(ax=ax[1], title="Average item price across all series")
plt.tight_layout(); plt.savefig(f"{FIG}/eda_price.png", dpi=110); plt.show()"""
    ),
    nbf.v4.new_code_cell(
        """flags = ["ev_sporting", "ev_cultural", "ev_national", "ev_religious", "superbowl_week", "thanksgiving_week", "xmas_week", "holiday_week"]
up = []
for f in flags:
    for cat, g in df.groupby("cat_id"):
        on, off = g.loc[g[f] == 1, "y_rel"].mean(), g.loc[g[f] == 0, "y_rel"].mean()
        up.append({"flag": f, "cat_id": cat, "uplift_%": (on / off - 1) * 100, "n_weeks_flagged": int((g[f] == 1).sum() / g.unique_id.nunique())})
up = pd.DataFrame(up).pivot(index="flag", columns="cat_id", values="uplift_%").round(1); up"""
    ),
    nbf.v4.new_code_cell(
        """snap = df.groupby(["cat_id", "snap_days"]).y_rel.mean().unstack(0)
ax = snap.plot(marker="o", figsize=(9, 4), title="Mean relative sales by number of SNAP days in the week")
ax.set_ylabel("mean y_rel"); plt.savefig(f"{FIG}/eda_snap.png", dpi=110); plt.show()
print(snap.round(3))
for cat, g in df.groupby("cat_id"):
    print(cat, "corr(y_rel, snap_days) = %.3f" % g[["y_rel", "snap_days"]].corr().iloc[0, 1])"""
    ),
    md("drivers"),
    nbf.v4.new_markdown_cell("## Summary\n" + TAKEAWAYS.get("summary", "_written after running_")),
]
nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(sys.argv[1] if len(sys.argv) > 1 else "notebooks/01_eda.ipynb")
nbf.write(nb, out)
print("wrote", out)
