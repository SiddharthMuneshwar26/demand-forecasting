"""Turn backtest forecasts into leaderboards, FVA, slice tables, bias tables and plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .backtest import model_columns  # noqa: E402
from .metrics import coverage, evaluate  # noqa: E402

METRIC_COLS = ["WAPE", "Bias", "MAE", "RMSE", "MAPE", "sMAPE"]
BASELINE = "SeasonalNaive"


def add_attributes(df: pd.DataFrame) -> pd.DataFrame:
    """Derive store / state / dept / category from unique_id (e.g. CA_1__FOODS_3)."""
    df = df.copy()
    parts = df["unique_id"].str.split("__", expand=True)
    df["store_id"], df["dept_id"] = parts[0], parts[1]
    df["state_id"] = df["store_id"].str[:2]
    df["cat_id"] = df["dept_id"].str.rsplit("_", n=1).str[0]
    return df


def leaderboard(bt: pd.DataFrame, models: list[str] | None = None, level: int = 80) -> pd.DataFrame:
    """Metrics per window, averaged over windows; plus interval coverage and FVA vs SeasonalNaive."""
    models = models or model_columns(bt)
    per_window = evaluate(bt, models, by=["window"])
    lb = per_window.groupby("model")[METRIC_COLS].mean()
    lb["MAPE_excluded"] = per_window.groupby("model")["MAPE_excluded"].sum()
    lb["WAPE_std_windows"] = per_window.groupby("model")["WAPE"].std()
    cov = {}
    for m in models:
        lo, hi = f"{m}-lo-{level}", f"{m}-hi-{level}"
        if lo in bt.columns:
            sub = bt[["y", lo, hi]].dropna()
            cov[m] = coverage(sub["y"], sub[lo], sub[hi])
    lb[f"Coverage{level}"] = pd.Series(cov)
    if BASELINE in lb.index:
        base = lb.loc[BASELINE, "WAPE"]
        lb["FVA_pp"] = base - lb["WAPE"]
        lb["FVA_rel_%"] = (base - lb["WAPE"]) / base * 100
    return lb.sort_values("WAPE").reset_index()


def slices(bt: pd.DataFrame, models: list[str]) -> dict[str, pd.DataFrame]:
    """Pooled metrics by state (region), department (product), window (time period) and horizon step."""
    d = add_attributes(bt)
    out = {}
    for key in ["state_id", "dept_id", "store_id", "window", "h_step"]:
        e = evaluate(d, models, by=[key])
        out[key] = e.pivot_table(index=key, columns="model", values=["WAPE", "Bias"]).round(2)
    return out


def flatten(p: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    p.columns = [f"{a} {b}" for a, b in p.columns]
    return p.reset_index()


def fmt_md(df: pd.DataFrame, floatfmt: str = ".2f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt)


# ------------------------------------------------------------------------------------------- plots
def plot_actual_vs_forecast(history: pd.DataFrame, bt: pd.DataFrame, series: list[str], model: str, path: str | Path,
                            level: int = 80, interval_model: str | None = None) -> None:
    """History (last 2 years) + backtest forecasts of `model` and SeasonalNaive with an 80% band."""
    interval_model = interval_model or model
    fig, axes = plt.subplots(len(series), 1, figsize=(11, 2.8 * len(series)), sharex=True)
    start = bt["ds"].min() - pd.Timedelta(weeks=60)
    for ax, uid in zip(np.atleast_1d(axes), series, strict=False):
        h = history[(history.unique_id == uid) & (history.ds >= start)]
        b = bt[bt.unique_id == uid].sort_values("ds")
        ax.plot(h.ds, h.y, color="#333", lw=1.2, label="actual")
        lo, hi = f"{interval_model}-lo-{level}", f"{interval_model}-hi-{level}"
        if lo in b.columns:
            ax.fill_between(b.ds, b[lo], b[hi], color="#4C72B0", alpha=0.2, label=f"{interval_model} {level}% interval")
        ax.plot(b.ds, b[model], color="#4C72B0", lw=1.6, label=model)
        ax.plot(b.ds, b[BASELINE], color="#DD8452", lw=1.0, ls="--", label=BASELINE)
        for c in sorted(b.cutoff.unique()):
            ax.axvline(c, color="#bbb", lw=0.6, ls=":")
        ax.set_title(uid, fontsize=10, loc="left")
        ax.set_ylabel("units / week")
    np.atleast_1d(axes)[0].legend(loc="upper left", fontsize=8, ncol=4)
    fig.suptitle("Rolling-origin backtest: actual vs forecast (dotted lines = forecast origins)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_wape_by(bt: pd.DataFrame, models: list[str], by: str, path: str | Path, title: str, kind: str = "line") -> None:
    d = add_attributes(bt)
    e = evaluate(d, models, by=[by]).pivot(index=by, columns="model", values="WAPE")[models]
    fig, ax = plt.subplots(figsize=(9, 4))
    e.plot(ax=ax, kind=kind, **({"marker": "o"} if kind == "line" else {}))
    ax.set_ylabel("WAPE %")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_residuals(bt: pd.DataFrame, models: list[str], path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    for m in models:
        pe = (bt[m] - bt["y"]) / bt["y"].where(bt["y"] != 0) * 100
        ax.hist(pe.dropna().clip(-60, 60), bins=60, alpha=0.5, label=f"{m} (median {pe.median():+.1f}%)")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("percentage error (forecast - actual) / actual, clipped to +-60%")
    ax.set_title("Residual distribution over all backtest windows")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_backtest_reports(bt: pd.DataFrame, history: pd.DataFrame, cfg: dict[str, Any], champion: str,
                           ablation_models: list[str]) -> dict[str, Any]:
    """Write every backtest artefact under reports/; return key tables for logging."""
    rep, fig = Path(cfg["paths"]["reports"]), Path(cfg["paths"]["figures"])
    level = cfg["forecast"]["level"][0]
    all_models = model_columns(bt)
    main_models = [m for m in all_models if m not in ablation_models]

    lb = leaderboard(bt, main_models, level)
    lb.to_csv(rep / "leaderboard.csv", index=False)
    tw = cfg["backtest"]["tuning_windows"]
    lb_honest = leaderboard(bt[bt.window > tw], main_models, level)
    lb_honest.to_csv(rep / "leaderboard_untuned_windows.csv", index=False)

    abl_models = [m for m in all_models if m.startswith("LightGBM_tuned")]
    abl = leaderboard(bt, abl_models + [BASELINE], level)[["model", "WAPE", "Bias", "MAE", "RMSE"]]
    abl.to_csv(rep / "ablation.csv", index=False)

    pw = evaluate(bt, all_models, by=["window"]).pivot(index="window", columns="model", values="WAPE")
    pw.round(3).reset_index().to_csv(rep / "wape_by_window_all_models.csv", index=False)

    sl = slices(bt, [champion, BASELINE])
    for k, v in sl.items():
        flatten(v).to_csv(rep / f"slice_{k}.csv", index=False)

    # plots
    d = add_attributes(history)
    totals = d.groupby("unique_id")["y"].sum()
    reps = [totals.idxmax(), "TX_2__HOUSEHOLD_1", "WI_3__HOBBIES_1", "CA_2__FOODS_1"]
    reps = [r for r in reps if r in totals.index][:4]
    interval_model = champion if f"{champion}-lo-{level}" in bt.columns else "LightGBM_tuned"
    plot_actual_vs_forecast(history, bt, reps, champion, fig / "actual_vs_forecast.png", level, interval_model)
    top = [m for m in lb["model"].head(4) if m != BASELINE] + [BASELINE]
    plot_wape_by(bt, top, "h_step", fig / "wape_by_horizon.png", "WAPE by forecast horizon (weeks ahead)")
    plot_wape_by(bt, [champion, BASELINE], "dept_id", fig / "wape_by_dept.png", "WAPE by department", kind="bar")
    plot_wape_by(bt, [champion, BASELINE], "window", fig / "wape_by_window.png", "WAPE by backtest window")
    plot_residuals(bt, [champion, BASELINE], fig / "residuals.png")
    return {"leaderboard": lb, "leaderboard_untuned": lb_honest, "ablation": abl, "slices": sl}
