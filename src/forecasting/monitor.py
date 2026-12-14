"""Production monitoring: forecast accuracy, data quality and data drift (PSI + KS)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .metrics import bias, wape
from .quality import CheckResult, QualityReport, run_checks


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index with quantile bins taken from the reference (training) distribution.

    Rule of thumb: < 0.1 stable, 0.1-0.2 moderate shift, > 0.2 significant shift.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (near-)constant feature: compare exact values instead
        return 0.0 if np.allclose(np.unique(cur), np.unique(ref)) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def accuracy_checks(fc: pd.DataFrame, model_col: str, backtest_wape: float, cfg: dict[str, Any]) -> tuple[list[CheckResult], pd.DataFrame]:
    """Live WAPE and bias of the served forecast vs thresholds; also the weekly (cumulative) WAPE trail."""
    mcfg = cfg["monitoring"]
    live_wape = wape(fc["y"], fc[model_col])
    live_bias = bias(fc["y"], fc[model_col])
    limit = backtest_wape * (1 + mcfg["wape_degradation_rel"])
    checks = [
        CheckResult(
            "accuracy_wape",
            "fail" if live_wape > limit else ("warn" if live_wape > backtest_wape else "pass"),
            f"live WAPE {live_wape:.2f}% vs backtest {backtest_wape:.2f}% (fail above {limit:.2f}%)",
            live_wape,
        ),
        CheckResult(
            "accuracy_bias",
            "fail" if abs(live_bias) > mcfg["bias_limit"] * 100 else ("warn" if abs(live_bias) > mcfg["bias_limit"] * 50 else "pass"),
            f"live bias {live_bias:+.2f}% (limit +-{mcfg['bias_limit'] * 100:.0f}%)",
            live_bias,
        ),
    ]
    weekly = []
    for ds, g in fc.sort_values("ds").groupby("ds"):
        weekly.append({"ds": ds, "WAPE": wape(g["y"], g[model_col]), "Bias": bias(g["y"], g[model_col])})
    trail = pd.DataFrame(weekly)
    cum = fc.sort_values("ds")
    trail["cumulative_WAPE"] = [wape(cum[cum.ds <= d]["y"], cum[cum.ds <= d][model_col]) for d in trail["ds"]]
    return checks, trail


def drift_checks(reference: pd.DataFrame, current: pd.DataFrame, features: list[str], cfg: dict[str, Any]) -> tuple[list[CheckResult], pd.DataFrame]:
    """PSI and KS per feature between the reference window and the new data."""
    mcfg = cfg["monitoring"]
    rows, checks = [], []
    for f in features:
        if f not in reference.columns or f not in current.columns:
            continue
        r, c = reference[f].dropna().to_numpy(), current[f].dropna().to_numpy()
        p = psi(r, c)
        ks = ks_2samp(r, c)
        status = "fail" if p > mcfg["psi_fail"] else ("warn" if p > mcfg["psi_warn"] or ks.pvalue < mcfg["ks_alpha"] else "pass")
        rows.append({"feature": f, "PSI": p, "KS_stat": ks.statistic, "KS_pvalue": ks.pvalue, "status": status})
        checks.append(CheckResult(f"drift_{f}", status, f"PSI {p:.3f}, KS stat {ks.statistic:.3f} (p={ks.pvalue:.3g})", p))
    return checks, pd.DataFrame(rows)


def add_relative_level(df: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """y_rel = y / series mean over the reference window (removes the mix effect between big and small series)."""
    means = reference.groupby("unique_id")["y"].mean().rename("ref_mean")
    out = df.merge(means, on="unique_id", how="left")
    out["y_rel"] = out["y"] / out["ref_mean"]
    return out.drop(columns="ref_mean")


def run_monitoring(
    served: pd.DataFrame,
    model_col: str,
    actuals: pd.DataFrame,
    train: pd.DataFrame,
    backtest_wape: float,
    cfg: dict[str, Any],
    n_series: int,
) -> tuple[QualityReport, dict[str, pd.DataFrame]]:
    """Full monitoring pass.

    served   : forecast that was served [unique_id, ds, model_col]
    actuals  : newly arrived data with exog [unique_id, ds, y, price, ...]
    train    : the data the model was trained on (reference distribution = its last 52 weeks)
    """
    rep = QualityReport()
    dq = run_checks(actuals[["unique_id", "ds", "y"]], expected_series=n_series, reference=train)
    for c in dq.checks:
        c.name = f"dq_{c.name}"
    rep.checks += dq.checks

    fc = served.merge(actuals[["unique_id", "ds", "y"]], on=["unique_id", "ds"], how="inner")
    acc, trail = accuracy_checks(fc, model_col, backtest_wape, cfg)
    rep.checks += acc

    ref = train[train["ds"] > train["ds"].max() - pd.Timedelta(weeks=52)]
    ref = add_relative_level(ref, ref)
    cur = add_relative_level(actuals, train[train["ds"] > train["ds"].max() - pd.Timedelta(weeks=52)])
    dr, drift_tbl = drift_checks(ref, cur, cfg["monitoring"]["drift_features"], cfg)
    rep.checks += dr
    return rep, {"weekly_accuracy": trail, "drift": drift_tbl}
