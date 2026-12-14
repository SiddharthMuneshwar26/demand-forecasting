"""Data-quality checks.

Each check returns a :class:`CheckResult` with status ``pass`` / ``warn`` / ``fail``. The pipeline
uses :func:`run_checks` as a gate: any ``fail`` triggers the SeasonalNaive fallback in production.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLS = ["unique_id", "ds", "y"]


@dataclass
class CheckResult:
    """Outcome of one data-quality check."""

    name: str
    status: str  # pass | warn | fail
    detail: str
    value: Any = None


@dataclass
class QualityReport:
    """Collection of check results with an overall verdict."""

    checks: list[CheckResult] = field(default_factory=list)

    @property
    def status(self) -> str:
        statuses = {c.status for c in self.checks}
        if "fail" in statuses:
            return "fail"
        if "warn" in statuses:
            return "warn"
        return "pass"

    @property
    def passed(self) -> bool:
        return self.status != "fail"

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{"check": c.name, "status": c.status, "detail": c.detail} for c in self.checks])

    def to_markdown(self) -> str:
        lines = ["| check | status | detail |", "|---|---|---|"]
        lines += [f"| {c.name} | {c.status.upper()} | {c.detail} |" for c in self.checks]
        return "\n".join(lines)


def check_schema(df: pd.DataFrame) -> CheckResult:
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        return CheckResult("schema", "fail", f"missing columns: {missing}")
    return CheckResult("schema", "pass", "required columns present")


def check_duplicates(df: pd.DataFrame) -> CheckResult:
    n = int(df.duplicated(["unique_id", "ds"]).sum())
    return CheckResult("duplicates", "fail" if n else "pass", f"{n} duplicated (unique_id, ds) rows", n)


def check_nulls(df: pd.DataFrame) -> CheckResult:
    n = int(df["y"].isna().sum())
    return CheckResult("null_target", "fail" if n else "pass", f"{n} null target values", n)


def check_negative(df: pd.DataFrame) -> CheckResult:
    n = int((df["y"] < 0).sum())
    return CheckResult("negative_values", "fail" if n else "pass", f"{n} negative unit sales", n)


def check_missing_weeks(df: pd.DataFrame, freq: str = "W-SAT") -> CheckResult:
    """Reindex every series to a complete weekly calendar and count the gaps."""
    full = pd.date_range(df["ds"].min(), df["ds"].max(), freq=freq)
    counts = df.groupby("unique_id")["ds"].nunique()
    gaps = int((len(full) - counts).clip(lower=0).sum())
    misaligned = int((~df["ds"].isin(full)).sum())
    status = "fail" if (gaps or misaligned) else "pass"
    return CheckResult(
        "missing_weeks", status, f"{gaps} missing series-weeks vs a full {freq} calendar; {misaligned} off-calendar dates", gaps
    )


def check_zero_share(df: pd.DataFrame, warn_share: float = 0.05) -> CheckResult:
    share = float((df["y"] == 0).mean())
    status = "warn" if share > warn_share else "pass"
    return CheckResult("zero_share", status, f"{share:.2%} of series-weeks have zero sales", share)


def check_series_count(df: pd.DataFrame, expected: int | None) -> CheckResult:
    n = int(df["unique_id"].nunique())
    if expected is None:
        return CheckResult("series_count", "pass", f"{n} series")
    status = "pass" if n == expected else "fail"
    return CheckResult("series_count", status, f"{n} series (expected {expected})", n)


def check_volume_shift(df: pd.DataFrame, reference: pd.DataFrame | None, tol: float = 0.5) -> CheckResult:
    """Sanity check on new data: total weekly volume must be within +-tol of the reference mean."""
    if reference is None or reference.empty:
        return CheckResult("volume_sanity", "pass", "no reference supplied")
    ref = reference.groupby("ds")["y"].sum().tail(52).mean()
    new = df.groupby("ds")["y"].sum().mean()
    rel = float(new / ref - 1) if ref else float("nan")
    status = "fail" if abs(rel) > tol else ("warn" if abs(rel) > tol / 2 else "pass")
    return CheckResult("volume_sanity", status, f"mean weekly volume {rel:+.1%} vs last 52 reference weeks", rel)


def check_exog_complete(exog: pd.DataFrame | None, cols: list[str] | None = None) -> CheckResult:
    if exog is None:
        return CheckResult("exog_complete", "pass", "no exogenous table supplied")
    cols = cols or [c for c in exog.columns if c not in ("unique_id", "ds")]
    n = int(exog[cols].isna().sum().sum())
    return CheckResult("exog_complete", "fail" if n else "pass", f"{n} missing exogenous values", n)


def run_checks(
    df: pd.DataFrame,
    exog: pd.DataFrame | None = None,
    expected_series: int | None = None,
    reference: pd.DataFrame | None = None,
    freq: str = "W-SAT",
) -> QualityReport:
    """Run the full battery. Stops after the schema check if required columns are missing."""
    rep = QualityReport()
    rep.checks.append(check_schema(df))
    if rep.status == "fail":
        return rep
    rep.checks += [
        check_duplicates(df),
        check_nulls(df),
        check_negative(df),
        check_missing_weeks(df, freq),
        check_zero_share(df),
        check_series_count(df, expected_series),
        check_volume_shift(df, reference),
        check_exog_complete(exog),
    ]
    return rep


def stl_outliers(df: pd.DataFrame, period: int = 52, k: float = 3.0) -> pd.DataFrame:
    """Flag (not delete) outliers: IQR rule (k * IQR) on robust STL residuals, per series."""
    from statsmodels.tsa.seasonal import STL

    out = []
    for uid, g in df.sort_values("ds").groupby("unique_id"):
        res = STL(g["y"].to_numpy(), period=period, robust=True).fit().resid
        q1, q3 = np.percentile(res, [25, 75])
        iqr = q3 - q1
        flag = (res < q1 - k * iqr) | (res > q3 + k * iqr)
        out.append(pd.DataFrame({"unique_id": uid, "ds": g["ds"].to_numpy(), "y": g["y"].to_numpy(), "resid": res, "outlier": flag}))
    return pd.concat(out, ignore_index=True)
