"""Download M5, aggregate it memory-safely to store x department x week, build exogenous features.

Memory strategy: the wide daily sales file (30,490 items x 1,941 days) is read with int16 day
columns and categorical ids, then aggregated to store x dept (70 rows) BEFORE melting to long
format. The long table is therefore only 70 x 1,941 rows instead of ~59 million.
"""

from __future__ import annotations

import logging
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

ID_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
EVENT_TYPES = ["Sporting", "Cultural", "National", "Religious"]
SEP = "__"


def download_m5(raw_dir: str | Path, url: str) -> Path:
    """Download the M5 zip (the same file Nixtla's `datasetsforecast` uses) if not present."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / "m5.zip"
    if target.exists() and target.stat().st_size > 1_000_000:
        log.info("M5 zip already present at %s", target)
        return target
    log.info("Downloading M5 from %s", url)
    urllib.request.urlretrieve(url, target)  # noqa: S310 - fixed public URL from config
    return target


def _read_csv(zf: zipfile.ZipFile, name: str, **kw: Any) -> pd.DataFrame:
    with zf.open(name) as fh:
        return pd.read_csv(fh, **kw)


def read_sales_store_dept(zf: zipfile.ZipFile) -> pd.DataFrame:
    """Read the wide daily sales with downcast dtypes and aggregate to store x dept (wide)."""
    with zf.open("sales_train_evaluation.csv") as fh:
        header = pd.read_csv(fh, nrows=0).columns
    day_cols = [c for c in header if c.startswith("d_")]
    dtypes: dict[str, Any] = {c: "int16" for c in day_cols}
    dtypes.update({c: "category" for c in ID_COLS})
    sales = _read_csv(zf, "sales_train_evaluation.csv", dtype=dtypes, usecols=[*ID_COLS, *day_cols])
    keys = ["store_id", "state_id", "dept_id", "cat_id"]
    # int32 before summing so store-level totals can never overflow int16
    agg = sales[keys + day_cols].astype({c: "int32" for c in day_cols}).groupby(keys, observed=True)[day_cols].sum()
    del sales
    return agg.reset_index()


def weekly_from_daily(wide: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Melt store x dept wide daily sales to long, join the calendar, aggregate to Walmart weeks.

    The final partial week (fewer than 7 days) is dropped.
    """
    keys = ["store_id", "state_id", "dept_id", "cat_id"]
    long = wide.melt(id_vars=keys, var_name="d", value_name="y")
    long = long.merge(calendar[["d", "date", "wm_yr_wk"]], on="d", how="left")
    weekly = (
        long.groupby(keys + ["wm_yr_wk"], observed=True)
        .agg(y=("y", "sum"), ds=("date", "min"), n_days=("date", "nunique"))
        .reset_index()
    )
    full = weekly["n_days"] == 7
    n_partial = int((~full).sum())
    if n_partial:
        log.info("Dropping %d partial-week rows (last incomplete week)", n_partial)
    weekly = weekly[full].drop(columns="n_days")
    for k in keys:
        weekly[k] = weekly[k].astype(str)
    weekly["unique_id"] = weekly["store_id"] + SEP + weekly["dept_id"]
    weekly["ds"] = pd.to_datetime(weekly["ds"])
    weekly["y"] = weekly["y"].astype(float)
    cols = ["unique_id", "ds", "y", "store_id", "state_id", "dept_id", "cat_id", "wm_yr_wk"]
    return weekly[cols].sort_values(["unique_id", "ds"]).reset_index(drop=True)


def store_zero_days(wide: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Store-days with zero total sales (e.g. Christmas closures) - real zeros, documented not removed."""
    day_cols = [c for c in wide.columns if c.startswith("d_")]
    per_store = wide.groupby("store_id", observed=True)[day_cols].sum()
    z = per_store.stack()
    z = z[z == 0].reset_index()
    z.columns = ["store_id", "d", "units"]
    return z.merge(calendar[["d", "date", "event_name_1"]], on="d", how="left")


def price_features(prices: pd.DataFrame, window: int = 13) -> pd.DataFrame:
    """Weekly price features per store x dept.

    - price: mean sell_price of the department's items in that store-week.
    - price_index_item: mean over items of (item price / item's own trailing `window`-week mean price,
      shifted by one week). This is mix-robust: values < 1 indicate discounts/promotions.
    """
    p = prices.copy()
    p["dept_id"] = p["item_id"].str.rsplit("_", n=1).str[0]
    p = p.sort_values(["store_id", "item_id", "wm_yr_wk"])
    grp_keys = [p["store_id"], p["item_id"]]
    prev = p.groupby(grp_keys, sort=False)["sell_price"].shift(1)
    trailing = prev.groupby(grp_keys, sort=False).transform(lambda s: s.rolling(window, min_periods=1).mean())
    p["item_ratio"] = (p["sell_price"] / trailing).fillna(1.0)
    out = (
        p.groupby(["store_id", "dept_id", "wm_yr_wk"])
        .agg(price=("sell_price", "mean"), price_index_item=("item_ratio", "mean"))
        .reset_index()
    )
    return out


def calendar_features(calendar: pd.DataFrame, holiday_events: list[str]) -> pd.DataFrame:
    """Weekly event / SNAP / holiday features from the daily calendar (one row per wm_yr_wk x state)."""
    c = calendar.copy()
    names = c[["event_name_1", "event_name_2"]]
    types = c[["event_type_1", "event_type_2"]]
    c["has_event"] = names.notna().any(axis=1).astype(int)
    for t in EVENT_TYPES:
        c[f"ev_{t.lower()}"] = types.eq(t).any(axis=1).astype(int)
    c["holiday_week"] = names.isin(holiday_events).any(axis=1).astype(int)
    c["xmas_week"] = names.eq("Christmas").any(axis=1).astype(int)
    c["thanksgiving_week"] = names.eq("Thanksgiving").any(axis=1).astype(int)
    c["superbowl_week"] = names.eq("SuperBowl").any(axis=1).astype(int)
    flag_cols = [f"ev_{t.lower()}" for t in EVENT_TYPES] + ["holiday_week", "xmas_week", "thanksgiving_week", "superbowl_week"]
    agg = {"n_event_days": ("has_event", "sum"), **{f: (f, "max") for f in flag_cols}}
    agg.update({f"snap_{s}": (f"snap_{s}", "sum") for s in ["CA", "TX", "WI"]})
    wk = c.groupby("wm_yr_wk").agg(**agg).reset_index()
    rows = []
    for s in ["CA", "TX", "WI"]:
        part = wk.drop(columns=[f"snap_{x}" for x in ["CA", "TX", "WI"]]).copy()
        part["state_id"] = s
        part["snap_days"] = wk[f"snap_{s}"].values
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def build_exog(weekly: pd.DataFrame, prices: pd.DataFrame, calendar: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Join price + calendar features onto the weekly grid. All features are 'known-future' regressors."""
    pf = price_features(prices, cfg["data"]["price_index_window"])
    cf = calendar_features(calendar, cfg["data"]["holiday_events"])
    ex = weekly[["unique_id", "ds", "store_id", "state_id", "dept_id", "wm_yr_wk"]].merge(
        pf, on=["store_id", "dept_id", "wm_yr_wk"], how="left"
    )
    ex = ex.merge(cf, on=["state_id", "wm_yr_wk"], how="left")
    ex = ex.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    # Series-level price index: price / trailing 13-week mean (shifted -> uses only past weeks)
    w = cfg["data"]["price_index_window"]
    trailing = ex.groupby("unique_id")["price"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
    ex["price_index"] = (ex["price"] / trailing).fillna(1.0)
    ex["price"] = ex.groupby("unique_id")["price"].transform(lambda s: s.ffill().bfill())
    cols = ["unique_id", "ds", *cfg["features"]["exog"]]
    out = ex[cols].copy()
    num = [c for c in cols if c not in ("unique_id", "ds")]
    out[num] = out[num].astype(float)
    return out


def prepare(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full preparation: download -> aggregate -> weekly table + exog; saves both parquet files."""
    zpath = download_m5(cfg["data"]["raw_dir"], cfg["data"]["m5_url"])
    with zipfile.ZipFile(zpath) as zf:
        calendar = _read_csv(zf, "calendar.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        if "d" not in calendar.columns:  # Nixtla's copy omits the day key; d_1 = first calendar date
            calendar["d"] = "d_" + (calendar.index + 1).astype(str)
        wide = read_sales_store_dept(zf)
        weekly = weekly_from_daily(wide, calendar)
        zero_days = store_zero_days(wide, calendar)
        prices = _read_csv(
            zf,
            "sell_prices.csv",
            dtype={"store_id": "category", "item_id": "category", "wm_yr_wk": "int32", "sell_price": "float32"},
        )
        prices["store_id"] = prices["store_id"].astype(str)
        prices["item_id"] = prices["item_id"].astype(str)
    exog = build_exog(weekly, prices, calendar, cfg)
    Path(cfg["data"]["processed_dir"]).mkdir(parents=True, exist_ok=True)
    weekly.to_parquet(cfg["data"]["weekly_file"], index=False)
    exog.to_parquet(cfg["data"]["exog_file"], index=False)
    zero_days.to_csv(Path(cfg["data"]["processed_dir"]) / "store_zero_days.csv", index=False)
    log.info("weekly: %s rows, %d series, %s -> %s", len(weekly), weekly.unique_id.nunique(), weekly.ds.min(), weekly.ds.max())
    return weekly, exog


def load_processed(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the processed weekly table and exogenous features."""
    weekly = pd.read_parquet(cfg["data"]["weekly_file"])
    exog = pd.read_parquet(cfg["data"]["exog_file"])
    return weekly, exog


def statics(weekly: pd.DataFrame) -> pd.DataFrame:
    """One row per series with its static attributes."""
    return weekly[["unique_id", "store_id", "state_id", "dept_id", "cat_id"]].drop_duplicates("unique_id").reset_index(drop=True)


def split_holdout(weekly: pd.DataFrame, holdout_weeks: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split off the final `holdout_weeks` weeks. Returns (dev, holdout, holdout_start)."""
    dates = np.sort(weekly["ds"].unique())
    start = pd.Timestamp(dates[-holdout_weeks])
    return weekly[weekly["ds"] < start].copy(), weekly[weekly["ds"] >= start].copy(), start


def model_frame(weekly: pd.DataFrame, exog: pd.DataFrame) -> pd.DataFrame:
    """Weekly target + statics + exogenous features in one frame (the input every model receives)."""
    cols = ["unique_id", "ds", "y", "store_id", "state_id", "dept_id", "cat_id"]
    return weekly[cols].merge(exog, on=["unique_id", "ds"], how="left").sort_values(["unique_id", "ds"]).reset_index(drop=True)
