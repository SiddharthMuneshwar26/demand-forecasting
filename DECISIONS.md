# Decisions log

Every non-obvious choice made while building this project, with the reason. Grouped by topic.

## Environment

| Decision | Why |
|---|---|
| **Python 3.12** venv, not 3.13 | The machine has only Python 3.12.10 installed (`py -0p` lists only 3.12), so the 3.13 install issues never came up. Every package installed on 3.12 first time, including Prophet. |
| Pinned `python-dateutil==2.9.0.post0` and `holidays==0.79` | Prophet pulled in `holidays 0.110`, which needs dateutil >= 4. MLflow's `graphene` needs dateutil < 3. Downgrading holidays to 0.79 (works with dateutil 2.x) resolves it, and `pip check` is clean. |
| Prophet **kept** (optional requirements file) | It installed and ran in under a minute, so it is in the comparison. It lives in `requirements-optional.txt` so CI does not need cmdstan. |
| statsforecast in-process (`n_jobs=1`) for simple models | On Windows each statsforecast call with `n_jobs>1` spawns worker processes (~3 s overhead). For Naive/ETS/MSTL that costs more than the fit itself: 20 s per model became 0.2-6.5 s. ARIMA and Prophet still run in parallel. |

## Data

| Decision | Why |
|---|---|
| Downloaded the M5 zip from Nixtla's public mirror (`github.com/Nixtla/m5-forecasts/.../m5.zip`) | This is the URL `datasetsforecast` uses internally. Downloading the zip directly avoids its `load()`, which builds a ~59M-row long frame. No Kaggle credentials were present, so the Kaggle CLI option was not used. |
| Derived the `d_*` key from calendar row order | Nixtla's copy of `calendar.csv` has no `d` column and the sales file has no `id` column. Row 1 of the calendar is 2011-01-29 = `d_1` (checked against the date columns). |
| Aggregate to store x dept **before** melting | 30,490 x 1,941 int16 values is ~118 MB wide, but ~59M rows long. Aggregating first gives a long table of only 70 x 1,941 rows. `prepare` runs in ~20 s. |
| Weekly on Walmart weeks (`wm_yr_wk`, Saturday start), `ds` = first day of the week, freq `W-SAT` | It matches how Walmart prices are set (sell_prices are weekly by `wm_yr_wk`), so prices align exactly with sales weeks. |
| Dropped the final 2-day partial week | A 2-day "week" would look like a 70% sales drop. 1,941 days = 277 full weeks + 2 days. |
| `price` = mean sell price of the department's items in that store-week | As specified. It is affected by assortment mix (new items enter), so I added a mix-robust promo signal too (next row). |
| Added `price_index_item` = mean over items of (item price / item's own trailing-13-week mean, shifted 1 week) | It measures discounts without being polluted by assortment changes. Values < 1 = items on promotion. |
| `price_index` = series price / its trailing-13-week mean **shifted by one week** | As specified. The shift means the reference window never includes the current week. |
| Event flags as max over days in the week; SNAP as count of SNAP days for the store's state; holiday flags for Christmas, Thanksgiving, Super Bowl + any major holiday | Weekly aggregation of daily calendar information. The specific flags were chosen because EDA showed Christmas/Thanksgiving weeks dip and Super Bowl weeks rise. |
| Outliers flagged (robust STL + 3 x IQR on residuals), **not removed** | They are real demand (holidays, level shifts). Removing them would make backtests optimistic. 8.5% of weeks were flagged, a high share, because robust STL pushes level shifts into the residuals. Documented in `reports/data_quality.md`. |
| Christmas zeros kept | 24 store-days with zero sales, all on 25 December, are store closures: real zeros. |

## Forecasting setup

| Decision | Why |
|---|---|
| Horizon 8 weeks, season 52 | As specified. 8 weeks is a typical replenishment / S&OP planning window. |
| 6 windows, step 8, expanding window, last window ending at the last pre-holdout week | As specified. Step = horizon gives non-overlapping test windows, so every week is tested exactly once. |
| Holdout = last 8 weeks (2016-03-26 -> 2016-05-14), scored once in `monitor` | The holdout doubles as the "production" period. `forecast` predicts it, `monitor` scores it. No model or threshold was changed after seeing it. |
| Metrics averaged over windows (per-window pooled WAPE, then mean) | Each window gets equal weight. Pooled-over-all-series WAPE inside a window is the business view (total volume error). |
| Model selection by mean backtest WAPE | WAPE is the headline business metric. Bias is reported next to it and constrained in the retrain policy. |

## Models

| Decision | Why |
|---|---|
| **AutoETS is non-seasonal** | statsforecast's ETS refuses seasonal periods > 24 (the same rule as R's `ets`). With m = 52 the seasonal ETS variants cannot be fitted, so `AutoETS` is honestly labelled non-seasonal. |
| Added **MSTL_ETS** (STL with period 52, then ETS on the seasonally adjusted series) | It is the practical seasonal exponential-smoothing model for weekly data. It became the best statistical model. |
| AutoARIMA with season 52 **not** used; used **AutoARIMA + 4 Fourier pairs** instead | Measured: season-52 AutoARIMA took 34 s for 8 series, which projects to ~35 min across all windows. Fourier terms (dynamic harmonic regression, the approach Hyndman recommends for long seasonal periods) fit 70 series in ~8 s per window. |
| "SARIMAX" = AutoARIMA errors + Fourier terms + exogenous regressors (`price_index_item`, `snap_days`, holiday/Christmas/Thanksgiving flags), on **all 70 series** | This is regression with ARIMA errors (ARIMAX). The Fourier terms play the role of the seasonal part. A statsmodels SARIMAX with a (P,D,Q)52 seasonal order would be far too slow. Named `SARIMAX_Fourier_Exog` in the code and described as ARIMAX/dynamic harmonic regression everywhere. |
| Fourier terms computed from the calendar date, not from position in the series | Training and future values are then consistent whatever the training start (unit-tested). |
| Prophet: yearly seasonality (10 Fourier terms), M5 event/holiday flags + SNAP + promo price as regressors | Holiday effects for weekly data are cleanest as 0/1 weekly regressors. Prophet's `holidays` frame is built for daily data. |
| Global LightGBM with `LocalStandardScaler` target transform | One model learns shared patterns across 70 series of very different sizes (2 to 30,443 units/week). Per-series scaling lets the trees share splits across sizes. |
| Lags 1, 2, 4, 8, 13, 26, 52; rolling mean/std 4, 13, 26 on lag 1 | As specified. Lag 1 captures level (PACF spike at lag 1), 4/8/13 monthly-quarterly memory, 52 the yearly season. Rolling stats on lag 1 never see the current week. |
| Static categoricals store/state/dept/category as pandas categoricals with fixed category lists | LightGBM / XGBoost native categorical handling. Fixed lists keep the codes stable between training and prediction. |
| Known-future regressors passed for the forecast horizon | Prices are planned, the event calendar and SNAP schedule are published in advance. Explained in README / INTERVIEW_NOTES. |
| XGBoost chosen as the second GBM (not CatBoost) | Already installed and supports pandas categoricals. Comparing two GBM libraries with identical features is the point. CatBoost adds nothing to that. |
| Recursive multi-step (mlforecast default) | As specified. One model per horizon (direct) would need 8 models. Trade-off discussed in INTERVIEW_NOTES. |
| Ensemble = equal-weight mean of best statistical model (chosen automatically = MSTL_ETS) and tuned LightGBM | As specified. In the backtest it was computed by averaging the two models' backtest columns, which is identical to refitting because both are deterministic. |
| Conformal intervals for ML (3 windows x 8 weeks), native intervals for stats models; no interval for the ensemble | mlforecast `PredictionIntervals`. Averaging interval bounds is not a valid interval, so the ensemble has none. Coverage is reported honestly (too narrow). |

## Tuning and ablation

| Decision | Why |
|---|---|
| Optuna TPE, 30 trials, seed 42, **windows 1-4 only**; first trial = the default params | Windows 5-6 stay unseen by the tuner, so their scores are honest. Enqueuing the defaults means tuning can only match or improve on them. 30 trials took ~95 s, so no reduction was needed. |
| Search space includes objective (`l2`, `l1`, `huber`) | Under a WAPE objective, the absolute-error loss (L1) is the natural match. The search chose L1. |
| Conformal intervals disabled during tuning | They do not affect point forecasts and would make tuning 4x slower. |
| Three ablations instead of the two asked for (no-exog, **no-price**, no-long-lags) | EDA showed price has ~zero correlation with relative sales. The extra no-price run separates the price effect from events/SNAP. |
| Reported "windows won" counts next to mean differences | The ablation differences are small (0.14-0.72 pp). Counting the windows where the difference holds shows which effects are consistent. |

## MLflow, monitoring, retraining

| Decision | Why |
|---|---|
| sqlite backend `mlflow.db` | Needed for the Model Registry. The file store has no registry. |
| Models logged as **pyfunc** wrapping the project's forecaster object | Every model type (stats, LightGBM, ensemble) has the same `predict(future_exog)` contract, so one registry entry type serves all. |
| Aliases `@champion` / `@challenger` (not deprecated stages) | Current MLflow practice. Unity Catalog uses the same alias concept. |
| Drift reference = last 52 training weeks; features y, y_rel, price, price_index, price_index_item; PSI with decile bins (warn 0.1, fail 0.2) + KS (alpha 0.01) | 52 weeks covers a full season. `y_rel` (units / series mean) removes the mix effect of big vs small series. |
| Drift checks are diagnostics only. The fallback is driven by data quality, accuracy and bias | Drift does not always mean the model is wrong. The run showed it: price PSI was "significant" while mean price was unchanged. |
| Thresholds **not** changed after the holdout | Changing them after seeing the result would be tuning the monitor on the test period. The over-sensitive PSI on near-constant ratio features is documented as a known issue with the fix I would make. |
| Retrain: candidates are re-trained on data **before** the latest 8 weeks and scored on them. Champion = the registered model's own forecast for those weeks. Promote if challenger WAPE < champion WAPE and |bias| <= 10% | This is an apples-to-apples comparison on unseen weeks. After the decision, the challenger is refitted on all data before registration. |
| Served model must beat SeasonalNaive, otherwise fallback | Stricter than "both worse than SeasonalNaive". It also covers the case where the kept champion is worse than the baseline. |
| `retrain.min_improvement = 0` | Kept as configured before the run. In practice I would set a margin (e.g. 2-3% relative) to avoid churning models on noise. The run promoted on a 0.25 pp difference, which is documented as a caveat. |
| `forecast --inject-dq-failure` switch | It shows the fallback path on the real pipeline (not only in tests). It writes to a separate file so it never overwrites the real forecast. |

## Testing, CI, Databricks

| Decision | Why |
|---|---|
| Test fixture = 4 real series sub-sampled from the processed data (CSV, ~170 KB) | CI needs no download. These are real data, not synthetic. |
| CLI smoke test runs tune -> backtest -> train -> forecast -> monitor -> retrain in a temp folder with a temp MLflow DB | It proves the commands work from a fresh state and leaves the real registry untouched. |
| Databricks notebook imports `src/forecasting` from a Git folder | Same code locally and on Databricks. No copy-paste drift. |
| Databricks job deploys tuned LightGBM, not the ensemble | It is the strongest single model and needs only pip packages available on serverless. Keeping the job simple matters on Free Edition. |
| Databricks **not run** | There is no workspace access from this machine. The README states this clearly. |

## Skipped / reduced

- **Seasonal AutoARIMA (m=52)**: too slow (measured). Replaced by the Fourier variants above.
- **Seasonal ETS (m=52)**: not supported by statsforecast. Replaced by MSTL_ETS.
- **CatBoost**: not needed, see above. XGBoost covers the second GBM.
- **Interval calibration fixes** (more conformal windows, quantile LightGBM): not done. Coverage is reported as is.
- **Databricks execution**: prepared only.
