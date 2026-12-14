# Model card: `demand_forecaster`

## Summary

| | |
|---|---|
| Task | Point forecast (plus an 80% interval where available) of **weekly unit sales per store x department**, 1-8 weeks ahead |
| Champion after training | Ensemble = mean of **MSTL_ETS** (STL period 52 + ETS) and **tuned global LightGBM** (registry v1) |
| Champion after the retrain run | **Tuned global LightGBM** refitted on all 277 weeks (registry v2, promoted from `@challenger`) |
| Fallback | SeasonalNaive (same week last year) |
| Registry | MLflow `demand_forecaster`, aliases `@champion`, `@challenger` (local sqlite). Databricks equivalent: `main.forecasting.demand_forecaster` (prepared, not run) |

## Intended use

- **For:** supply-chain and S&OP planners who need store x department volume for the next 8 weeks: replenishment
  budgets, labour planning, inventory targets at department level.
- **Not for:** item-level ordering (the model never sees items), new stores or departments with no history,
  price-setting or promotion-effect estimation (the model is not causal), or any horizon beyond 8 weeks
  (accuracy was only measured up to 8).

## Data

- M5 (Walmart), 10 stores in CA / TX / WI, 7 departments, Jan 2011 - May 2016, aggregated to 70 weekly series,
  19,390 rows, 66.8M units.
- Features: lags 1, 2, 4, 8, 13, 26, 52; rolling mean/std (4, 13, 26) on lag 1; week of year, month, quarter, year;
  store, state, department and category ids; known-future regressors (mean price, two price indices, event-type
  flags, event-day count, SNAP days, holiday / Christmas / Thanksgiving / Super Bowl week flags).
- Data quality (prepare step): no missing weeks, duplicates, nulls or negatives. Christmas-day closures are real
  zeros. 8.5% of weeks flagged as outliers and kept. See `reports/data_quality.md`.

## Training and validation

- Rolling-origin backtest: 6 x 8-week windows, step 8, expanding training window. Models are refit at every origin.
- Final holdout: last 8 weeks (2016-03-26 -> 2016-05-14), scored once.
- LightGBM hyper-parameters tuned with Optuna (30 trials) on windows 1-4 only.
- Leakage controls (unit-tested): lag/rolling features use only data before week t; price indices use a shifted
  trailing mean; Fourier terms depend only on the date; backtest training data always ends before the test window.

## Performance

| | WAPE % | Bias % | MAE | RMSE |
|---|---:|---:|---:|---:|
| Champion ensemble, backtest (mean of 6 windows) | 7.04 | -1.24 | 276.2 | 491.9 |
| Tuned LightGBM, backtest | 7.25 | -1.06 | 283.5 | 509.8 |
| SeasonalNaive, backtest | 15.06 | -8.24 | 589.3 | 991.2 |
| Champion ensemble, **holdout** | **7.83** | -2.70 | 336.8 | 595.4 |
| Tuned LightGBM, holdout | 7.58 | -2.48 | 326.4 | 595.1 |
| SeasonalNaive, holdout | 16.42 | -14.11 | 706.7 | 1436.0 |

Slices (champion, backtest, from RESULTS.md):
- By state: CA 6.77%, TX 7.11%, WI 7.44% WAPE. WI is under-forecast by 2.77%.
- By department: best HOUSEHOLD_1 5.55%, worst HOBBIES_2 15.98% (0.8% of volume). FOODS_2 is under-forecast by 3.33%.
- By horizon: 5.35% at 1 week ahead, 8.51% at 8 weeks ahead.
- By store: worst CA_2 at 10.45% WAPE and -7.71% bias. CA_2 had a level shift in 2015 that the history does not explain.
- Prediction intervals are **under-covering**: nominal 80%, actual 66.9% (LightGBM conformal, backtest) and 66.1% (holdout).

## Assumptions and limitations

1. **Aggregated level.** Store x department x week is smooth (no zero weeks). Item-level demand is intermittent and
   would need different models (Croston/TSB, Tweedie GBMs) and metrics.
2. **Sales are not demand.** M5 has no stock-out or on-shelf-availability data. When an item is out of stock its
   sales are zero or low, and the model learns that as low demand (censored demand). Forecasts are biased low for
   items or periods with frequent stock-outs.
3. **Known-future regressors.** Prices, events and SNAP days for the forecast weeks are taken from the data, as if
   the price plan and calendar were known at forecast time. In production the *planned* prices must be used. If the
   plan changes after the forecast, the forecast should be refreshed.
4. **Domain shift.** M5 is US grocery, household and hobby retail. Tyre demand (the target domain for this
   portfolio) differs: lower purchase frequency, strong winter/monsoon seasonality, OEM vs replacement channels,
   and drivers such as vehicle parc, fuel prices and dealer stocking. The pipeline transfers; the model and
   feature importances do not.
5. **Price is not causal here.** At department level price barely correlates with sales, and the price-feature
   gain (0.22 pp WAPE) may partly reflect assortment mix. Do not use this model for price-elasticity decisions.
6. **Recursive multi-step.** Errors compound: WAPE rises from 5.35% at week 1 to 8.51% at week 8, and bias drifts
   negative at longer horizons when demand is growing.
7. **Structural breaks.** Store-level step changes (CA_2 in 2015, WI_3 in 2012) are handled only through lags.
   There is no explicit changepoint feature.
8. **Small holdout.** One 8-week holdout is a small sample. The backtest is the more reliable estimate.
9. **Intervals too narrow.** Treat the 80% band as roughly a 65% band until it is recalibrated.

## Monitoring policy (`demand-forecast monitor`, thresholds in `config.yaml`)

| Check | Rule | Effect |
|---|---|---|
| Data quality on new actuals | schema, duplicates, nulls, negatives, missing weeks, series count, volume sanity | Any FAIL -> fallback |
| Accuracy | live WAPE > backtest WAPE x 1.2 -> FAIL, > backtest -> WARN | FAIL -> trigger retrain |
| Bias | abs(bias) > 10% -> FAIL, > 5% -> WARN | FAIL -> trigger retrain |
| Drift | PSI > 0.2 -> FAIL, > 0.1 or KS p < 0.01 -> WARN, on y, y_rel, price, price indices | Investigate. Not an automatic action |

First production period (holdout): accuracy WARN (7.83% vs 7.04%), bias PASS (-2.70%), data quality PASS.
Drift FAIL on y_rel (real ~10% level increase) and on the price features. The price drift is a PSI artefact: mean
price is unchanged and the indices simply varied less. See RESULTS.md section 9.

## Retraining and fallback policy (`demand-forecast retrain`)

1. Data-quality gate on the latest data. FAIL -> **fallback**: serve SeasonalNaive and log the reason.
2. Candidates (MSTL_ETS, ARIMAX, tuned LightGBM, XGBoost, ensemble) are trained on data before the latest 8 weeks
   and scored on those weeks. The best one is the **challenger**.
3. The champion's own forecast for the same weeks is scored.
4. **Promote** if challenger WAPE < champion WAPE and abs(challenger bias) <= 10%. The challenger is refitted on all
   data, registered with `@challenger`, then `@champion` is moved to it. Otherwise **keep** the champion and still
   register the challenger with `@challenger` for audit.
5. Whatever would be served must beat SeasonalNaive on that window, otherwise **fallback**.
6. Any exception in the pipeline -> **fallback**.

Run result: promote (tuned LightGBM 7.58% vs ensemble 7.83%, bias -2.48%). Every branch is covered by tests.

## Ethical and business risks

- **Under-forecasting** (negative bias) leads to stock-outs, lost sales and unhappy customers. For FOODS this can
  affect SNAP-dependent households in the weeks when SNAP benefits arrive, which is exactly when demand peaks.
  Watch bias in SNAP weeks.
- **Over-forecasting** leads to excess inventory, waste for perishables and tied-up working capital.
- **Automation risk:** a silent promotion of a worse model. Mitigated by the bias limit, the SeasonalNaive floor,
  the registry history (rollback = move the alias back) and the logged reasons. A minimum-improvement margin is
  recommended before production use.
- **Feedback loops:** if forecasts drive orders and stock-outs censor sales, the model can learn its own
  under-forecasts. Stock-out-aware demand estimation is needed before item-level use.
- No personal data is used. The data are store-level aggregates.
