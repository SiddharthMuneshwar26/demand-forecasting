# Monitoring report

Forecast origin ("today"): **2016-03-26**; actuals received for **8 weeks** (2016-03-26 -> 2016-05-14), 70 series.
Model served: **Ensemble**. Backtest WAPE of this model: 7.04%.

## Overall status: **FAIL**

| check | status | detail |
|---|---|---|
| dq_schema | PASS | required columns present |
| dq_duplicates | PASS | 0 duplicated (unique_id, ds) rows |
| dq_null_target | PASS | 0 null target values |
| dq_negative_values | PASS | 0 negative unit sales |
| dq_missing_weeks | PASS | 0 missing series-weeks vs a full W-SAT calendar; 0 off-calendar dates |
| dq_zero_share | PASS | 0.00% of series-weeks have zero sales |
| dq_series_count | PASS | 70 series (expected 70) |
| dq_volume_sanity | PASS | mean weekly volume +10.5% vs last 52 reference weeks |
| dq_exog_complete | PASS | no exogenous table supplied |
| accuracy_wape | WARN | live WAPE 7.83% vs backtest 7.04% (fail above 8.45%) |
| accuracy_bias | PASS | live bias -2.70% (limit +-10%) |
| drift_y | PASS | PSI 0.037, KS stat 0.064 (p=0.0372) |
| drift_y_rel | FAIL | PSI 0.500, KS stat 0.291 (p=8.69e-37) |
| drift_price | FAIL | PSI 0.398, KS stat 0.084 (p=0.00198) |
| drift_price_index | FAIL | PSI 0.723, KS stat 0.241 (p=3.09e-25) |
| drift_price_index_item | FAIL | PSI 0.250, KS stat 0.150 (p=5.47e-10) |

## Weekly accuracy trail
| ds         |   WAPE |   Bias |   cumulative_WAPE |
|:-----------|-------:|-------:|------------------:|
| 2016-03-26 |   7.30 |   2.83 |              7.30 |
| 2016-04-02 |   7.01 |  -1.44 |              7.15 |
| 2016-04-09 |   8.20 |  -2.57 |              7.51 |
| 2016-04-16 |   6.00 |  -1.45 |              7.14 |
| 2016-04-23 |   5.84 |  -0.08 |              6.89 |
| 2016-04-30 |   8.59 |  -5.65 |              7.19 |
| 2016-05-07 |   9.21 |  -5.11 |              7.49 |
| 2016-05-14 |  10.09 |  -7.26 |              7.83 |

## Drift detail (reference = last 52 training weeks; current = new weeks)
PSI bins are deciles of the reference distribution. PSI < 0.1 stable, 0.1-0.2 moderate, > 0.2 significant. `y_rel` = units divided by each series' reference mean (removes the big-vs-small-series mix). Drift checks are diagnostics: they trigger an investigation, not a fallback. Only the data-quality gate and the accuracy/bias checks feed the retrain / fallback decision. Note that PSI on near-constant ratio features (price indices) can be large even when the change is economically negligible - always read PSI together with the reference/current means below.

| feature          |   ref_mean |   new_mean |   ref_std |   new_std |
|:-----------------|-----------:|-----------:|----------:|----------:|
| y                |  3895.5657 |  4303.1375 | 4066.1551 | 4515.5486 |
| y_rel            |     1.0000 |     1.0993 |    0.1583 |    0.1540 |
| price            |     4.3805 |     4.3792 |    1.4152 |    1.4123 |
| price_index      |     1.0003 |     0.9999 |    0.0033 |    0.0016 |
| price_index_item |     1.0003 |     1.0002 |    0.0024 |    0.0020 |

| feature          |   PSI |   KS_stat |   KS_pvalue | status   |
|:-----------------|------:|----------:|------------:|:---------|
| y                | 0.037 |     0.064 |       0.037 | pass     |
| y_rel            | 0.500 |     0.291 |       0.000 | fail     |
| price            | 0.398 |     0.084 |       0.002 | fail     |
| price_index      | 0.723 |     0.241 |       0.000 | fail     |
| price_index_item | 0.250 |     0.150 |       0.000 | fail     |

## Holdout result (evaluated once)
| model          | role            |   WAPE |   Bias |    MAE |    RMSE |   MAPE |   sMAPE |   Coverage80 |
|:---------------|:----------------|-------:|-------:|-------:|--------:|-------:|--------:|-------------:|
| Ensemble       | champion        |   7.83 |  -2.70 | 336.83 |  595.44 |   9.17 |    9.53 |       nan    |
| MSTL_ETS       | ensemble member |   8.76 |  -2.93 | 377.01 |  651.50 |  10.30 |   10.84 |        60.89 |
| LightGBM_tuned | ensemble member |   7.58 |  -2.48 | 326.37 |  595.08 |   8.81 |    9.05 |        66.07 |
| SeasonalNaive  | baseline        |  16.42 | -14.11 | 706.69 | 1436.01 |  15.86 |   18.25 |       nan    |