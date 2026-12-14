# Results

Every number below was produced by one end-to-end run of the pipeline on the full M5 data
(`bash scripts/run_all.sh`, which calls the CLI steps in order) and copied into this file by
`python scripts/make_results.py`. Nothing is estimated or typed by hand.

**Setup.** 70 weekly series (10 stores x 7 departments), 2011-01-29 -> 2016-05-14 (277 weeks).
Horizon 8 weeks. Rolling-origin backtest: 6 windows x 8 weeks, step 8, expanding training window,
first cutoff 2015-04-18, last test week 2016-03-19. Final holdout = the last 8 weeks (2016-03-26 -> 2016-05-14),
scored once. Metrics are computed per window over all 70 series x 8 weeks and then averaged over windows.

## Commands and runtime

```bash
demand-forecast prepare      # download, aggregate, features, data-quality report
demand-forecast tune         # Optuna, 30 trials, windows 1-4 only
demand-forecast backtest     # 15 model columns x 6 windows + reports
demand-forecast train        # fit champion on all pre-holdout data, register @champion
demand-forecast forecast     # "today" = 2016-03-26, next 8 weeks
demand-forecast forecast --inject-dq-failure   # demo of the fallback path
demand-forecast monitor      # actuals arrive: accuracy, data quality, drift, holdout score
demand-forecast retrain      # challenger vs champion on the latest window, promote / keep / fallback
```

| step                         |   seconds |
|:-----------------------------|----------:|
| prepare                      |        20 |
| tune                         |        95 |
| backtest                     |       169 |
| train                        |         8 |
| forecast                     |         6 |
| forecast --inject-dq-failure |         5 |
| monitor                      |         4 |
| retrain                      |        24 |

Machine: Windows 11 laptop, Python 3.12, 24 logical cores; total ~5.5 minutes.

## 1. Leaderboard (6 backtest windows, sorted by WAPE)

Lower is better for WAPE/MAE/RMSE/MAPE/sMAPE. Bias = sum(forecast - actual) / sum(actual): negative = under-forecast.
`WAPE_std_windows` = standard deviation of WAPE across the 6 windows. `Coverage80` = share of actuals inside the
80% prediction interval (target 80%). FVA = Forecast Value Added vs SeasonalNaive (percentage points and relative %).
MAPE excluded 0 observations (no zero actuals at this aggregation).

| model                |   WAPE |   Bias |    MAE |   RMSE |   MAPE |   sMAPE |   WAPE_std_windows |   Coverage80 |   FVA_pp |   FVA_rel_% |
|:---------------------|-------:|-------:|-------:|-------:|-------:|--------:|-------------------:|-------------:|---------:|------------:|
| Ensemble             |   7.04 |  -1.24 | 276.20 | 491.88 |   8.74 |    8.69 |               0.39 |       nan    |     8.01 |       53.22 |
| LightGBM_tuned       |   7.25 |  -1.06 | 283.46 | 509.82 |   9.19 |    9.15 |               0.49 |        66.88 |     7.81 |       51.86 |
| MSTL_ETS             |   7.85 |  -1.41 | 308.39 | 548.36 |   9.32 |    9.27 |               0.70 |        71.10 |     7.20 |       47.84 |
| LightGBM             |   7.93 |   0.18 | 309.55 | 562.47 |   9.63 |    9.39 |               1.09 |        65.77 |     7.13 |       47.37 |
| XGBoost              |   8.04 |  -0.11 | 314.13 | 577.21 |   9.64 |    9.43 |               1.10 |        65.68 |     7.02 |       46.60 |
| SARIMAX_Fourier_Exog |   8.10 |  -1.13 | 317.51 | 549.55 |  10.56 |   10.37 |               0.60 |        88.24 |     6.96 |       46.21 |
| AutoARIMA_Fourier    |   8.48 |  -0.59 | 331.85 | 589.55 |  10.33 |   10.21 |               0.42 |        78.78 |     6.58 |       43.72 |
| Prophet              |   9.66 |  -3.28 | 378.90 | 688.02 |  11.65 |   11.62 |               0.85 |        59.58 |     5.40 |       35.87 |
| AutoETS              |   9.79 |  -1.13 | 383.26 | 700.31 |  11.57 |   11.17 |               1.39 |        85.12 |     5.27 |       35.01 |
| WindowAverage        |  10.07 |  -2.14 | 395.69 | 728.91 |  12.12 |   11.89 |               1.71 |       nan    |     4.99 |       33.14 |
| Naive                |  11.68 |  -0.73 | 455.84 | 852.21 |  12.74 |   12.30 |               3.08 |        90.86 |     3.38 |       22.47 |
| SeasonalNaive        |  15.06 |  -8.24 | 589.34 | 991.16 |  16.85 |   19.08 |               0.51 |        79.43 |     0.00 |        0.00 |

**Champion: Ensemble** = mean of MSTL_ETS and LightGBM_tuned
(backtest WAPE 7.04%, bias -1.24%), versus SeasonalNaive 15.06% -> it removes
53.2% of the baseline's error.

### Windows 5-6 only (never seen by the Optuna tuner)

Tuning used windows 1-4, so windows 5-6 are an honest check that tuning did not overfit.

| model                |   WAPE |   Bias |    MAE |    RMSE |
|:---------------------|-------:|-------:|-------:|--------:|
| Ensemble             |   7.07 |  -2.72 | 281.73 |  502.79 |
| LightGBM_tuned       |   7.10 |  -2.57 | 281.16 |  479.11 |
| LightGBM             |   7.90 |  -3.54 | 313.27 |  556.04 |
| XGBoost              |   7.97 |  -3.56 | 315.94 |  559.36 |
| MSTL_ETS             |   8.20 |  -2.87 | 327.72 |  600.09 |
| AutoARIMA_Fourier    |   8.48 |  -2.76 | 337.41 |  575.34 |
| SARIMAX_Fourier_Exog |   8.79 |  -4.48 | 349.66 |  613.37 |
| Prophet              |   9.30 |  -2.50 | 371.95 |  674.91 |
| AutoETS              |  10.64 |  -5.36 | 424.47 |  765.30 |
| WindowAverage        |  11.40 |  -4.89 | 456.67 |  817.28 |
| Naive                |  12.41 |  -7.80 | 493.90 |  933.17 |
| SeasonalNaive        |  15.35 | -11.47 | 609.37 | 1083.33 |

### Are the differences consistent? (per-window WAPE, %)

|   window |   Ensemble |   LightGBM_tuned |   MSTL_ETS |   LightGBM |   XGBoost |   SARIMAX_Fourier_Exog |   AutoARIMA_Fourier |   Prophet |   SeasonalNaive |
|---------:|-----------:|-----------------:|-----------:|-----------:|----------:|-----------------------:|--------------------:|----------:|----------------:|
|     1.00 |       6.72 |             6.79 |       7.30 |       7.07 |      7.04 |                   7.43 |                8.09 |      9.79 |           14.71 |
|     2.00 |       7.05 |             7.03 |       7.88 |       7.11 |      7.35 |                   8.14 |                8.20 |      9.93 |           14.23 |
|     3.00 |       7.53 |             7.89 |       7.98 |       7.56 |      7.80 |                   7.69 |                8.47 |     10.45 |           15.56 |
|     4.00 |       6.83 |             7.59 |       7.58 |      10.00 |     10.11 |                   7.76 |                9.14 |      9.17 |           15.16 |
|     5.00 |       6.65 |             7.54 |       7.24 |       8.18 |      8.32 |                   8.52 |                8.14 |      8.20 |           15.48 |
|     6.00 |       7.49 |             6.67 |       9.15 |       7.63 |      7.63 |                   9.05 |                8.81 |     10.40 |           15.22 |

| comparison                                  | windows won by first   |   mean WAPE diff (pp) |
|:--------------------------------------------|:-----------------------|----------------------:|
| Ensemble vs LightGBM_tuned                  | 4 of 6                 |                 -0.20 |
| Ensemble vs MSTL_ETS                        | 6 of 6                 |                 -0.81 |
| LightGBM_tuned vs LightGBM                  | 5 of 6                 |                 -0.68 |
| LightGBM_tuned vs LightGBM_tuned_noexog     | 6 of 6                 |                 -0.72 |
| LightGBM_tuned vs LightGBM_tuned_noprice    | 4 of 6                 |                 -0.22 |
| LightGBM_tuned vs LightGBM_tuned_nolonglags | 4 of 6                 |                 -0.14 |
| SARIMAX_Fourier_Exog vs AutoARIMA_Fourier   | 4 of 6                 |                 -0.37 |

## 2. Forecast Value Added vs SeasonalNaive

| model                |   WAPE |   FVA_pp |   FVA_rel_% |
|:---------------------|-------:|---------:|------------:|
| Ensemble             |   7.04 |     8.01 |       53.22 |
| LightGBM_tuned       |   7.25 |     7.81 |       51.86 |
| MSTL_ETS             |   7.85 |     7.20 |       47.84 |
| LightGBM             |   7.93 |     7.13 |       47.37 |
| XGBoost              |   8.04 |     7.02 |       46.60 |
| SARIMAX_Fourier_Exog |   8.10 |     6.96 |       46.21 |
| AutoARIMA_Fourier    |   8.48 |     6.58 |       43.72 |
| Prophet              |   9.66 |     5.40 |       35.87 |
| AutoETS              |   9.79 |     5.27 |       35.01 |
| WindowAverage        |  10.07 |     4.99 |       33.14 |
| Naive                |  11.68 |     3.38 |       22.47 |
| SeasonalNaive        |  15.06 |     0.00 |        0.00 |

## 3. Ablation (tuned LightGBM, same hyper-parameters)

| variant | what is removed |
|---|---|
| LightGBM_tuned | nothing (full feature set) |
| LightGBM_tuned_noexog | all known-future regressors: price, price indices, event flags, SNAP, holiday flags |
| LightGBM_tuned_noprice | only the 3 price features (events / SNAP kept) |
| LightGBM_tuned_nolonglags | lags 26 and 52 and the 26-week rolling window |

| model                     |   WAPE |   Bias |    MAE |   RMSE |
|:--------------------------|-------:|-------:|-------:|-------:|
| LightGBM_tuned            |   7.25 |  -1.06 | 283.46 | 509.82 |
| LightGBM_tuned_nolonglags |   7.39 |  -1.23 | 289.08 | 516.16 |
| LightGBM_tuned_noprice    |   7.47 |  -0.87 | 291.98 | 525.21 |
| LightGBM_tuned_noexog     |   7.97 |  -0.36 | 311.23 | 561.07 |
| SeasonalNaive             |  15.06 |  -8.24 | 589.34 | 991.16 |

- Removing the whole exogenous block costs **+0.72 pp** WAPE and was worse in every window - the biggest single effect.
- Removing only price costs +0.22 pp (better with price in 4 of 6 windows), so most of the exogenous value comes from events / SNAP / holidays. This matches the EDA, where price had near-zero correlation with relative sales at this aggregation.
- Removing long lags costs +0.14 pp (4 of 6 windows): yearly memory helps a little; week-of-year and holiday flags already carry much of the seasonality.

## 4. Hyper-parameter tuning (Optuna TPE, seed 42)

- Objective: mean WAPE over backtest windows 1-4. Trials: 30. Trial 0 = the hand-picked defaults.
- Default LightGBM WAPE on windows 1-4: **7.937%** -> best: **7.323%**
  (trial WAPE range 7.323-9.002%, median 7.667%).
- On all 6 windows: LightGBM default 7.93% -> tuned 7.25%; on untouched windows 5-6: 7.90% -> 7.10%.
- Best parameters: `{"n_estimators": 900, "learning_rate": 0.06, "num_leaves": 11, "min_child_samples": 84, "subsample": 0.9866, "colsample_bytree": 0.5656, "reg_lambda": 0.0076, "objective": "l1", "subsample_freq": 1}`.
  The search preferred a small, heavily regularised tree model (few leaves, many samples per leaf) and the L1 (median) objective.

Top features of the final tuned LightGBM (share of total gain):

| feature                         |   gain share % |
|:--------------------------------|---------------:|
| lag1                            |           26.4 |
| rolling_mean_lag1_window_size4  |           21.2 |
| lag4                            |            8.8 |
| dept_id                         |            4.3 |
| lag52                           |            4.2 |
| snap_days                       |            3.4 |
| week_of_year                    |            3.4 |
| rolling_mean_lag1_window_size13 |            2.9 |
| store_id                        |            2.8 |
| lag8                            |            2.5 |
| price                           |            2.2 |
| lag13                           |            1.7 |

## 5. Slice analysis (Ensemble vs SeasonalNaive, all 6 windows pooled)

### By state (region)
| state_id   |   Bias Ensemble |   Bias SeasonalNaive |   WAPE Ensemble |   WAPE SeasonalNaive |
|:-----------|----------------:|---------------------:|----------------:|---------------------:|
| CA         |           -1.09 |                -8.06 |            6.77 |                16.72 |
| TX         |            0.11 |                -5.58 |            7.11 |                12.69 |
| WI         |           -2.77 |               -11.19 |            7.44 |                14.82 |

### By department (product)
| dept_id     |   Bias Ensemble |   Bias SeasonalNaive |   WAPE Ensemble |   WAPE SeasonalNaive |
|:------------|----------------:|---------------------:|----------------:|---------------------:|
| FOODS_1     |           -0.47 |               -12.01 |           10.33 |                17.39 |
| FOODS_2     |           -3.33 |               -19.62 |            8.81 |                20.29 |
| FOODS_3     |           -1.09 |                 0.71 |            6.77 |                12.34 |
| HOBBIES_1   |           -1.65 |               -15.21 |            5.96 |                15.97 |
| HOBBIES_2   |            0.98 |               -10.69 |           15.98 |                22.48 |
| HOUSEHOLD_1 |           -0.61 |               -16.19 |            5.55 |                16.75 |
| HOUSEHOLD_2 |           -0.83 |                -9.78 |            6.12 |                12.33 |

### By backtest window (time period)
|   window |   Bias Ensemble |   Bias SeasonalNaive |   WAPE Ensemble |   WAPE SeasonalNaive |
|---------:|----------------:|---------------------:|----------------:|---------------------:|
|     1.00 |           -1.65 |                -4.19 |            6.72 |                14.71 |
|     2.00 |           -1.41 |                -5.98 |            7.05 |                14.23 |
|     3.00 |           -0.86 |                -7.91 |            7.53 |                15.56 |
|     4.00 |            1.94 |                -8.39 |            6.83 |                15.16 |
|     5.00 |           -3.03 |               -10.35 |            6.65 |                15.48 |
|     6.00 |           -2.41 |               -12.59 |            7.49 |                15.22 |

### By horizon step (weeks ahead)
|   h_step |   Bias Ensemble |   Bias SeasonalNaive |   WAPE Ensemble |   WAPE SeasonalNaive |
|---------:|----------------:|---------------------:|----------------:|---------------------:|
|     1.00 |           -0.24 |                -6.53 |            5.35 |                13.83 |
|     2.00 |           -0.87 |                -6.53 |            6.51 |                14.94 |
|     3.00 |           -0.70 |                -8.67 |            6.76 |                16.67 |
|     4.00 |           -0.93 |                -8.32 |            7.23 |                15.73 |
|     5.00 |           -0.67 |                -8.87 |            6.50 |                15.56 |
|     6.00 |           -1.58 |                -8.93 |            7.39 |                14.46 |
|     7.00 |           -3.16 |                -9.09 |            8.14 |                15.04 |
|     8.00 |           -1.79 |                -9.37 |            8.51 |                14.29 |

Error grows with the horizon: Ensemble WAPE goes from 5.35% one week ahead to 8.51% eight weeks ahead, and bias drifts negative at longer horizons
(recursive forecasting compounds its own errors, and the series were growing).
HOBBIES_2 (0.8% of volume) has the highest WAPE (15.98%): small, noisy series are hard in relative terms.

## 6. Bias by state and department - business meaning

Positive bias = over-forecast -> excess inventory, working capital and markdowns.
Negative bias = under-forecast -> stock-outs, lost sales and expedited replenishment.

| slice      | value       |   Bias Ensemble % | meaning                                       |   Bias SeasonalNaive % |
|:-----------|:------------|------------------:|:----------------------------------------------|-----------------------:|
| state      | CA          |             -1.09 | balanced (within +-2%)                        |                  -8.06 |
| state      | TX          |              0.11 | balanced (within +-2%)                        |                  -5.58 |
| state      | WI          |             -2.77 | under-forecast -> stock-out / lost-sales risk |                 -11.19 |
| department | FOODS_1     |             -0.47 | balanced (within +-2%)                        |                 -12.01 |
| department | FOODS_2     |             -3.33 | under-forecast -> stock-out / lost-sales risk |                 -19.62 |
| department | FOODS_3     |             -1.09 | balanced (within +-2%)                        |                   0.71 |
| department | HOBBIES_1   |             -1.65 | balanced (within +-2%)                        |                 -15.21 |
| department | HOBBIES_2   |              0.98 | balanced (within +-2%)                        |                 -10.69 |
| department | HOUSEHOLD_1 |             -0.61 | balanced (within +-2%)                        |                 -16.19 |
| department | HOUSEHOLD_2 |             -0.83 | balanced (within +-2%)                        |                  -9.78 |

The champion is close to unbiased overall (-1.24%), with the largest under-forecast in WI
and FOODS_2. SeasonalNaive under-forecasts everywhere (overall -8.24%) because it repeats last year
and the business grew about 4-5% a year - a planner using it would be systematically short of stock.

## 7. Prediction intervals - empirical coverage of the nominal 80% interval

| model                |   backtest coverage of 80% interval (%) |   holdout coverage (%) |
|:---------------------|----------------------------------------:|-----------------------:|
| LightGBM_tuned       |                                   66.88 |                  66.07 |
| MSTL_ETS             |                                   71.10 |                  60.89 |
| LightGBM             |                                   65.77 |                 nan    |
| XGBoost              |                                   65.68 |                 nan    |
| SARIMAX_Fourier_Exog |                                   88.24 |                 nan    |
| AutoARIMA_Fourier    |                                   78.78 |                 nan    |
| Prophet              |                                   59.58 |                 nan    |
| AutoETS              |                                   85.12 |                 nan    |
| Naive                |                                   90.86 |                 nan    |
| SeasonalNaive        |                                   79.43 |                 nan    |

LightGBM uses conformal intervals from mlforecast (3 calibration windows x 8 weeks); the statistical models use their
native intervals. Most intervals are **too narrow** (coverage below 80%): the conformal calibration set is small and
errors are not stationary (the series were growing). SARIMAX, AutoETS and Naive are at or above 80% because their
intervals are wide. The ensemble has no calibrated interval of its own (averaging two members' interval bounds is not
a valid interval); the forecast file carries the LightGBM member's conformal band as an indicative range only.

## 8. Final holdout (evaluated once, 2016-03-26 -> 2016-05-14)

The champion was selected and fitted before the holdout was looked at. Its two members are shown for transparency
(they were also fixed beforehand).

| model          | role            |   WAPE |   Bias |    MAE |    RMSE |   MAPE |   sMAPE |   Coverage80 |
|:---------------|:----------------|-------:|-------:|-------:|--------:|-------:|--------:|-------------:|
| Ensemble       | champion        |   7.83 |  -2.70 | 336.83 |  595.44 |   9.17 |    9.53 |       nan    |
| MSTL_ETS       | ensemble member |   8.76 |  -2.93 | 377.01 |  651.50 |  10.30 |   10.84 |        60.89 |
| LightGBM_tuned | ensemble member |   7.58 |  -2.48 | 326.37 |  595.08 |   8.81 |    9.05 |        66.07 |
| SeasonalNaive  | baseline        |  16.42 | -14.11 | 706.69 | 1436.01 |  15.86 |   18.25 |       nan    |

- Champion holdout WAPE **7.83%** vs backtest 7.04% - worse, but within the 20% degradation limit used by monitoring.
- SeasonalNaive holdout WAPE 16.42% with bias -14.11%: the champion removes 52.3% of the baseline error.
- In the holdout the tuned LightGBM alone (7.58%) beat the ensemble - the opposite of the backtest, where the ensemble won 4 of 6 windows. One 8-week window is a small sample.

Holdout by state and department:

| slice       |   WAPE Ensemble |   WAPE LightGBM_tuned |   WAPE MSTL_ETS |   WAPE SeasonalNaive |   Bias Ensemble |   Bias LightGBM_tuned |   Bias MSTL_ETS |   Bias SeasonalNaive |
|:------------|----------------:|----------------------:|----------------:|---------------------:|----------------:|----------------------:|----------------:|---------------------:|
| CA          |            8.26 |                  7.87 |            9.05 |                17.56 |           -2.06 |                 -1.15 |           -2.96 |               -14.54 |
| FOODS_1     |           12.43 |                 13.36 |           12.81 |                19.65 |           -4.35 |                 -4.10 |           -4.60 |               -11.51 |
| FOODS_2     |            9.51 |                  7.62 |           12.76 |                25.14 |           -4.99 |                 -2.77 |           -7.21 |               -23.78 |
| FOODS_3     |            7.21 |                  7.29 |            7.63 |                16.87 |           -2.52 |                 -3.03 |           -2.01 |               -16.13 |
| HOBBIES_1   |            5.58 |                  5.44 |            6.25 |                 9.35 |           -1.28 |                 -1.78 |           -0.78 |                -5.67 |
| HOBBIES_2   |           16.92 |                 15.91 |           18.46 |                20.04 |           -9.63 |                 -6.44 |          -12.82 |                -6.04 |
| HOUSEHOLD_1 |            6.55 |                  6.28 |            7.41 |                11.77 |           -0.05 |                  0.71 |           -0.81 |                -8.42 |
| HOUSEHOLD_2 |            8.58 |                  8.07 |            9.37 |                11.74 |           -6.47 |                 -6.27 |           -6.66 |                -9.78 |
| TX          |            6.08 |                  6.30 |            6.80 |                 8.78 |            0.48 |                  0.30 |            0.67 |                -5.26 |
| WI          |            8.72 |                  8.28 |           10.03 |                21.36 |           -6.29 |                 -6.64 |           -5.94 |               -21.05 |

## 9. Monitoring (simulated production, "today" = 2016-03-26)

Overall status: **FAIL**.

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

Weekly accuracy trail:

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

How to read this:
- **Accuracy:** WAPE 7.83% is above the backtest's 7.04% (WARN) but below the 20% degradation limit; bias is within +-10%.
  The trail shows the last three weeks getting worse with growing negative bias: demand in April-May 2016 was
  **16.4% above the same weeks of 2015** and the model under-shot the growth.
- **Data quality:** all checks pass.
- **Drift:** `y_rel` (units relative to each series' last-year mean) shows real drift - the level rose ~10%.
  The price drifts are statistically significant but economically negligible: mean price 4.38 -> 4.38, price index mean
  1.0003 -> 0.9999; the indices simply varied less (std 0.0033 -> 0.0016). With decile bins on a near-constant ratio, PSI
  over-reacts. I did not change the thresholds after seeing this (that would be tuning the monitor on the test period);
  the fix I would make is an effect-size guard (e.g. require a minimum change in mean) for ratio features.

## 10. Retraining, validation and fallback

Run: `bea565b3d3314aa593e483a60bdba246`. Validation window = most recent 8 weeks (2016-03-26 -> 2016-05-14); every candidate is trained only on data before 2016-03-26.

| role          | model                            |   WAPE |   Bias |    MAE |    RMSE |
|:--------------|:---------------------------------|-------:|-------:|-------:|--------:|
| baseline      | SeasonalNaive                    |  16.42 | -14.11 | 706.69 | 1436.01 |
| champion (v1) | Ensemble:MSTL_ETS+LightGBM_tuned |   7.83 |  -2.70 | 336.83 |  595.44 |
| candidate     | MSTL_ETS                         |   8.76 |  -2.93 | 377.01 |  651.50 |
| candidate     | SARIMAX_Fourier_Exog             |   8.49 |  -4.84 | 365.21 |  607.64 |
| candidate     | LightGBM_tuned                   |   7.58 |  -2.48 | 326.37 |  595.08 |
| candidate     | XGBoost                          |   7.87 |  -3.23 | 338.71 |  605.65 |
| candidate     | Ensemble:MSTL_ETS+LightGBM_tuned |   7.83 |  -2.70 | 336.83 |  595.44 |

**Decision: PROMOTE** - challenger WAPE 7.58% < champion 7.83% and |bias| 2.48% <= 10%

Served model: **challenger**. Registry after this run: @champion -> v2, @challenger -> v2

- The retrain re-ran model selection over the candidates on the newest 8 weeks (trained only on data before them),
  compared the best (challenger) with the registered champion's forecast for the same weeks, and applied the policy
  in `src/forecasting/retrain.py`. Decision: **PROMOTE** - challenger WAPE 7.58% < champion 7.83% and |bias| 2.48% <= 10%
- The challenger was then refitted on all 277 weeks and registered as a new version: alias `@challenger` first,
  then `@champion` moved to it (model registry history: v1 = ensemble, v2 = tuned LightGBM).
- Caveat: choosing the best of 5 candidates on a single 8-week window has selection bias, and the margin here is small
  (0.25 pp). With more time I would require a minimum improvement (`retrain.min_improvement`, currently 0) or validate on
  several recent windows.
- **Fallback demonstrated on the real pipeline:** `forecast --inject-dq-failure` corrupted 5 values (negative sales), the
  data-quality gate failed and SeasonalNaive was served (`reports/forecasts/forecast_2016-03-26_dqfail.csv`). Tests cover
  the other branches (no champion in the registry, retrain pipeline exception, both models worse than SeasonalNaive,
  challenger too biased).

## 11. Figures

| file | content |
|---|---|
| `reports/figures/actual_vs_forecast.png` | 4 representative series: actuals, Ensemble, SeasonalNaive, LightGBM 80% interval over the 6 backtest windows |
| `reports/figures/wape_by_horizon.png` | WAPE by weeks ahead (top models + baseline) |
| `reports/figures/wape_by_dept.png` | WAPE by department |
| `reports/figures/wape_by_window.png` | WAPE by backtest window |
| `reports/figures/residuals.png` | distribution of percentage errors |
| `reports/figures/feature_importance.png` | LightGBM gain importance |
| `reports/figures/eda_*.png` | EDA plots (trend, seasonality, STL, ACF/PACF, price, SNAP) |

## 12. CV bullet suggestions (all numbers from this run)

- Built an end-to-end weekly demand forecasting pipeline for 70 store x department series (Walmart M5, 66.8M units) with rolling-origin backtesting (6 x 8-week windows) and a final untouched holdout; the champion ensemble (MSTL-ETS + tuned global LightGBM) reached **7.0% WAPE in backtest and 7.8% on the holdout vs 16.4% for a seasonal-naive baseline**.
- Benchmarked 12 models (naive baselines, ETS, MSTL, ARIMA with Fourier terms, ARIMAX with price/SNAP/holiday regressors, Prophet, LightGBM, XGBoost, ensemble) using WAPE, MAPE, RMSE, MAE and forecast bias, with error slices by region, department, period and horizon; forecast value added of **53%** over the baseline.
- Engineered lag, rolling-window, calendar, price, event and SNAP features with leakage-safe construction (unit-tested); ablation showed the known-future event/SNAP/price block cut WAPE by 0.72 pp and helped in all 6 windows.
- Tuned LightGBM with Optuna (30 trials, tuned on the first 4 windows only), improving WAPE from 7.94% to 7.32% and confirmed the gain on held-out windows (7.90% -> 7.10%).
- Productionised with MLflow tracking and Model Registry (champion/challenger aliases), automated retraining with a promote/keep/fallback policy, data-quality gates, and monitoring of accuracy, bias and drift (PSI, KS); 39 pytest tests and GitHub Actions CI; Databricks Jobs/Delta/Unity Catalog deployment prepared.

## Repository

See the bottom of README.md for the GitHub URL (or the push commands if it was not pushed).
