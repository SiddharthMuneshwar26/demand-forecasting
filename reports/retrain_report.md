# Retraining report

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