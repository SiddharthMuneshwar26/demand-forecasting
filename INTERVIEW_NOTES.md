# Interview notes: demand forecasting project

Plain-English notes for talking about this project. All numbers come from the real run (see RESULTS.md).

---

## 1. Two-minute walkthrough (say this out loud)

> "I built an end-to-end weekly demand forecasting pipeline on the M5 Walmart dataset: 10 stores in 3 US states,
> 7 departments, five years of daily sales with prices, an event calendar and SNAP food-stamp days.
>
> I framed it as a planning problem: forecast weekly units for each store and department, 8 weeks ahead, to
> support inventory and replenishment. That gives 70 weekly series. I aggregated memory-safely, before reshaping,
> and built known-future features: price, a promotion price index, event and holiday flags, and SNAP days.
>
> For validation I used a rolling-origin backtest: 6 windows of 8 weeks, refitting every model at each origin.
> I kept the last 8 weeks completely untouched as a final holdout.
>
> I compared 12 models: naive baselines, ETS, MSTL, ARIMA with Fourier terms, an ARIMAX with price, SNAP and
> holiday regressors, Prophet, a global LightGBM across all series, XGBoost, and an ensemble. The headline metric
> is WAPE, because it is volume-weighted, and I always report bias next to it.
>
> The best model was an ensemble of MSTL and a tuned LightGBM: 7.0% WAPE in backtest versus 15.1% for seasonal
> naive, so it removes about 53% of the baseline error. On the holdout it scored 7.8% against 16.4% for the
> baseline. I sliced errors by state, department, time window and horizon. For example, error grows from 5.4% one
> week ahead to 8.5% eight weeks ahead, and the smallest department is the hardest.
>
> Then I productionised it. MLflow tracks every run, and the model registry uses champion and challenger aliases.
> A monitoring step checks accuracy, bias, data quality and drift with PSI and KS. A retraining job promotes a
> challenger only if it beats the champion without too much bias, and falls back to seasonal naive if data
> quality fails or nothing beats the baseline. It has 39 tests, CI on GitHub Actions, and a Databricks job
> definition with Delta and Unity Catalog, prepared but not yet run there."

---

## 2. Why each choice was made

**Why weekly and not daily?** Replenishment and S&OP decisions are weekly. Weekly data is far less noisy (no
day-of-week effect, no zero days) and Walmart prices change weekly, so price features line up exactly with sales
weeks. Daily would add noise without changing a weekly decision.

**Why store x department?** It is a realistic planning level (department budgets, store inventory). It keeps 70
smooth series with no zero weeks. Item level would be intermittent demand, a different problem.

**Why h = 8 weeks?** It is a typical replenishment and S&OP horizon: long enough to place orders and plan
labour, short enough that the known-future calendar and price plans exist.

**Why rolling-origin (time-series cross-validation)?** A single train/test split gives one number from one season.
Six windows show whether a model is consistently good (e.g. the ensemble beat MSTL in 6 of 6 windows). Each origin
uses only past data, exactly as in production. Random K-fold would leak the future into the past.

**Why also a holdout?** I used the backtest to choose models and tune. That makes the backtest score slightly
optimistic. The untouched holdout gives one final, clean check.

**Why WAPE over MAPE?** MAPE divides each error by its own actual. Small series and low weeks blow it up, and it is
undefined at zero. WAPE = total absolute error / total actual, so it weights by volume, which is what the business
cares about (units and money). In my run MAPE excluded 0 points (no zeros at this level), but at item level it
would break.

**Why bias as well?** WAPE does not tell you the direction. A -8% bias (SeasonalNaive) means systematic stock-outs
even if WAPE looked acceptable. Planners can live with noise, but not with a forecast that is always low.

**Why a global LightGBM?** One model learns from all 70 series at once: shared seasonality, holiday and SNAP effects.
It has 70x more training rows than any single series. Per-series scaling (`LocalStandardScaler`) lets a 30,000-unit
series and a 50-unit series share the same trees. It also handles many exogenous features and non-linear effects
easily.

**Why do lags start where they do?** Lag 1 captures the current level. The PACF had a big spike at lag 1, and lag 1
gets 26% of the model's gain. Lags 2, 4, 8, 13 give short, monthly and quarterly memory. Lags 26 and 52 give half-year
and same-week-last-year. The rolling mean and std over 4, 13 and 26 weeks are computed on lag 1, so they never
include the week being predicted.

**How was leakage prevented?**
1. Lags and rolling features only use earlier weeks (unit test: changing future y does not change past features).
2. The price index divides by a trailing mean that is shifted one week (unit test).
3. Fourier terms depend only on the date.
4. Every backtest window trains on data up to the cutoff only (unit test). Tuning used windows 1-4 only, and the
   holdout was never used for any choice.

**How do known-future regressors work?** Some drivers are known before the week happens: the event calendar,
holidays, SNAP days (set by each state), and planned prices. For the 8 forecast weeks I feed their real future
values to the model. That is allowed because the business knows them at forecast time. The caveat: in production
you must use the price *plan* as it was at forecast time, not the realised price.

**Recursive vs direct multi-step?** Recursive: one model predicts week 1, then uses that prediction as lag 1 to
predict week 2, and so on. It is simple (one model), but errors compound: WAPE rose from 5.35% to 8.51% over 8 weeks.
Direct: one model per horizon (8 models), each trained to predict t+h directly. There is no compounding, but each
model can only use lags of h or more, and you train and maintain 8 models. With more time I would test direct, or
a hybrid, for weeks 5-8.

**What did the ablation show?**
- Removing all known-future regressors: WAPE 7.25% -> 7.97% (+0.72 pp), worse in all 6 windows. The biggest effect.
- Removing only price: 7.47% (+0.22 pp, worse in 4 of 6 windows). So events, holidays and SNAP carry most of the
  value. This matches the EDA, where price had near-zero correlation with sales at department level.
- Removing lags 26/52: 7.39% (+0.14 pp, 4 of 6 windows). Small, because week-of-year and holiday flags already
  carry much of the seasonality.

**What does bias tell the business?** Champion bias -1.24% overall means it is close to balanced. WI (-2.77%) and
FOODS_2 (-3.33%) lean low, which means a stock-out risk there, so planners might add safety stock. SeasonalNaive's
-8.2% (holdout -14.1%) shows why last year's numbers are dangerous when the business is growing about 4-5% a year.

**What would I do next with more time?**
1. Fix the intervals (66% actual coverage for a nominal 80%): more conformal windows, or quantile LightGBM.
2. Add a margin to the promotion rule and validate on several recent windows, not one.
3. Try direct or hybrid multi-step for the longer horizons, and hierarchical reconciliation (store -> state -> total)
   so forecasts add up.
4. Add changepoint / level-shift features for stores like CA_2.
5. Go to item level with intermittent-demand methods and stock-out-aware (censored) demand.
6. Run the Databricks job for real and use Lakehouse Monitoring.
7. Add an effect-size guard to drift alerts (PSI over-reacted to tiny price-index changes).

---

## 3. Likely interview questions, with answers

**Q1. What was your best model and how good was it?**
The ensemble of MSTL-ETS and tuned global LightGBM: 7.04% WAPE in the 6-window backtest, bias -1.24%. SeasonalNaive
scored 15.06%, so the forecast value added is 53%. On the untouched 8-week holdout it scored 7.83% against 16.42%.

**Q2. Why did the ensemble beat each single model?**
The two models make different mistakes. MSTL is smooth and seasonal, and LightGBM reacts to recent levels and
drivers. Averaging cancels part of the errors. It beat MSTL in 6 of 6 windows and LightGBM in 4 of 6. It also had
the lowest window-to-window spread (std 0.39 pp), so it was the most stable.

**Q3. Your holdout was worse than the backtest. Is that a problem?**
7.83% vs 7.04% is an 11% relative increase, inside my 20% monitoring tolerance, so it was a WARN, not a FAIL. The
weekly trail explains it: the last three weeks got worse with bias down to -7%, because demand in April-May 2016 was
16% above the same weeks of 2015 and the model under-shot the growth. A higher holdout error is also expected
because model selection was done on the backtest.

**Q4. In the holdout, LightGBM alone beat the ensemble. Did you pick the wrong model?**
No. I picked on 6 windows (48 weeks), where the ensemble won. The holdout is 8 weeks. One window disagreeing is
normal noise. The retraining job did promote LightGBM based on the latest window, and I flag that as a weakness of
my policy: deciding on a single 0.25 pp difference has selection bias. I would add a minimum-improvement margin.

**Q5. Why is AutoETS so much worse than MSTL?**
statsforecast's ETS only supports seasonal periods up to 24, so with weekly data (period 52) AutoETS is
non-seasonal: 9.79% WAPE. MSTL first removes the 52-week season with STL, then fits ETS to the rest: 7.85%. The lesson
is that weekly seasonality needs a different tool.

**Q6. How did you handle ARIMA with a 52-week season?**
Seasonal AutoARIMA was too slow: I measured 34 s for 8 series, about 35 minutes across all windows. So I used
dynamic harmonic regression: ARIMA errors plus 4 pairs of Fourier terms for the yearly shape (8.48%), and an ARIMAX
version that adds promo price, SNAP and holiday regressors (8.10%). The regressors helped in 4 of 6 windows.

**Q7. How did you tune LightGBM, and how do you know you did not overfit?**
Optuna, 30 trials, minimising mean WAPE on backtest windows 1-4 only. The first trial was my default settings.
Tuning cut WAPE from 7.94% to 7.32% on those windows. On windows 5-6, which the tuner never saw, the improvement
held: 7.90% -> 7.10%. Optuna chose small trees (11 leaves, at least 84 samples per leaf) and an L1 loss, which suits
a WAPE objective.

**Q8. Which features mattered most?**
By gain: lag 1 (26%), 4-week rolling mean (21%), lag 4 (9%), department id (4%), lag 52 (4%), SNAP days (3%), week of
year (3%). So recent level dominates, then yearly seasonality and SNAP. The ablation confirms the exogenous block is
worth 0.72 pp.

**Q9. Where is the model weakest?**
By department: HOBBIES_2 at 16.0% WAPE. It is tiny (0.8% of volume) and noisy, so it matters little to total volume
but would matter for its own buyers. By store: CA_2 at 10.5% and -7.7% bias, because the store had a level jump in
2015 that lags take time to catch. By horizon: 8 weeks ahead is 8.5% vs 5.4% at 1 week.

**Q10. How do you measure and use bias?**
Bias = sum(forecast - actual) / sum(actual). Positive means over-forecast (excess stock), negative means
under-forecast (stock-outs). The champion is -1.2% overall. In the retraining rule a challenger cannot be promoted if
abs(bias) > 10%, even if its WAPE is better, and the monitor fails at abs(bias) > 10%.

**Q11. How good are your prediction intervals?**
Not good enough, and I report that. The nominal 80% interval covered 66.9% of actuals in backtest (LightGBM
conformal) and 66.1% on the holdout. The calibration set is small (3 windows x 8 weeks) and the errors were growing
over time. SARIMAX intervals over-cover (88%). The fix would be more calibration windows or quantile regression,
then re-checking coverage.

**Q12. How does your monitoring work, and what did it find?**
It runs four types of check when actuals arrive: data quality (schema, duplicates, negatives, missing weeks,
volume sanity), accuracy (WAPE vs 1.2x backtest), bias (+-10%), and drift (PSI and KS on sales level and price
features vs the last 52 training weeks). In the holdout: data quality PASS, accuracy WARN, bias PASS. Drift FAILED on
relative sales level (real ~10% growth) and on price. The price one was a false alarm: mean price was unchanged
(4.38 -> 4.38), but the price index simply moved less, and PSI with decile bins on a nearly constant ratio
over-reacts. I did not change the thresholds after seeing it. I would add an effect-size rule instead.

**Q13. Walk me through retraining and fallback.**
The retrain job first runs the data-quality gate. Then it trains every candidate on data before the latest 8 weeks,
scores them on those weeks, and calls the best one the challenger. It scores the current champion's forecast for the
same weeks. If the challenger has lower WAPE and abs(bias) <= 10%, it is refitted on all data, registered as
`@challenger`, and promoted to `@champion`. Otherwise the champion stays. If data quality fails, the pipeline throws,
or the model we would serve does not beat seasonal naive, we serve seasonal naive and log why. In the real run, tuned
LightGBM (7.58%) beat the ensemble (7.83%) and was promoted to version 2. I also showed the fallback live: injecting
negative sales made the gate fail and seasonal naive was served. All branches have unit tests.

**Q14. What does MLflow give you here?**
Every step is a run with params, metrics, plots and the config. The backtest has a parent run and a child run per
model, so models can be compared in the UI. The registry holds versioned models with aliases (`champion`,
`challenger`), so production always loads `models:/demand_forecaster@champion`. Rollback is just moving the alias
back. On Databricks the same code would register to Unity Catalog (`main.forecasting.demand_forecaster`).

**Q15. How would this transfer to Michelin tyre demand?**
The pipeline transfers directly: weekly aggregation, rolling-origin backtesting, global GBM plus statistical
ensemble, WAPE and bias with slices, the registry, monitoring and fallback. The drivers change. Instead of SNAP and
US holidays: season (winter tyres, monsoon), OEM production schedules vs replacement demand, vehicle parc and
sales, fuel prices, price changes vs competitors, and dealer promotions and stocking. Tyre demand per SKU is more
intermittent, so I would forecast at SKU-family x region and reconcile hierarchically. Supply constraints mean sales
under-state demand, so stock-out censoring matters even more.

---

## 4. Numbers to remember

| | |
|---|---|
| Series / weeks / rows | 70 / 277 / 19,390 (66.8M units) |
| Backtest | 6 windows x 8 weeks, step 8, expanding; holdout last 8 weeks |
| Champion backtest WAPE / bias | 7.04% / -1.24% |
| SeasonalNaive backtest WAPE / bias | 15.06% / -8.24% |
| FVA | 53% |
| Holdout champion vs SeasonalNaive | 7.83% vs 16.42% WAPE; bias -2.70% vs -14.11% |
| Tuning | 7.94% -> 7.32% (windows 1-4); 7.90% -> 7.10% (unseen windows 5-6) |
| Ablation | no exog +0.72 pp, no price +0.22 pp, no long lags +0.14 pp |
| Horizon | 5.35% (1 week) -> 8.51% (8 weeks) |
| Interval coverage (80% nominal) | 66.9% backtest, 66.1% holdout (LightGBM conformal) |
| Retrain | LightGBM 7.58% beat ensemble 7.83% on latest window -> promoted to v2 |
| EDA | trend +4.6%/yr; FOODS_3 = 49% of volume; SNAP corr 0.44 for FOODS; Christmas week -13% (FOODS) |
| Runtime | full pipeline about 5.5 minutes on a laptop; 39 tests |
