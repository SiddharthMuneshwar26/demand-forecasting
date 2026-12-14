"""Model factory: every model implements the same tiny interface.

``fit(train)``                -> self       train = [unique_id, ds, y, statics..., exog...]
``predict(h, future)``        -> DataFrame  future = [unique_id, ds, statics..., exog...] for the h weeks
Output columns: ``unique_id, ds, <name>`` and optionally ``<name>-lo-80, <name>-hi-80``.

This uniform interface lets the backtester, the registry (MLflow pyfunc) and the retraining logic treat
baselines, statistical models, Prophet, gradient boosting and ensembles identically.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from .features import add_fourier, make_mlforecast, to_categoricals

log = logging.getLogger(__name__)

STATIC_COLS = ["store_id", "state_id", "dept_id", "cat_id"]


class Forecaster:
    """Base class."""

    name: str = "base"
    has_intervals: bool = False

    def fit(self, train: pd.DataFrame) -> Forecaster:  # pragma: no cover - interface
        raise NotImplementedError

    def predict(self, h: int, future: pd.DataFrame, level: list[int] | None = None) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError


# --------------------------------------------------------------------------------------------------
# Statistical models (statsforecast)
# --------------------------------------------------------------------------------------------------
class StatsForecaster(Forecaster):
    """Wraps one statsforecast model. Optional Fourier terms and exogenous columns (ARIMAX)."""

    def __init__(
        self,
        name: str,
        model_fn: Callable[[], Any],
        freq: str,
        exog_cols: list[str] | None = None,
        fourier_k: int = 0,
        intervals: bool = True,
        n_jobs: int = 1,
    ) -> None:
        self.name = name
        self.model_fn = model_fn
        self.freq = freq
        self.exog_cols = exog_cols or []
        self.fourier_k = fourier_k
        self.has_intervals = intervals
        self.n_jobs = n_jobs
        self.sf: Any = None

    def _x(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[["unique_id", "ds", *([c for c in ["y"] if c in df.columns]), *self.exog_cols]].copy()
        if self.fourier_k:
            out = add_fourier(out, self.fourier_k)
        return out

    def fit(self, train: pd.DataFrame) -> StatsForecaster:
        from statsforecast import StatsForecast

        model = self.model_fn()
        model.alias = self.name
        self.sf = StatsForecast(models=[model], freq=self.freq, n_jobs=self.n_jobs)
        self.sf.fit(self._x(train))
        return self

    def predict(self, h: int, future: pd.DataFrame, level: list[int] | None = None) -> pd.DataFrame:
        X = self._x(future).drop(columns=["y"], errors="ignore") if (self.exog_cols or self.fourier_k) else None
        lv = level if (level and self.has_intervals) else None
        kw: dict[str, Any] = {"h": h, "level": lv} if lv else {"h": h}
        if X is not None:
            kw["X_df"] = X
        out = self.sf.predict(**kw)
        return out.reset_index() if "unique_id" not in out.columns else out


# --------------------------------------------------------------------------------------------------
# Prophet (one model per series, parallel across series)
# --------------------------------------------------------------------------------------------------
def _fit_predict_prophet(uid: str, tr: pd.DataFrame, fu: pd.DataFrame, regs: list[str], level: int, seed: int) -> pd.DataFrame:
    import logging as _lg

    _lg.getLogger("cmdstanpy").setLevel(_lg.WARNING)
    _lg.getLogger("prophet").setLevel(_lg.WARNING)
    from prophet import Prophet

    np.random.seed(seed)
    m = Prophet(
        yearly_seasonality=10,
        weekly_seasonality=False,
        daily_seasonality=False,
        interval_width=level / 100,
        uncertainty_samples=300,
    )
    for r in regs:
        m.add_regressor(r)
    m.fit(tr[["ds", "y", *regs]])
    p = m.predict(fu[["ds", *regs]])
    return pd.DataFrame(
        {"unique_id": uid, "ds": fu["ds"].to_numpy(), "yhat": p["yhat"].to_numpy(), "lo": p["yhat_lower"].to_numpy(), "hi": p["yhat_upper"].to_numpy()}
    )


class ProphetForecaster(Forecaster):
    """Prophet per series with yearly seasonality + M5 event/holiday flags, SNAP and promo price as regressors.

    Because Prophet's fit and predict are tied together per series here, ``fit`` only stores the data;
    the actual fitting happens in ``predict`` (parallel over series with joblib).
    """

    has_intervals = True

    def __init__(self, name: str = "Prophet", regressors: list[str] | None = None, n_jobs: int = 1, seed: int = 42) -> None:
        self.name = name
        self.regressors = regressors or []
        self.n_jobs = n_jobs
        self.seed = seed
        self.train: pd.DataFrame | None = None

    def fit(self, train: pd.DataFrame) -> ProphetForecaster:
        self.train = train[["unique_id", "ds", "y", *self.regressors]].copy()
        return self

    def predict(self, h: int, future: pd.DataFrame, level: list[int] | None = None) -> pd.DataFrame:
        from joblib import Parallel, delayed

        assert self.train is not None
        lv = (level or [80])[0]
        fut = future[["unique_id", "ds", *self.regressors]]
        jobs = [
            delayed(_fit_predict_prophet)(uid, g, fut[fut.unique_id == uid], self.regressors, lv, self.seed)
            for uid, g in self.train.groupby("unique_id")
        ]
        res = pd.concat(Parallel(n_jobs=self.n_jobs)(jobs), ignore_index=True)
        out = res.rename(columns={"yhat": self.name, "lo": f"{self.name}-lo-{lv}", "hi": f"{self.name}-hi-{lv}"})
        return out if level else out[["unique_id", "ds", self.name]]


# --------------------------------------------------------------------------------------------------
# Global gradient-boosting model (mlforecast)
# --------------------------------------------------------------------------------------------------
class MLForecaster(Forecaster):
    """One global LightGBM / XGBoost model across all series, recursive multi-step via mlforecast."""

    def __init__(
        self,
        name: str,
        estimator_fn: Callable[[], Any],
        freq: str,
        lags: list[int],
        rolling_windows: list[int],
        date_features: list[str],
        exog_cols: list[str],
        static_cols: list[str] | None = None,
        conformal_windows: int = 0,
        h: int = 8,
    ) -> None:
        self.name = name
        self.estimator_fn = estimator_fn
        self.freq = freq
        self.lags = lags
        self.rolling_windows = rolling_windows
        self.date_features = date_features
        self.exog_cols = exog_cols
        self.static_cols = STATIC_COLS if static_cols is None else static_cols
        self.conformal_windows = conformal_windows
        self.h = h
        self.has_intervals = conformal_windows > 0
        self.mlf: Any = None
        self.categories: dict[str, list[str]] = {}

    def _prep(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = ["unique_id", "ds", *([c for c in ["y"] if c in df.columns]), *self.static_cols, *self.exog_cols]
        return to_categoricals(df[cols], self.static_cols, self.categories or None)

    def fit(self, train: pd.DataFrame) -> MLForecaster:
        from mlforecast.utils import PredictionIntervals

        self.categories = {c: sorted(train[c].astype(str).unique()) for c in self.static_cols}
        self.mlf = make_mlforecast({self.name: self.estimator_fn()}, self.freq, self.lags, self.rolling_windows, self.date_features)
        pi = PredictionIntervals(n_windows=self.conformal_windows, h=self.h) if self.conformal_windows else None
        self.mlf.fit(self._prep(train), static_features=self.static_cols, prediction_intervals=pi)
        return self

    def predict(self, h: int, future: pd.DataFrame, level: list[int] | None = None) -> pd.DataFrame:
        X = self._prep(future).drop(columns=self.static_cols) if self.exog_cols else None
        lv = level if (level and self.has_intervals) else None
        out = self.mlf.predict(h=h, X_df=X, level=lv)
        return out

    def feature_importance(self) -> pd.Series:
        """Gain-based importance (share of total gain) for LightGBM; sklearn importances otherwise."""
        model = self.mlf.models_[self.name]
        names = self.mlf.ts.features_order_
        if hasattr(model, "booster_"):
            imp = model.booster_.feature_importance(importance_type="gain")
        else:
            imp = getattr(model, "feature_importances_", None)
        if imp is None:
            return pd.Series(dtype=float)
        s = pd.Series(imp, index=names, dtype=float)
        return (s / s.sum()).sort_values(ascending=False)


# --------------------------------------------------------------------------------------------------
# Ensemble
# --------------------------------------------------------------------------------------------------
class EnsembleForecaster(Forecaster):
    """Simple (equal-weight) average of member point forecasts."""

    def __init__(self, name: str, members: list[Forecaster]) -> None:
        self.name = name
        self.members = members

    def fit(self, train: pd.DataFrame) -> EnsembleForecaster:
        for m in self.members:
            m.fit(train)
        return self

    def predict(self, h: int, future: pd.DataFrame, level: list[int] | None = None) -> pd.DataFrame:
        """Returns the ensemble column plus every member's forecast (and member intervals if `level`)."""
        preds = None
        for m in self.members:
            p = m.predict(h, future, level=level if m.has_intervals else None)
            preds = p if preds is None else preds.merge(p, on=["unique_id", "ds"])
        assert preds is not None
        preds[self.name] = preds[[m.name for m in self.members]].mean(axis=1)
        return preds[["unique_id", "ds", self.name] + [c for c in preds.columns if c not in ("unique_id", "ds", self.name)]]


# --------------------------------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------------------------------
def lgbm_estimator(params: dict[str, Any], seed: int) -> Callable[[], Any]:
    def make() -> Any:
        import lightgbm as lgb

        return lgb.LGBMRegressor(**{**params, "random_state": seed, "n_jobs": 4, "verbosity": -1})

    return make


def xgb_estimator(params: dict[str, Any], seed: int) -> Callable[[], Any]:
    def make() -> Any:
        import xgboost as xgb

        return xgb.XGBRegressor(**{**params, "random_state": seed, "n_jobs": 4})

    return make


def build_model(name: str, cfg: dict[str, Any], params: dict[str, Any] | None = None, n_jobs: int = 1) -> Forecaster:
    """Create a fresh, unfitted forecaster by name."""
    from statsforecast.models import MSTL, AutoARIMA, AutoETS, Naive, SeasonalNaive, WindowAverage

    fc, ft = cfg["forecast"], cfg["features"]
    freq, m, h = cfg["data"]["freq"], fc["season_length"], fc["horizon"]
    seed = cfg["seed"]
    k = ft["fourier_k"]
    ml_common = dict(
        freq=freq, rolling_windows=ft["rolling_windows"], date_features=ft["date_features"], h=h, conformal_windows=cfg["models"]["conformal_windows"]
    )
    lgb_params = params or cfg["models"]["lgbm_params"]

    # Simple models run in-process: on Windows, spawning worker processes costs more than the fit itself.
    if name == "Naive":
        return StatsForecaster(name, Naive, freq, n_jobs=1)
    if name == "SeasonalNaive":
        return StatsForecaster(name, lambda: SeasonalNaive(season_length=m), freq, n_jobs=1)
    if name == "WindowAverage":
        return StatsForecaster(name, lambda: WindowAverage(window_size=8), freq, intervals=False, n_jobs=1)
    if name == "AutoETS":  # statsforecast caps ETS seasonality at 24 -> non-seasonal ETS for weekly data
        return StatsForecaster(name, lambda: AutoETS(season_length=1), freq, n_jobs=1)
    if name == "MSTL_ETS":  # STL removes the 52-week season, ETS forecasts the seasonally adjusted series
        return StatsForecaster(name, lambda: MSTL(season_length=m, trend_forecaster=AutoETS(model="ZZN")), freq, n_jobs=1)
    if name == "AutoARIMA_Fourier":  # dynamic harmonic regression: ARIMA errors + Fourier yearly season
        return StatsForecaster(name, lambda: AutoARIMA(season_length=1), freq, fourier_k=k, n_jobs=n_jobs)
    if name == "SARIMAX_Fourier_Exog":  # + price/promo, SNAP and holiday regressors (ARIMAX)
        return StatsForecaster(name, lambda: AutoARIMA(season_length=1), freq, exog_cols=ft["arima_exog"], fourier_k=k, n_jobs=n_jobs)
    if name == "Prophet":
        return ProphetForecaster(name, regressors=ft["arima_exog"] + ["superbowl_week"], n_jobs=n_jobs, seed=seed)
    if name == "LightGBM":
        return MLForecaster(name, lgbm_estimator(cfg["models"]["lgbm_params"], seed), lags=ft["lags"], exog_cols=ft["exog"], **ml_common)
    if name == "LightGBM_tuned":
        return MLForecaster(name, lgbm_estimator(lgb_params, seed), lags=ft["lags"], exog_cols=ft["exog"], **ml_common)
    if name == "LightGBM_tuned_noexog":  # ablation: no price/event/SNAP block
        return MLForecaster(name, lgbm_estimator(lgb_params, seed), lags=ft["lags"], exog_cols=[], **{**ml_common, "conformal_windows": 0})
    if name == "LightGBM_tuned_nolonglags":  # ablation: drop lags 26 and 52 (and the 26-week rolling window)
        short = [x for x in ft["lags"] if x < 26]
        return MLForecaster(
            name,
            lgbm_estimator(lgb_params, seed),
            lags=short,
            exog_cols=ft["exog"],
            **{**ml_common, "conformal_windows": 0, "rolling_windows": [w for w in ft["rolling_windows"] if w < 26]},
        )
    if name == "LightGBM_tuned_noprice":  # ablation: keep events/SNAP, drop the three price features
        no_price = [c for c in ft["exog"] if not c.startswith("price")]
        return MLForecaster(name, lgbm_estimator(lgb_params, seed), lags=ft["lags"], exog_cols=no_price, **{**ml_common, "conformal_windows": 0})
    if name == "XGBoost":
        return MLForecaster(name, xgb_estimator(cfg["models"]["xgb_params"], seed), lags=ft["lags"], exog_cols=ft["exog"], **ml_common)
    if name.startswith("Ensemble"):
        # "Ensemble" or "Ensemble:<stat model>+<ml model>"
        members = name.split(":", 1)[1].split("+") if ":" in name else ["MSTL_ETS", "LightGBM_tuned"]
        return EnsembleForecaster("Ensemble", [build_model(mm, cfg, params, n_jobs) for mm in members])
    raise ValueError(f"Unknown model {name!r}")
