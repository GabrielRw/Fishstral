"""Baseline forecasting models: Persistence, Seasonal Persistence, OLS, and XGBoost.

All models enforce strict causality at every prediction origin by slicing out
rows with time_utc greater than origin_utc (and unavailable rows when
available_at_utc is present) before computing features.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from src.forecast.interface import (
    BEHAVIOR_COVARIATES,
    SENSOR_COVARIATES,
    SERIES_KEY_COLUMNS,
    SINGLE_ORIGIN_COLUMNS,
    ForecastModel,
    SplitBoundaries,
    build_point_prediction_frame,
    build_regular_grid_context,
    causal_slice,
    compute_calendar_features,
    ensure_utc_series,
    ensure_utc_timestamp,
    horizon_hours_to_steps,
    hours_to_timedelta,
    infer_cadence_hours,
    mask_unobserved_oxygen,
    resolve_future_timestamps,
)


def _group_series_frames(df: pd.DataFrame) -> list[pd.DataFrame]:
    """Split a dataframe into sorted per probe dataframes."""
    if len(df) == 0:
        return []
    key_cols = [c for c in SERIES_KEY_COLUMNS if c in df.columns]
    if not key_cols:
        return [df.copy()]
    groups: list[pd.DataFrame] = []
    for _, grp in df.groupby(key_cols, sort=True, dropna=False):
        groups.append(grp.copy())
    return groups


def _compute_tabular_feature_frame(
    grid_df: pd.DataFrame,
    oxygen_lag_steps: Sequence[int],
    cov_lag_steps: Sequence[int],
    rolling_window_steps: Sequence[int],
    sensor_cols: Sequence[str],
    behavior_cols: Sequence[str],
    behavior_lag_shift: int,
    target_timestamps: pd.DatetimeIndex,
    origin_timestamps: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Build strictly causal tabular features on a regular UTC grid.

    Every feature at grid row t reads only index positions less than or equal
    to t, except known future calendar features computed from target_timestamps.
    Missing sonar values remain NaN so XGBoost handles them natively.
    """
    features: dict[str, np.ndarray] = {}
    o2 = pd.to_numeric(grid_df["oxygen_value"], errors="coerce").astype(float)

    for lag in oxygen_lag_steps:
        features[f"o2_lag_{lag}"] = o2.shift(lag).to_numpy(dtype=np.float64)

    for win in rolling_window_steps:
        rolled = o2.rolling(window=win, min_periods=1)
        features[f"o2_roll_mean_{win}"] = rolled.mean().to_numpy(dtype=np.float64)
        features[f"o2_roll_std_{win}"] = rolled.std(ddof=0).to_numpy(dtype=np.float64)

    if 0 in oxygen_lag_steps and 1 in oxygen_lag_steps:
        features["o2_diff_1"] = features["o2_lag_0"] - features["o2_lag_1"]
    for step in oxygen_lag_steps:
        if step > 1 and 0 in oxygen_lag_steps:
            features[f"o2_diff_{step}"] = features["o2_lag_0"] - features[f"o2_lag_{step}"]
            break

    for col in sensor_cols:
        if col in grid_df.columns:
            series = pd.to_numeric(grid_df[col], errors="coerce").astype(float)
        else:
            series = pd.Series(np.nan, index=grid_df.index, dtype=float)
        for lag in cov_lag_steps:
            features[f"{col}_lag_{lag}"] = series.shift(lag).to_numpy(dtype=np.float64)

    for col in behavior_cols:
        if col in grid_df.columns:
            series = pd.to_numeric(grid_df[col], errors="coerce").astype(float)
        else:
            series = pd.Series(np.nan, index=grid_df.index, dtype=float)
        for lag in cov_lag_steps:
            total_shift = lag + behavior_lag_shift
            features[f"{col}_lag_{lag}"] = series.shift(total_shift).to_numpy(dtype=np.float64)

    origin_cal = compute_calendar_features(origin_timestamps)
    for col in origin_cal.columns:
        features[f"origin_{col}"] = origin_cal[col].to_numpy(dtype=np.float64)

    target_cal = compute_calendar_features(target_timestamps)
    for col in target_cal.columns:
        features[f"target_{col}"] = target_cal[col].to_numpy(dtype=np.float64)

    return pd.DataFrame(features, index=grid_df.index, dtype=np.float64)


class PersistenceModel(ForecastModel):
    """Persistence baseline returning the latest observed oxygen at or before origin."""

    model_id = "P"
    uses_behavior = False

    def predict_at_origin(
        self,
        df_history: pd.DataFrame,
        origin_utc: Any,
        horizons: Sequence[float],
        future_timestamps: Sequence[Any] | None = None,
    ) -> pd.DataFrame:
        hist = mask_unobserved_oxygen(causal_slice(df_history, origin_utc))
        valid = hist["oxygen_value"].dropna()
        last_val = float(valid.iloc[-1]) if len(valid) > 0 else np.nan
        return build_point_prediction_frame(
            origin_utc=origin_utc,
            horizons=horizons,
            point_estimates=[last_val for _ in horizons],
            future_timestamps=future_timestamps,
        )


class SeasonalPersistenceModel(ForecastModel):
    """Seasonal persistence baseline using oxygen from target_utc minus 24 hours."""

    model_id = "S"
    uses_behavior = False

    def __init__(self, season_hours: float = 24.0) -> None:
        self.season_hours = float(season_hours)

    def predict_at_origin(
        self,
        df_history: pd.DataFrame,
        origin_utc: Any,
        horizons: Sequence[float],
        future_timestamps: Sequence[Any] | None = None,
    ) -> pd.DataFrame:
        origin_ts = ensure_utc_timestamp(origin_utc)
        hist = mask_unobserved_oxygen(causal_slice(df_history, origin_ts))
        target_map = resolve_future_timestamps(origin_ts, horizons, future_timestamps)

        if len(hist) > 0:
            lookup = pd.Series(
                hist["oxygen_value"].to_numpy(dtype=np.float64),
                index=ensure_utc_series(hist["time_utc"]),
            )
        else:
            lookup = pd.Series(dtype=np.float64)

        preds: list[float] = []
        season_delta = hours_to_timedelta(self.season_hours)
        for h in horizons:
            target_ts = target_map[float(h)]
            source_ts = target_ts - season_delta
            if source_ts > origin_ts:
                preds.append(np.nan)
            elif source_ts in lookup.index:
                val = float(lookup.loc[source_ts])
                preds.append(val if np.isfinite(val) else np.nan)
            else:
                preds.append(np.nan)

        return build_point_prediction_frame(
            origin_utc=origin_ts,
            horizons=horizons,
            point_estimates=preds,
            future_timestamps=future_timestamps,
        )


DEFAULT_OLS_LAGS_HOURS: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 6.0, 12.0, 24.0)


def _filter_non_empty_columns(df: pd.DataFrame, candidates: Sequence[str]) -> tuple[str, ...]:
    """Return candidate column names that contain at least one finite numeric value in df."""
    if len(df) == 0:
        return ()
    kept: list[str] = []
    for col in candidates:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            if np.isfinite(vals).any():
                kept.append(col)
    return tuple(kept)


def _latest_finite_value(values: np.ndarray) -> float:
    """Return the latest finite value in a 1D array, or NaN if none exist."""
    idx = np.flatnonzero(np.isfinite(values))
    if len(idx) == 0:
        return float("nan")
    return float(values[idx[-1]])


class DirectOLSModel(ForecastModel):
    """Direct multi horizon Ordinary Least Squares regression with causal oxygen lags.

    Uses causal oxygen lags [0, 1, 2, 3, 6, 12, 24] hours plus daily sin_hour and
    cos_hour computed at origin_utc, matching datum trout hypoxia benchmarks.
    Incomplete training rows are dropped strictly on the dev split with boundary
    embargo. At inference, if any lag value is missing while at least one earlier
    observed oxygen reading exists at or before origin_utc, missing lags are
    filled strictly causally with the latest observed oxygen reading from history
    at or before origin_utc (so missing lag differences default to zero rather
    than reverting to a stale dev mean). If no oxygen observation exists at or
    before origin_utc, the model returns NaN.
    """

    model_id = "OLS"
    uses_behavior = False

    def __init__(
        self,
        oxygen_lags_hours: Sequence[float] = DEFAULT_OLS_LAGS_HOURS,
    ) -> None:
        self.oxygen_lags_hours = tuple(float(x) for x in oxygen_lags_hours)
        self._cadence_h: float = 1.0
        self._cadence: pd.Timedelta = pd.Timedelta(hours=1)
        self._lag_steps: tuple[int, ...] = tuple(int(round(x)) for x in self.oxygen_lags_hours)
        self._max_lookback_steps: int = max(self._lag_steps) + 1 if self._lag_steps else 1
        self._betas: dict[float, np.ndarray | None] = {}
        self._fitted: bool = False

    def _configure_steps(self, cadence_h: float) -> None:
        self._cadence_h = float(cadence_h)
        self._cadence = hours_to_timedelta(self._cadence_h)
        steps = sorted({max(0, int(round(h / self._cadence_h))) for h in self.oxygen_lags_hours})
        self._lag_steps = tuple(steps)
        self._max_lookback_steps = (max(self._lag_steps) + 1) if self._lag_steps else 1

    def _regularize_o2(self, df: pd.DataFrame) -> pd.DataFrame:
        work = mask_unobserved_oxygen(df)
        work["time_utc"] = ensure_utc_series(work["time_utc"])
        work = work.sort_values("time_utc", kind="mergesort")
        work = work.drop_duplicates(subset=["time_utc"], keep="last")
        work = work.set_index("time_utc")
        grid = pd.date_range(
            start=work.index.min(),
            end=work.index.max(),
            freq=self._cadence,
            tz="UTC",
        )
        out = pd.DataFrame(index=grid)
        out["oxygen_value"] = (
            pd.to_numeric(work["oxygen_value"], errors="coerce").reindex(grid).astype(float)
        )
        return out

    def fit(
        self,
        df_dev: pd.DataFrame,
        df_val: pd.DataFrame,
        horizons: Sequence[float],
        cadence_h: float | None = None,
        boundaries: SplitBoundaries | None = None,
    ) -> None:
        """Fit direct OLS weights per horizon strictly on dev with boundary embargo."""
        inferred = infer_cadence_hours(df_dev if len(df_dev) > 1 else df_val)
        self._configure_steps(cadence_h if cadence_h is not None else inferred)

        if len(df_dev) == 0:
            self._betas = {float(h): None for h in horizons}
            self._fitted = True
            return

        if boundaries is not None:
            val_start = boundaries.val_start_utc
        elif len(df_val) > 0:
            val_start = pd.Timestamp(ensure_utc_series(df_val["time_utc"]).min())
        else:
            val_start = None

        series_list = [self._regularize_o2(g) for g in _group_series_frames(df_dev)]
        n_features = len(self._lag_steps) + 2
        self._betas = {}

        for h in horizons:
            h_f = float(h)
            step = horizon_hours_to_steps(h_f, self._cadence_h)
            target_delta = hours_to_timedelta(h_f)
            x_parts: list[np.ndarray] = []
            y_parts: list[np.ndarray] = []

            for reg_df in series_list:
                o2 = reg_df["oxygen_value"]
                origin_times = reg_df.index
                target_times = origin_times + target_delta
                cal = compute_calendar_features(origin_times)

                lag_cols = [o2.shift(lag).to_numpy(dtype=np.float64) for lag in self._lag_steps]
                feat_mat = np.column_stack(
                    [
                        *lag_cols,
                        cal["sin_hour"].to_numpy(dtype=np.float64),
                        cal["cos_hour"].to_numpy(dtype=np.float64),
                    ]
                )
                y = o2.shift(-step).to_numpy(dtype=np.float64)

                mask = np.isfinite(y) & np.all(np.isfinite(feat_mat), axis=1)
                if val_start is not None:
                    mask &= (origin_times < val_start) & (target_times < val_start)
                if mask.any():
                    x_parts.append(feat_mat[mask])
                    y_parts.append(y[mask])

            if not x_parts:
                self._betas[h_f] = None
                continue

            x_all = np.concatenate(x_parts, axis=0)
            y_all = np.concatenate(y_parts, axis=0)
            if len(x_all) < n_features + 1:
                self._betas[h_f] = None
                continue

            design = np.column_stack([np.ones(len(x_all), dtype=np.float64), x_all])
            beta, _, _, _ = np.linalg.lstsq(design, y_all, rcond=None)
            self._betas[h_f] = beta if np.all(np.isfinite(beta)) else None

        self._fitted = True

    def predict_at_origin(
        self,
        df_history: pd.DataFrame,
        origin_utc: Any,
        horizons: Sequence[float],
        future_timestamps: Sequence[Any] | None = None,
    ) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError(
                f"Model {self.model_id} must be fit before calling predict_at_origin"
            )

        origin_ts = ensure_utc_timestamp(origin_utc)
        hist = mask_unobserved_oxygen(causal_slice(df_history, origin_ts))
        _, aligned = build_regular_grid_context(
            df_hist=hist,
            origin_utc=origin_ts,
            context_length=self._max_lookback_steps,
            cadence=self._cadence,
            value_cols=["oxygen_value"],
        )

        o2_arr = aligned["oxygen_value"].to_numpy(dtype=np.float64)
        last_obs = _latest_finite_value(o2_arr)
        if not np.isfinite(last_obs):
            all_o2 = pd.to_numeric(hist["oxygen_value"], errors="coerce").to_numpy(dtype=np.float64)
            last_obs = _latest_finite_value(all_o2)

        if not np.isfinite(last_obs):
            return build_point_prediction_frame(
                origin_utc=origin_ts,
                horizons=horizons,
                point_estimates=[np.nan for _ in horizons],
                future_timestamps=future_timestamps,
            )

        lag_vals: list[float] = []
        n_grid = len(o2_arr)
        for lag in self._lag_steps:
            idx = n_grid - 1 - lag
            raw_val = o2_arr[idx] if 0 <= idx < n_grid else np.nan
            lag_vals.append(float(raw_val) if np.isfinite(raw_val) else last_obs)

        cal = compute_calendar_features(pd.DatetimeIndex([origin_ts]))
        design_row = np.asarray(
            [1.0, *lag_vals, float(cal["sin_hour"].iloc[0]), float(cal["cos_hour"].iloc[0])],
            dtype=np.float64,
        )

        preds: list[float] = []
        for h in horizons:
            beta = self._betas.get(float(h))
            if beta is None:
                preds.append(np.nan)
            else:
                val = float(np.dot(design_row, beta))
                preds.append(val if np.isfinite(val) else np.nan)

        return build_point_prediction_frame(
            origin_utc=origin_ts,
            horizons=horizons,
            point_estimates=preds,
            future_timestamps=future_timestamps,
        )


@dataclass
class XGBoostConfig:
    """Hyperparameters and lag layout shared identically across X, X+, and X+_lag1."""

    n_estimators: int = 400
    max_depth: int = 4
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: float = 5.0
    reg_alpha: float = 0.0
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 30
    random_state: int = 42
    n_jobs: int = 1
    oxygen_lags_hours: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 6.0, 12.0, 24.0, 48.0)
    covariate_lags_hours: tuple[float, ...] = (0.0, 1.0, 3.0, 6.0, 12.0, 24.0)
    rolling_windows_hours: tuple[float, ...] = (6.0, 24.0)
    extra_params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> XGBoostConfig:
        """Build configuration from a YAML dictionary."""
        if not data:
            return cls()
        known_fields = {
            "n_estimators",
            "max_depth",
            "learning_rate",
            "subsample",
            "colsample_bytree",
            "min_child_weight",
            "reg_alpha",
            "reg_lambda",
            "early_stopping_rounds",
            "random_state",
            "n_jobs",
            "oxygen_lags_hours",
            "covariate_lags_hours",
            "rolling_windows_hours",
        }
        kwargs: dict[str, Any] = {}
        extra: dict[str, Any] = {}
        for k, v in data.items():
            if k in known_fields:
                if k.endswith("_hours"):
                    kwargs[k] = tuple(float(x) for x in v)
                else:
                    kwargs[k] = v
            else:
                extra[k] = v
        kwargs["extra_params"] = extra
        return cls(**kwargs)


class XGBoostDirectModel(ForecastModel):
    """Direct multi horizon XGBoost regressor trained strictly on dev with val early stopping."""

    def __init__(
        self,
        model_id: str,
        sensor_covariates: Sequence[str] = SENSOR_COVARIATES,
        behavior_covariates: Sequence[str] = (),
        behavior_lag_shift: int = 0,
        config: XGBoostConfig | None = None,
        residual_target: bool = False,
    ) -> None:
        self.model_id = model_id
        self.sensor_covariates = tuple(sensor_covariates)
        self.behavior_covariates = tuple(behavior_covariates)
        self.uses_behavior = len(self.behavior_covariates) > 0
        self.behavior_lag_shift = int(behavior_lag_shift)
        self.residual_target = bool(residual_target)
        self.config = config if config is not None else XGBoostConfig()

        self._active_sensor_covariates: tuple[str, ...] = self.sensor_covariates
        self._active_behavior_covariates: tuple[str, ...] = self.behavior_covariates
        self._cadence_h: float = 1.0
        self._cadence: pd.Timedelta = pd.Timedelta(hours=1)
        self._oxygen_lag_steps: tuple[int, ...] = ()
        self._cov_lag_steps: tuple[int, ...] = ()
        self._rolling_steps: tuple[int, ...] = ()
        self._max_lookback_steps: int = 1
        self._models: dict[float, xgb.XGBRegressor | None] = {}
        self._feature_columns: dict[float, list[str]] = {}
        self._fitted: bool = False

    def _configure_steps(self, cadence_h: float) -> None:
        self._cadence_h = float(cadence_h)
        self._cadence = hours_to_timedelta(self._cadence_h)

        def to_step(hours: float) -> int:
            return int(round(float(hours) / self._cadence_h))

        o2_steps = sorted({max(0, to_step(h)) for h in self.config.oxygen_lags_hours})
        cov_steps = sorted({max(0, to_step(h)) for h in self.config.covariate_lags_hours})
        roll_steps = sorted({max(1, to_step(h)) for h in self.config.rolling_windows_hours})
        self._oxygen_lag_steps = tuple(o2_steps)
        self._cov_lag_steps = tuple(cov_steps)
        self._rolling_steps = tuple(roll_steps)

        max_o2 = max(self._oxygen_lag_steps) if self._oxygen_lag_steps else 0
        max_cov = (max(self._cov_lag_steps) if self._cov_lag_steps else 0) + self.behavior_lag_shift
        max_roll = max(self._rolling_steps) if self._rolling_steps else 1
        self._max_lookback_steps = max(max_o2, max_cov, max_roll) + 1

    def _regularize_series(self, df: pd.DataFrame) -> pd.DataFrame:
        """Align a single probe series onto its regular UTC grid without filling gaps."""
        work = mask_unobserved_oxygen(df)
        work["time_utc"] = ensure_utc_series(work["time_utc"])
        work = work.sort_values("time_utc", kind="mergesort")
        work = work.drop_duplicates(subset=["time_utc"], keep="last")
        work = work.set_index("time_utc")
        grid = pd.date_range(
            start=work.index.min(), end=work.index.max(), freq=self._cadence, tz="UTC"
        )
        cols = ["oxygen_value", *self._active_sensor_covariates, *self._active_behavior_covariates]
        out = pd.DataFrame(index=grid)
        for col in cols:
            if col in work.columns:
                out[col] = pd.to_numeric(work[col], errors="coerce").reindex(grid).astype(float)
            else:
                out[col] = np.nan
        return out

    def _build_split_matrix(
        self,
        series_list: list[pd.DataFrame],
        horizon_h: float,
        min_origin_utc: pd.Timestamp | None,
        max_origin_exclusive_utc: pd.Timestamp | None,
        max_target_exclusive_utc: pd.Timestamp | None,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Build causal feature matrix and observed targets for one horizon and split."""
        step = horizon_hours_to_steps(horizon_h, self._cadence_h)
        target_delta = hours_to_timedelta(float(horizon_h))
        x_parts: list[pd.DataFrame] = []
        y_parts: list[np.ndarray] = []

        for reg_df in series_list:
            origin_times = reg_df.index
            target_times = origin_times + target_delta
            feats = _compute_tabular_feature_frame(
                grid_df=reg_df,
                oxygen_lag_steps=self._oxygen_lag_steps,
                cov_lag_steps=self._cov_lag_steps,
                rolling_window_steps=self._rolling_steps,
                sensor_cols=self._active_sensor_covariates,
                behavior_cols=self._active_behavior_covariates,
                behavior_lag_shift=self.behavior_lag_shift,
                target_timestamps=target_times,
                origin_timestamps=origin_times,
            )
            y_future = reg_df["oxygen_value"].shift(-step).to_numpy(dtype=np.float64)
            if self.residual_target:
                y_origin = reg_df["oxygen_value"].to_numpy(dtype=np.float64)
                y = y_future - y_origin
                mask = np.isfinite(y_future) & np.isfinite(y_origin)
            else:
                y = y_future
                mask = np.isfinite(y_future)
            if min_origin_utc is not None:
                mask &= origin_times >= min_origin_utc
            if max_origin_exclusive_utc is not None:
                mask &= origin_times < max_origin_exclusive_utc
            if max_target_exclusive_utc is not None:
                mask &= target_times < max_target_exclusive_utc

            if mask.any():
                x_parts.append(feats.loc[mask].reset_index(drop=True))
                y_parts.append(y[mask])

        if not x_parts:
            return pd.DataFrame(), np.array([], dtype=np.float64)
        return pd.concat(x_parts, ignore_index=True), np.concatenate(y_parts)

    def fit(
        self,
        df_dev: pd.DataFrame,
        df_val: pd.DataFrame,
        horizons: Sequence[float],
        cadence_h: float | None = None,
        boundaries: SplitBoundaries | None = None,
    ) -> None:
        """Fit one XGBRegressor per horizon strictly on dev, early stopping on val."""
        inferred = infer_cadence_hours(df_dev if len(df_dev) > 1 else df_val)
        self._configure_steps(cadence_h if cadence_h is not None else inferred)

        # Filter out covariate columns that are entirely NaN on dev (for example salinity on trout).
        self._active_sensor_covariates = _filter_non_empty_columns(df_dev, self.sensor_covariates)
        self._active_behavior_covariates = _filter_non_empty_columns(
            df_dev, self.behavior_covariates
        )

        # Combine dev and val histories only (never test) so early val rows can look
        # back causally into dev observations without reading across test boundary.
        combined_parts = [part for part in (df_dev, df_val) if len(part) > 0]
        if not combined_parts:
            self._models = {float(h): None for h in horizons}
            self._fitted = True
            return

        combined = pd.concat(combined_parts, ignore_index=True)
        series_list = [self._regularize_series(g) for g in _group_series_frames(combined)]

        if boundaries is not None:
            val_start = boundaries.val_start_utc
            test_start = boundaries.test_start_utc
        else:
            dev_times = (
                ensure_utc_series(df_dev["time_utc"]) if len(df_dev) > 0 else pd.DatetimeIndex([])
            )
            val_times = (
                ensure_utc_series(df_val["time_utc"]) if len(df_val) > 0 else pd.DatetimeIndex([])
            )
            val_start = pd.Timestamp(val_times.min()) if len(val_times) > 0 else None
            test_start = (
                pd.Timestamp(val_times.max()) + self._cadence
                if len(val_times) > 0
                else (pd.Timestamp(dev_times.max()) + self._cadence if len(dev_times) > 0 else None)
            )

        self._models = {}
        self._feature_columns = {}

        for h in horizons:
            h_f = float(h)
            x_dev, y_dev = self._build_split_matrix(
                series_list=series_list,
                horizon_h=h_f,
                min_origin_utc=None,
                max_origin_exclusive_utc=val_start,
                max_target_exclusive_utc=val_start,
            )
            x_val, y_val = (
                self._build_split_matrix(
                    series_list=series_list,
                    horizon_h=h_f,
                    min_origin_utc=val_start,
                    max_origin_exclusive_utc=test_start,
                    max_target_exclusive_utc=test_start,
                )
                if val_start is not None
                else (pd.DataFrame(), np.array([], dtype=np.float64))
            )

            if len(x_dev) == 0:
                self._models[h_f] = None
                self._feature_columns[h_f] = []
                continue

            cols = list(x_dev.columns)
            self._feature_columns[h_f] = cols

            params: dict[str, Any] = {
                "n_estimators": int(self.config.n_estimators),
                "max_depth": int(self.config.max_depth),
                "learning_rate": float(self.config.learning_rate),
                "subsample": float(self.config.subsample),
                "colsample_bytree": float(self.config.colsample_bytree),
                "min_child_weight": float(self.config.min_child_weight),
                "reg_alpha": float(self.config.reg_alpha),
                "reg_lambda": float(self.config.reg_lambda),
                "random_state": int(self.config.random_state),
                "n_jobs": int(self.config.n_jobs),
                "tree_method": "hist",
                "objective": "reg:squarederror",
                "eval_metric": "mae",
            }
            params.update(self.config.extra_params)

            use_early_stop = len(x_val) > 0 and self.config.early_stopping_rounds > 0
            if use_early_stop:
                params["early_stopping_rounds"] = int(self.config.early_stopping_rounds)

            model = xgb.XGBRegressor(**params)
            if use_early_stop:
                model.fit(
                    x_dev[cols],
                    y_dev,
                    eval_set=[(x_val[cols], y_val)],
                    verbose=False,
                )
            else:
                model.fit(x_dev[cols], y_dev, verbose=False)

            self._models[h_f] = model

        self._fitted = True

    def predict_at_origin(
        self,
        df_history: pd.DataFrame,
        origin_utc: Any,
        horizons: Sequence[float],
        future_timestamps: Sequence[Any] | None = None,
    ) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError(
                f"Model {self.model_id} must be fit before calling predict_at_origin"
            )

        origin_ts = ensure_utc_timestamp(origin_utc)
        hist = mask_unobserved_oxygen(causal_slice(df_history, origin_ts))
        target_map = resolve_future_timestamps(origin_ts, horizons, future_timestamps)

        value_cols = [
            "oxygen_value",
            *self._active_sensor_covariates,
            *self._active_behavior_covariates,
        ]
        grid, aligned = build_regular_grid_context(
            df_hist=hist,
            origin_utc=origin_ts,
            context_length=self._max_lookback_steps,
            cadence=self._cadence,
            value_cols=value_cols,
        )
        y_origin = float(aligned["oxygen_value"].iloc[-1]) if len(aligned) > 0 else np.nan
        if not np.isfinite(y_origin):
            # Fall back strictly causally to the latest observed reading at or before origin_ts
            # (handles small gaps or delayed available_at_utc matching Persistence and AquaPatch).
            y_origin = _latest_finite_value(aligned["oxygen_value"].to_numpy(dtype=np.float64))
        if not np.isfinite(y_origin):
            all_o2 = pd.to_numeric(hist["oxygen_value"], errors="coerce").to_numpy(dtype=np.float64)
            y_origin = _latest_finite_value(all_o2)

        preds: list[float] = []
        for h in horizons:
            h_f = float(h)
            model = self._models.get(h_f)
            if model is None or (self.residual_target and not np.isfinite(y_origin)):
                preds.append(np.nan)
                continue
            target_ts = target_map[h_f]
            feats = _compute_tabular_feature_frame(
                grid_df=aligned,
                oxygen_lag_steps=self._oxygen_lag_steps,
                cov_lag_steps=self._cov_lag_steps,
                rolling_window_steps=self._rolling_steps,
                sensor_cols=self._active_sensor_covariates,
                behavior_cols=self._active_behavior_covariates,
                behavior_lag_shift=self.behavior_lag_shift,
                target_timestamps=pd.DatetimeIndex([target_ts] * len(grid)),
                origin_timestamps=pd.DatetimeIndex([origin_ts] * len(grid)),
            )
            row = feats.iloc[[-1]][self._feature_columns[h_f]]
            raw_pred = float(model.predict(row)[0])
            pred = (y_origin + raw_pred) if self.residual_target else raw_pred
            preds.append(pred if np.isfinite(pred) else np.nan)

        return build_point_prediction_frame(
            origin_utc=origin_ts,
            horizons=horizons,
            point_estimates=preds,
            future_timestamps=future_timestamps,
        )

    def predict_origins(
        self,
        df_series: pd.DataFrame,
        origins: Iterable[Any],
        horizons: Sequence[float],
    ) -> pd.DataFrame:
        """Vectorized causal batch prediction when availability matches observation time."""
        if not self._fitted:
            raise RuntimeError(f"Model {self.model_id} must be fit before calling predict_origins")

        origin_list = [ensure_utc_timestamp(o) for o in origins]
        if not origin_list:
            return pd.DataFrame(columns=["origin_utc", *SINGLE_ORIGIN_COLUMNS])

        # Fall back to strict per origin slicing if any row has delayed availability.
        has_delayed = False
        if "available_at_utc" in df_series.columns and len(df_series) > 0:
            t_idx = ensure_utc_series(df_series["time_utc"])
            a_idx = ensure_utc_series(df_series["available_at_utc"])
            has_delayed = bool((a_idx.notna() & (a_idx > t_idx)).any())
        if has_delayed:
            return super().predict_origins(df_series, origin_list, horizons)

        reg_df = self._regularize_series(df_series)
        origin_index = pd.DatetimeIndex(origin_list)

        out_frames: list[pd.DataFrame] = []
        for h in horizons:
            h_f = float(h)
            target_delta = hours_to_timedelta(h_f)
            target_index = origin_index + target_delta
            model = self._models.get(h_f)

            if model is None:
                vals = np.full(len(origin_index), np.nan, dtype=np.float64)
            else:
                feats = _compute_tabular_feature_frame(
                    grid_df=reg_df,
                    oxygen_lag_steps=self._oxygen_lag_steps,
                    cov_lag_steps=self._cov_lag_steps,
                    rolling_window_steps=self._rolling_steps,
                    sensor_cols=self._active_sensor_covariates,
                    behavior_cols=self._active_behavior_covariates,
                    behavior_lag_shift=self.behavior_lag_shift,
                    target_timestamps=reg_df.index + target_delta,
                    origin_timestamps=reg_df.index,
                )
                cols = self._feature_columns[h_f]
                aligned_feats = feats.reindex(origin_index)[cols]
                raw_preds = model.predict(aligned_feats).astype(np.float64)
                if self.residual_target:
                    y_origin = (
                        reg_df["oxygen_value"]
                        .ffill()
                        .reindex(origin_index)
                        .to_numpy(dtype=np.float64)
                    )
                    raw_preds = y_origin + raw_preds
                vals = np.where(np.isfinite(raw_preds), raw_preds, np.nan).astype(np.float64)

            part = pd.DataFrame(
                {
                    "origin_utc": origin_index,
                    "horizon_h": h_f,
                    "target_utc": target_index,
                    "point_estimate": vals,
                    "q05": np.nan,
                    "q10": np.nan,
                    "q25": np.nan,
                    "q50": vals,
                    "q75": np.nan,
                    "q90": np.nan,
                    "q95": np.nan,
                }
            )
            out_frames.append(part)

        combined = pd.concat(out_frames, ignore_index=True)
        combined = combined.sort_values(["origin_utc", "horizon_h"], kind="mergesort").reset_index(
            drop=True
        )
        return combined


def build_baseline_model(
    model_id: str,
    xgb_config: XGBoostConfig | dict[str, Any] | None = None,
    sensor_covariates: Sequence[str] = SENSOR_COVARIATES,
    behavior_covariates: Sequence[str] = BEHAVIOR_COVARIATES,
    ols_lags_hours: Sequence[float] | None = None,
) -> ForecastModel:
    """Factory creating baseline models by canonical identifier."""
    cfg = (
        xgb_config
        if isinstance(xgb_config, XGBoostConfig)
        else XGBoostConfig.from_dict(xgb_config or {})
    )
    if model_id == "P":
        return PersistenceModel()
    if model_id == "S":
        return SeasonalPersistenceModel(season_hours=24.0)
    if model_id == "OLS":
        if ols_lags_hours is not None:
            return DirectOLSModel(oxygen_lags_hours=ols_lags_hours)
        return DirectOLSModel()
    if model_id == "X":
        return XGBoostDirectModel(
            model_id="X",
            sensor_covariates=sensor_covariates,
            behavior_covariates=(),
            behavior_lag_shift=0,
            config=cfg,
            residual_target=False,
        )
    if model_id == "X_res":
        return XGBoostDirectModel(
            model_id="X_res",
            sensor_covariates=sensor_covariates,
            behavior_covariates=(),
            behavior_lag_shift=0,
            config=cfg,
            residual_target=True,
        )
    if model_id == "X+":
        return XGBoostDirectModel(
            model_id="X+",
            sensor_covariates=sensor_covariates,
            behavior_covariates=behavior_covariates,
            behavior_lag_shift=0,
            config=cfg,
            residual_target=False,
        )
    if model_id == "X+_lag1":
        return XGBoostDirectModel(
            model_id="X+_lag1",
            sensor_covariates=sensor_covariates,
            behavior_covariates=behavior_covariates,
            behavior_lag_shift=1,
            config=cfg,
            residual_target=False,
        )
    if model_id == "X+_res":
        return XGBoostDirectModel(
            model_id="X+_res",
            sensor_covariates=sensor_covariates,
            behavior_covariates=behavior_covariates,
            behavior_lag_shift=0,
            config=cfg,
            residual_target=True,
        )
    raise ValueError(f"Unknown baseline model_id: {model_id}")
