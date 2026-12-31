"""Timestral zero shot probabilistic forecasting wrappers.

Wraps mistralai/Timestral-5M and mistralai/Timestral-28M via TimestralForecaster
with strict per origin causal slicing, explicit NaN preservation for missing
covariates, automatic skipping of completely missing covariate channels, and
batched CPU inference.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from timestral import Forecast, TimestralForecaster

from src.forecast.interface import (
    BEHAVIOR_COVARIATES,
    CALENDAR_FEATURES,
    QUANTILE_COLUMNS,
    QUANTILE_LEVELS,
    SENSOR_COVARIATES,
    SINGLE_ORIGIN_COLUMNS,
    ForecastModel,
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

TIMESTRAL_5M_REPO = "mistralai/Timestral-5M"
TIMESTRAL_5M_REVISION = "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f"
TIMESTRAL_28M_REPO = "mistralai/Timestral-28M"
TIMESTRAL_28M_REVISION = "49b26409ac87b5935539a5d8ffe7f397b720db47"

DEFAULT_MODEL_REPO = TIMESTRAL_5M_REPO
DEFAULT_MODEL_REVISION = TIMESTRAL_5M_REVISION

TIMESTRAL_MODEL_SPECS: dict[str, dict[str, str]] = {
    "T0": {"variant": "T0", "model_repo": TIMESTRAL_5M_REPO, "revision": TIMESTRAL_5M_REVISION},
    "T1": {"variant": "T1", "model_repo": TIMESTRAL_5M_REPO, "revision": TIMESTRAL_5M_REVISION},
    "T2": {"variant": "T2", "model_repo": TIMESTRAL_5M_REPO, "revision": TIMESTRAL_5M_REVISION},
    "T2_lag1": {
        "variant": "T2_lag1",
        "model_repo": TIMESTRAL_5M_REPO,
        "revision": TIMESTRAL_5M_REVISION,
    },
    "T0_28M": {
        "variant": "T0",
        "model_repo": TIMESTRAL_28M_REPO,
        "revision": TIMESTRAL_28M_REVISION,
    },
    "T1_28M": {
        "variant": "T1",
        "model_repo": TIMESTRAL_28M_REPO,
        "revision": TIMESTRAL_28M_REVISION,
    },
    "T2_28M": {
        "variant": "T2",
        "model_repo": TIMESTRAL_28M_REPO,
        "revision": TIMESTRAL_28M_REVISION,
    },
}


@dataclass(frozen=True)
class TimestralSettings:
    """Configuration controlling checkpoint loading and inference behavior."""

    model_repo: str = DEFAULT_MODEL_REPO
    revision: str | None = DEFAULT_MODEL_REVISION
    device: str = "cpu"
    context_window: int = 512
    batch_size: int = 16
    symmetric_averaging: bool = True
    clip_nonnegative: bool = True
    local_files_only: bool = False
    seed: int = 42

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any] | None,
        default_repo: str = DEFAULT_MODEL_REPO,
        default_revision: str | None = DEFAULT_MODEL_REVISION,
    ) -> TimestralSettings:
        """Build settings from a YAML dictionary."""
        if not data:
            return cls(model_repo=default_repo, revision=default_revision)
        return cls(
            model_repo=str(data.get("model_repo", default_repo)),
            revision=data.get("revision", default_revision),
            device=str(data.get("device", "cpu")),
            context_window=int(data.get("context_window", 512)),
            batch_size=int(data.get("batch_size", 16)),
            symmetric_averaging=bool(data.get("symmetric_averaging", True)),
            clip_nonnegative=bool(data.get("clip_nonnegative", True)),
            local_files_only=bool(data.get("local_files_only", False)),
            seed=int(data.get("seed", 42)),
        )


def resolve_timestral_settings(
    model_id: str,
    config: dict[str, Any] | None = None,
) -> TimestralSettings:
    """Resolve pinned TimestralSettings for a specific Timestral model ID."""
    if model_id not in TIMESTRAL_MODEL_SPECS:
        raise ValueError(f"Unknown Timestral model_id: {model_id}")
    spec = TIMESTRAL_MODEL_SPECS[model_id]
    cfg = config or {}
    base_raw = dict(cfg.get("timestral", {}) or {})
    if model_id.endswith("_28M"):
        merged = dict(base_raw)
        override_28m = cfg.get("timestral_28m", {}) or {}
        merged.update(override_28m)
        per_model = (base_raw.get("models") or {}).get(model_id)
        if isinstance(per_model, dict):
            merged.update(per_model)
        merged.setdefault("model_repo", spec["model_repo"])
        merged.setdefault("revision", spec["revision"])
        if "model_repo" not in override_28m and not (
            isinstance(per_model, dict) and "model_repo" in per_model
        ):
            merged["model_repo"] = spec["model_repo"]
        if "revision" not in override_28m and not (
            isinstance(per_model, dict) and "revision" in per_model
        ):
            merged["revision"] = spec["revision"]
        return TimestralSettings.from_dict(
            merged,
            default_repo=spec["model_repo"],
            default_revision=spec["revision"],
        )

    merged = dict(base_raw)
    per_model = (base_raw.get("models") or {}).get(model_id)
    if isinstance(per_model, dict):
        merged.update(per_model)
    return TimestralSettings.from_dict(
        merged,
        default_repo=spec["model_repo"],
        default_revision=spec["revision"],
    )


def load_timestral_forecaster(settings: TimestralSettings) -> TimestralForecaster:
    """Load and cache a TimestralForecaster instance with pinned revision."""
    torch.manual_seed(int(settings.seed))
    forecaster = TimestralForecaster.from_pretrained(
        settings.model_repo,
        device=settings.device,
        max_context=settings.context_window,
        revision=settings.revision,
        local_files_only=settings.local_files_only,
    )
    return forecaster


def _extract_quantile_dict(forecast: Forecast, batch_idx: int, step_idx: int) -> dict[str, float]:
    """Extract canonical median and quantile levels for one batch element and step."""
    median_val = float(forecast.median[batch_idx, 0, step_idx].item())
    out: dict[str, float] = {
        "point_estimate": median_val if np.isfinite(median_val) else np.nan,
    }
    for col, level in zip(QUANTILE_COLUMNS, QUANTILE_LEVELS, strict=True):
        if level == 0.50:
            q_val = median_val
        else:
            q_val = float(forecast.quantile(level)[batch_idx, 0, step_idx].item())
        out[col] = q_val if np.isfinite(q_val) else np.nan
    return out


class TimestralVariantModel(ForecastModel):
    """Strictly causal wrapper for T0, T1, T2, and T2_lag1 model variants."""

    def __init__(
        self,
        model_id: str,
        forecaster: TimestralForecaster,
        settings: TimestralSettings,
        past_covariates: Sequence[str] = (),
        use_known_calendar: bool = False,
        behavior_covariates: Sequence[str] = (),
        behavior_lag_shift: int = 0,
        cadence_h: float | None = None,
    ) -> None:
        self.model_id = model_id
        self.forecaster = forecaster
        self.settings = settings
        self.past_covariates = tuple(past_covariates)
        self.behavior_covariates = tuple(behavior_covariates)
        self.use_known_calendar = bool(use_known_calendar)
        self.uses_behavior = len(self.behavior_covariates) > 0
        self.behavior_lag_shift = int(behavior_lag_shift)
        self._cadence_h: float | None = float(cadence_h) if cadence_h is not None else None

        if self.past_covariates and not self.forecaster.supports_covariates:
            raise ValueError(f"Checkpoint {settings.model_repo} does not support past covariates")
        if self.use_known_calendar and not self.forecaster.supports_known_covariates:
            raise ValueError(
                f"Checkpoint {settings.model_repo} does not support known future covariates"
            )

    def _resolve_cadence(self, df: pd.DataFrame) -> pd.Timedelta:
        if self._cadence_h is not None:
            return hours_to_timedelta(self._cadence_h)
        return hours_to_timedelta(infer_cadence_hours(df))

    def _prepare_single_origin_tensors(
        self,
        df_history: pd.DataFrame,
        origin_ts: pd.Timestamp,
        max_steps: int,
        cadence: pd.Timedelta,
        context_length: int,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, bool]:
        """Build strictly causal numpy arrays for one prediction origin.

        Returns (context [1, T], past_cov [C_past, T] or None,
        known_cov [C_known, T + H] or None, has_any_observed_oxygen).
        """
        hist = mask_unobserved_oxygen(causal_slice(df_history, origin_ts))
        value_cols = ["oxygen_value", *self.past_covariates]
        grid, aligned = build_regular_grid_context(
            df_hist=hist,
            origin_utc=origin_ts,
            context_length=context_length,
            cadence=cadence,
            value_cols=value_cols,
            shift_cols=self.behavior_covariates,
            shift_steps=self.behavior_lag_shift,
        )

        ctx = aligned["oxygen_value"].to_numpy(dtype=np.float32)[None, :]
        has_obs = bool(np.isfinite(ctx).any())

        past_arr: np.ndarray | None = None
        if self.past_covariates:
            past_arr = np.stack(
                [aligned[col].to_numpy(dtype=np.float32) for col in self.past_covariates],
                axis=0,
            )

        known_arr: np.ndarray | None = None
        if self.use_known_calendar:
            future_grid = pd.date_range(
                start=origin_ts + cadence,
                periods=max_steps,
                freq=cadence,
                tz="UTC",
            )
            full_grid = grid.append(future_grid)
            cal_df = compute_calendar_features(full_grid)
            known_arr = np.stack(
                [cal_df[col].to_numpy(dtype=np.float32) for col in CALENDAR_FEATURES],
                axis=0,
            )

        return ctx, past_arr, known_arr, has_obs

    def _run_batch(
        self,
        contexts: list[np.ndarray],
        past_list: list[np.ndarray | None],
        known_list: list[np.ndarray | None],
        prediction_length: int,
    ) -> Forecast:
        """Invoke TimestralForecaster.forecast on one aligned batch.

        For single origin calls, completely missing (all NaN) past covariate
        channels are dropped strictly from that origin's causal history.
        """
        ctx_batch = np.stack(contexts, axis=0)
        past_batch: np.ndarray | None = None
        if self.past_covariates:
            past_arrays = [arr for arr in past_list if arr is not None]
            stacked = np.stack(past_arrays, axis=0)
            valid_channels = [
                c for c in range(stacked.shape[1]) if np.isfinite(stacked[:, c, :]).any()
            ]
            if len(valid_channels) == 0:
                past_batch = None
            elif len(valid_channels) < stacked.shape[1]:
                past_batch = stacked[:, valid_channels, :]
            else:
                past_batch = stacked
        known_batch = (
            np.stack([arr for arr in known_list if arr is not None], axis=0)
            if self.use_known_calendar
            else None
        )

        torch.manual_seed(int(self.settings.seed))
        return self.forecaster.forecast(
            context=ctx_batch,
            prediction_length=prediction_length,
            past_covariates=past_batch,
            known_covariates=known_batch,
            symmetric_averaging=self.settings.symmetric_averaging,
            clip_nonnegative=self.settings.clip_nonnegative,
        )

    def _effective_context_length(
        self, df_history: pd.DataFrame, origin_ts: pd.Timestamp, cadence: pd.Timedelta
    ) -> int:
        """Choose context length capped by settings.context_window and available past span."""
        if len(df_history) == 0:
            return min(self.settings.context_window, self.forecaster.patch_size)
        hist_times = ensure_utc_series(df_history["time_utc"])
        past_times = hist_times[hist_times <= origin_ts]
        if len(past_times) == 0:
            return min(self.settings.context_window, self.forecaster.patch_size)
        span_steps = (
            int(round((origin_ts - past_times.min()).total_seconds() / cadence.total_seconds())) + 1
        )
        return max(1, min(self.settings.context_window, span_steps))

    def predict_at_origin(
        self,
        df_history: pd.DataFrame,
        origin_utc: Any,
        horizons: Sequence[float],
        future_timestamps: Sequence[Any] | None = None,
    ) -> pd.DataFrame:
        origin_ts = ensure_utc_timestamp(origin_utc)
        cadence = self._resolve_cadence(df_history)
        cadence_h = float(cadence.total_seconds() / 3600.0)
        target_map = resolve_future_timestamps(origin_ts, horizons, future_timestamps)
        step_map = {float(h): horizon_hours_to_steps(float(h), cadence_h) for h in horizons}
        max_steps = max(step_map.values())

        ctx_len = self._effective_context_length(df_history, origin_ts, cadence)
        ctx, past_arr, known_arr, has_obs = self._prepare_single_origin_tensors(
            df_history=df_history,
            origin_ts=origin_ts,
            max_steps=max_steps,
            cadence=cadence,
            context_length=ctx_len,
        )

        rows: list[dict[str, Any]] = []
        if not has_obs:
            for h in horizons:
                h_f = float(h)
                rows.append(
                    {
                        "horizon_h": h_f,
                        "target_utc": target_map[h_f],
                        "point_estimate": np.nan,
                        "q05": np.nan,
                        "q10": np.nan,
                        "q25": np.nan,
                        "q50": np.nan,
                        "q75": np.nan,
                        "q90": np.nan,
                        "q95": np.nan,
                    }
                )
            return pd.DataFrame(rows, columns=list(SINGLE_ORIGIN_COLUMNS))

        forecast = self._run_batch(
            contexts=[ctx],
            past_list=[past_arr] if past_arr is not None else [],
            known_list=[known_arr] if known_arr is not None else [],
            prediction_length=max_steps,
        )

        for h in horizons:
            h_f = float(h)
            step_idx = step_map[h_f] - 1
            q_vals = _extract_quantile_dict(forecast, batch_idx=0, step_idx=step_idx)
            rows.append(
                {
                    "horizon_h": h_f,
                    "target_utc": target_map[h_f],
                    **q_vals,
                }
            )
        return pd.DataFrame(rows, columns=list(SINGLE_ORIGIN_COLUMNS))

    def predict_origins(
        self,
        df_series: pd.DataFrame,
        origins: Iterable[Any],
        horizons: Sequence[float],
    ) -> pd.DataFrame:
        """Batch origins for fast CPU inference while enforcing strict causal slicing per origin."""
        origin_list = [ensure_utc_timestamp(o) for o in origins]
        if not origin_list:
            return pd.DataFrame(columns=["origin_utc", *SINGLE_ORIGIN_COLUMNS])

        cadence = self._resolve_cadence(df_series)
        cadence_h = float(cadence.total_seconds() / 3600.0)
        step_map = {float(h): horizon_hours_to_steps(float(h), cadence_h) for h in horizons}
        max_steps = max(step_map.values())

        # Fixed window length enables uniform tensor batching across origins.
        batch_ctx_len = int(self.settings.context_window)
        batch_size = max(1, int(self.settings.batch_size))

        all_rows: list[dict[str, Any]] = []
        for start in range(0, len(origin_list), batch_size):
            chunk_origins = origin_list[start : start + batch_size]
            valid_origins: list[pd.Timestamp] = []
            contexts: list[np.ndarray] = []
            past_list: list[np.ndarray | None] = []
            known_list: list[np.ndarray | None] = []

            for origin_ts in chunk_origins:
                ctx, past_arr, known_arr, has_obs = self._prepare_single_origin_tensors(
                    df_history=df_series,
                    origin_ts=origin_ts,
                    max_steps=max_steps,
                    cadence=cadence,
                    context_length=batch_ctx_len,
                )
                if not has_obs:
                    for h in horizons:
                        h_f = float(h)
                        all_rows.append(
                            {
                                "origin_utc": origin_ts,
                                "horizon_h": h_f,
                                "target_utc": origin_ts + hours_to_timedelta(h_f),
                                "point_estimate": np.nan,
                                "q05": np.nan,
                                "q10": np.nan,
                                "q25": np.nan,
                                "q50": np.nan,
                                "q75": np.nan,
                                "q90": np.nan,
                                "q95": np.nan,
                            }
                        )
                    continue
                valid_origins.append(origin_ts)
                contexts.append(ctx)
                if self.past_covariates:
                    past_list.append(past_arr)
                if self.use_known_calendar:
                    known_list.append(known_arr)

            if not valid_origins:
                continue

            forecast = self._run_batch(
                contexts=contexts,
                past_list=past_list,
                known_list=known_list,
                prediction_length=max_steps,
            )

            for b_idx, origin_ts in enumerate(valid_origins):
                for h in horizons:
                    h_f = float(h)
                    step_idx = step_map[h_f] - 1
                    q_vals = _extract_quantile_dict(forecast, batch_idx=b_idx, step_idx=step_idx)
                    all_rows.append(
                        {
                            "origin_utc": origin_ts,
                            "horizon_h": h_f,
                            "target_utc": origin_ts + hours_to_timedelta(h_f),
                            **q_vals,
                        }
                    )

        df_out = pd.DataFrame(all_rows, columns=["origin_utc", *SINGLE_ORIGIN_COLUMNS])
        df_out = df_out.sort_values(["origin_utc", "horizon_h"], kind="mergesort").reset_index(
            drop=True
        )
        return df_out


def build_timestral_model(
    model_id: str,
    forecaster: TimestralForecaster,
    settings: TimestralSettings,
    sensor_covariates: Sequence[str] = SENSOR_COVARIATES,
    behavior_covariates: Sequence[str] = BEHAVIOR_COVARIATES,
    cadence_h: float | None = None,
) -> TimestralVariantModel:
    """Factory creating Timestral 5M and 28M variants by canonical identifier."""
    if model_id not in TIMESTRAL_MODEL_SPECS:
        raise ValueError(f"Unknown Timestral model_id: {model_id}")
    variant = TIMESTRAL_MODEL_SPECS[model_id]["variant"]
    if variant == "T0":
        return TimestralVariantModel(
            model_id=model_id,
            forecaster=forecaster,
            settings=settings,
            past_covariates=(),
            use_known_calendar=False,
            behavior_covariates=(),
            behavior_lag_shift=0,
            cadence_h=cadence_h,
        )
    if variant == "T1":
        return TimestralVariantModel(
            model_id=model_id,
            forecaster=forecaster,
            settings=settings,
            past_covariates=tuple(sensor_covariates),
            use_known_calendar=True,
            behavior_covariates=(),
            behavior_lag_shift=0,
            cadence_h=cadence_h,
        )
    if variant == "T2":
        return TimestralVariantModel(
            model_id=model_id,
            forecaster=forecaster,
            settings=settings,
            past_covariates=(*sensor_covariates, *behavior_covariates),
            use_known_calendar=True,
            behavior_covariates=tuple(behavior_covariates),
            behavior_lag_shift=0,
            cadence_h=cadence_h,
        )
    if variant == "T2_lag1":
        return TimestralVariantModel(
            model_id=model_id,
            forecaster=forecaster,
            settings=settings,
            past_covariates=(*sensor_covariates, *behavior_covariates),
            use_known_calendar=True,
            behavior_covariates=tuple(behavior_covariates),
            behavior_lag_shift=1,
            cadence_h=cadence_h,
        )
    raise ValueError(f"Unknown Timestral model_id: {model_id}")
