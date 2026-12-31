"""Shared interfaces, schemas, calendar features, and causal slicing helpers.

All forecasting models must operate under strict causality: predictions made
at origin_utc may only read observations with time_utc at or before origin_utc
(and available_at_utc at or before origin_utc when present).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

INPUT_REQUIRED_COLUMNS: tuple[str, ...] = (
    "site_id",
    "cage_id",
    "probe_id",
    "probe_depth_m",
    "time_utc",
    "available_at_utc",
    "oxygen_value",
    "oxygen_unit",
    "oxygen_observed",
    "temperature_c",
    "salinity",
    "school_depth_m",
    "depth_spread_m",
    "upper_share",
    "sonar_coverage",
    "quality_flags",
    "n_oxygen_samples",
    "n_sonar_samples",
)

INPUT_OPTIONAL_COLUMNS: tuple[str, ...] = (
    "oxygen_reconstructed",
    "is_synthetic",
    "oxygen_available_at_utc",
    "sonar_available_at_utc",
)

PREDICTION_COLUMNS: tuple[str, ...] = (
    "site_id",
    "cage_id",
    "probe_id",
    "origin_utc",
    "target_utc",
    "horizon_h",
    "model_id",
    "observed_oxygen",
    "oxygen_unit",
    "point_estimate",
    "q05",
    "q10",
    "q25",
    "q50",
    "q75",
    "q90",
    "q95",
    "has_paired_sonar",
    "split",
)

SINGLE_ORIGIN_COLUMNS: tuple[str, ...] = (
    "horizon_h",
    "target_utc",
    "point_estimate",
    "q05",
    "q10",
    "q25",
    "q50",
    "q75",
    "q90",
    "q95",
)

QUANTILE_LEVELS: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
QUANTILE_COLUMNS: tuple[str, ...] = ("q05", "q10", "q25", "q50", "q75", "q90", "q95")

SENSOR_COVARIATES: tuple[str, ...] = ("temperature_c", "salinity")
BEHAVIOR_COVARIATES: tuple[str, ...] = (
    "school_depth_m",
    "depth_spread_m",
    "upper_share",
    "sonar_coverage",
)
CALENDAR_FEATURES: tuple[str, ...] = ("sin_hour", "cos_hour", "sin_doy", "cos_doy")

DEFAULT_HORIZONS: tuple[int, ...] = (1, 3, 6, 12, 24)
MODEL_IDS: tuple[str, ...] = (
    "P",
    "S",
    "OLS",
    "X",
    "X_res",
    "X+",
    "X+_lag1",
    "X+_res",
    "AquaPatch",
    "T0",
    "T1",
    "T2",
    "T2_lag1",
    "T0_28M",
    "T1_28M",
    "T2_28M",
)

SERIES_KEY_COLUMNS: tuple[str, ...] = ("site_id", "cage_id", "probe_id")


def ensure_utc_timestamp(ts: Any) -> pd.Timestamp:
    """Convert a timestamp like value into a timezone aware UTC Timestamp."""
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        return parsed.tz_localize("UTC")
    return parsed.tz_convert("UTC")


def ensure_utc_series(values: pd.Series | pd.DatetimeIndex | Sequence[Any]) -> pd.DatetimeIndex:
    """Convert a sequence of timestamps into a UTC DatetimeIndex."""
    idx = pd.to_datetime(values, utc=True)
    if not isinstance(idx, pd.DatetimeIndex):
        idx = pd.DatetimeIndex(idx)
    return idx


def validate_input_frame(df: pd.DataFrame) -> None:
    """Validate that required canonical columns are present."""
    missing = [col for col in INPUT_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Input frame missing required columns: {missing}")


def mask_unobserved_oxygen(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy where unobserved or reconstructed oxygen values are NaN."""
    out = df.copy()
    if len(out) == 0:
        return out
    observed = out["oxygen_observed"].fillna(False).astype(bool)
    if "oxygen_reconstructed" in out.columns:
        reconstructed = out["oxygen_reconstructed"].fillna(False).astype(bool)
        valid = observed & ~reconstructed
    else:
        valid = observed
    out["oxygen_value"] = pd.to_numeric(out["oxygen_value"], errors="coerce").astype(float)
    out.loc[~valid, "oxygen_value"] = np.nan
    return out


def causal_slice(
    df: pd.DataFrame,
    origin_utc: Any,
    respect_availability: bool = True,
) -> pd.DataFrame:
    """Return a defensive copy containing only rows strictly available by origin_utc.

    Drops every row with time_utc greater than origin_utc. When
    respect_availability is True and available_at_utc exists, also drops rows
    whose non null available_at_utc is greater than origin_utc.
    """
    origin_ts = ensure_utc_timestamp(origin_utc)
    if len(df) == 0:
        return df.copy()

    time_idx = ensure_utc_series(df["time_utc"])
    keep = time_idx <= origin_ts

    if respect_availability and "available_at_utc" in df.columns:
        avail_idx = ensure_utc_series(df["available_at_utc"])
        keep = keep & (avail_idx.isna() | (avail_idx <= origin_ts))

    sliced = df.loc[keep].copy()
    sliced["time_utc"] = ensure_utc_series(sliced["time_utc"])
    sliced = sliced.sort_values("time_utc", kind="mergesort")
    sliced = sliced.drop_duplicates(subset=["time_utc"], keep="last")
    sliced = sliced.reset_index(drop=True)
    return sliced


def compute_calendar_features(
    timestamps: pd.Series | pd.DatetimeIndex | Sequence[Any],
) -> pd.DataFrame:
    """Compute cyclical hour of day and day of year covariates in UTC."""
    idx = ensure_utc_series(timestamps)
    fractional_hour = idx.hour.to_numpy(dtype=np.float64) + (
        idx.minute.to_numpy(dtype=np.float64) / 60.0
    ) + (idx.second.to_numpy(dtype=np.float64) / 3600.0)
    fractional_doy = (idx.day_of_year.to_numpy(dtype=np.float64) - 1.0) + (
        fractional_hour / 24.0
    )

    hour_angle = 2.0 * np.pi * fractional_hour / 24.0
    doy_angle = 2.0 * np.pi * fractional_doy / 365.25

    return pd.DataFrame(
        {
            "sin_hour": np.sin(hour_angle),
            "cos_hour": np.cos(hour_angle),
            "sin_doy": np.sin(doy_angle),
            "cos_doy": np.cos(doy_angle),
        },
        dtype=np.float64,
    )


def infer_cadence_timedelta(df: pd.DataFrame) -> pd.Timedelta:
    """Infer the sampling cadence from sorted unique time_utc stamps."""
    if len(df) < 2:
        return pd.Timedelta(hours=1)
    times = ensure_utc_series(df["time_utc"]).unique().sort_values()
    if len(times) < 2:
        return pd.Timedelta(hours=1)
    diffs = pd.Series(times).diff().dropna()
    positive = diffs[diffs > pd.Timedelta(0)]
    if len(positive) == 0:
        return pd.Timedelta(hours=1)
    median_diff = positive.median()
    if pd.isna(median_diff) or median_diff <= pd.Timedelta(0):
        return pd.Timedelta(hours=1)
    return pd.Timedelta(median_diff)


def infer_cadence_hours(df: pd.DataFrame) -> float:
    """Infer the sampling cadence in hours."""
    return float(infer_cadence_timedelta(df).total_seconds() / 3600.0)


def hours_to_timedelta(hours: float) -> pd.Timedelta:
    """Convert hours to a pandas Timedelta, snapping near integer seconds exactly."""
    h_f = float(hours)
    raw_seconds = h_f * 3600.0
    rounded_seconds = round(raw_seconds)
    if abs(raw_seconds - rounded_seconds) <= 0.5:
        return pd.Timedelta(seconds=int(rounded_seconds))
    return pd.Timedelta(hours=h_f)


def horizon_hours_to_steps(horizon_h: float, cadence_h: float) -> int:
    """Convert a horizon in hours to an integer number of grid steps."""
    if cadence_h <= 0:
        raise ValueError(f"cadence_h must be positive, got {cadence_h}")
    h_sec = hours_to_timedelta(horizon_h).total_seconds()
    c_sec = hours_to_timedelta(cadence_h).total_seconds()
    if c_sec <= 0:
        raise ValueError(f"cadence_h must be positive, got {cadence_h}")
    raw_steps = h_sec / c_sec
    rounded = int(round(raw_steps))
    if rounded < 1 or abs(raw_steps - rounded) > 1e-6:
        raise ValueError(
            f"horizon_h={horizon_h} is not an integer multiple of cadence_h={cadence_h}"
        )
    return rounded


def resolve_future_timestamps(
    origin_utc: Any,
    horizons: Sequence[float],
    future_timestamps: Sequence[Any] | None = None,
) -> dict[float, pd.Timestamp]:
    """Map each horizon in hours to its target UTC timestamp."""
    origin_ts = ensure_utc_timestamp(origin_utc)
    if future_timestamps is None:
        return {
            float(h): origin_ts + hours_to_timedelta(float(h))
            for h in horizons
        }
    if len(future_timestamps) != len(horizons):
        raise ValueError(
            f"future_timestamps length ({len(future_timestamps)}) must match horizons ({len(horizons)})"
        )
    return {
        float(h): ensure_utc_timestamp(ts)
        for h, ts in zip(horizons, future_timestamps)
    }


def build_regular_grid_context(
    df_hist: pd.DataFrame,
    origin_utc: Any,
    context_length: int,
    cadence: pd.Timedelta,
    value_cols: Sequence[str],
    shift_cols: Sequence[str] = (),
    shift_steps: int = 0,
) -> tuple[pd.DatetimeIndex, pd.DataFrame]:
    """Align causally sliced history onto a regular UTC grid ending at origin_utc.

    Missing entries remain NaN and are never zero filled. When shift_steps > 0,
    columns listed in shift_cols are shifted into the past by shift_steps grid
    intervals to simulate delayed availability.
    """
    if context_length < 1:
        raise ValueError(f"context_length must be >= 1, got {context_length}")
    origin_ts = ensure_utc_timestamp(origin_utc)
    start_ts = origin_ts - cadence * (context_length - 1)
    grid = pd.date_range(start=start_ts, end=origin_ts, freq=cadence, tz="UTC")

    if len(df_hist) == 0:
        empty = pd.DataFrame(index=grid)
        for col in value_cols:
            empty[col] = np.nan
        return grid, empty

    work = df_hist.copy()
    work["time_utc"] = ensure_utc_series(work["time_utc"])
    work = work.loc[work["time_utc"] <= origin_ts]
    work = work.sort_values("time_utc", kind="mergesort")
    work = work.drop_duplicates(subset=["time_utc"], keep="last")
    work = work.set_index("time_utc")

    cols_to_select = [col for col in value_cols if col in work.columns]
    # Include one extra leading block when shifting columns back into the past.
    if shift_steps > 0 and shift_cols:
        extended_start = start_ts - cadence * shift_steps
        extended_grid = pd.date_range(start=extended_start, end=origin_ts, freq=cadence, tz="UTC")
        aligned = work.reindex(extended_grid)[cols_to_select].copy()
        for col in value_cols:
            if col not in aligned.columns:
                aligned[col] = np.nan
            else:
                aligned[col] = pd.to_numeric(aligned[col], errors="coerce").astype(float)
        for col in shift_cols:
            if col in aligned.columns:
                aligned[col] = aligned[col].shift(shift_steps)
        aligned = aligned.reindex(grid)
    else:
        aligned = work.reindex(grid)[cols_to_select].copy()
        for col in value_cols:
            if col not in aligned.columns:
                aligned[col] = np.nan
            else:
                aligned[col] = pd.to_numeric(aligned[col], errors="coerce").astype(float)

    return grid, aligned[list(value_cols)]


@dataclass(frozen=True)
class SplitBoundaries:
    """Chronological dev, validation, and test split boundaries in UTC."""

    start_utc: pd.Timestamp
    val_start_utc: pd.Timestamp
    test_start_utc: pd.Timestamp
    end_utc: pd.Timestamp

    def assign_split(self, timestamp: Any) -> str:
        """Return split label for a timestamp."""
        ts = ensure_utc_timestamp(timestamp)
        if ts < self.val_start_utc:
            return "dev"
        if ts < self.test_start_utc:
            return "val"
        return "test"

    def to_dict(self) -> dict[str, str]:
        """Serialize boundaries as ISO 8601 UTC strings."""
        return {
            "start_utc": self.start_utc.isoformat(),
            "val_start_utc": self.val_start_utc.isoformat(),
            "test_start_utc": self.test_start_utc.isoformat(),
            "end_utc": self.end_utc.isoformat(),
        }


def compute_split_boundaries(
    timestamps: pd.Series | pd.DatetimeIndex | Sequence[Any],
    split_fractions: Sequence[float] = (0.6, 0.2, 0.2),
) -> SplitBoundaries:
    """Compute common chronological dev, val, and test UTC boundaries."""
    if len(split_fractions) != 3:
        raise ValueError("split_fractions must contain exactly three fractions")
    dev_f, val_f, test_f = (float(x) for x in split_fractions)
    if abs((dev_f + val_f + test_f) - 1.0) > 1e-6:
        raise ValueError(f"split_fractions must sum to 1.0, got {split_fractions}")

    unique_times = ensure_utc_series(timestamps).unique().sort_values()
    n = len(unique_times)
    if n < 3:
        raise ValueError(f"Need at least 3 unique timestamps to split, got {n}")

    val_idx = max(1, min(n - 2, int(np.floor(n * dev_f))))
    test_idx = max(val_idx + 1, min(n - 1, int(np.floor(n * (dev_f + val_f)))))
    return SplitBoundaries(
        start_utc=pd.Timestamp(unique_times[0]),
        val_start_utc=pd.Timestamp(unique_times[val_idx]),
        test_start_utc=pd.Timestamp(unique_times[test_idx]),
        end_utc=pd.Timestamp(unique_times[-1]),
    )


def empty_single_origin_frame(
    origin_utc: Any,
    horizons: Sequence[float],
    future_timestamps: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """Create a NaN filled prediction frame for one origin and horizon list."""
    target_map = resolve_future_timestamps(origin_utc, horizons, future_timestamps)
    rows = [
        {
            "horizon_h": float(h),
            "target_utc": target_map[float(h)],
            "point_estimate": np.nan,
            "q05": np.nan,
            "q10": np.nan,
            "q25": np.nan,
            "q50": np.nan,
            "q75": np.nan,
            "q90": np.nan,
            "q95": np.nan,
        }
        for h in horizons
    ]
    return pd.DataFrame(rows, columns=list(SINGLE_ORIGIN_COLUMNS))


def build_point_prediction_frame(
    origin_utc: Any,
    horizons: Sequence[float],
    point_estimates: Sequence[float],
    future_timestamps: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """Build a single origin prediction frame for deterministic point models.

    Sets q50 equal to point_estimate and leaves non median quantiles as NaN so
    probabilistic coverage metrics do not report misleading zero coverage.
    """
    target_map = resolve_future_timestamps(origin_utc, horizons, future_timestamps)
    rows = []
    for h, pred in zip(horizons, point_estimates):
        val = float(pred) if np.isfinite(pred) else np.nan
        rows.append(
            {
                "horizon_h": float(h),
                "target_utc": target_map[float(h)],
                "point_estimate": val,
                "q05": np.nan,
                "q10": np.nan,
                "q25": np.nan,
                "q50": val,
                "q75": np.nan,
                "q90": np.nan,
                "q95": np.nan,
            }
        )
    return pd.DataFrame(rows, columns=list(SINGLE_ORIGIN_COLUMNS))


class ForecastModel(ABC):
    """Abstract base class for strictly causal Fishstral forecasting models."""

    model_id: str
    uses_behavior: bool = False
    behavior_lag_shift: int = 0

    def fit(
        self,
        df_dev: pd.DataFrame,
        df_val: pd.DataFrame,
        horizons: Sequence[float],
        cadence_h: float,
        boundaries: SplitBoundaries | None = None,
    ) -> None:
        """Optional training step using only dev and val splits."""
        return None

    @abstractmethod
    def predict_at_origin(
        self,
        df_history: pd.DataFrame,
        origin_utc: Any,
        horizons: Sequence[float],
        future_timestamps: Sequence[Any] | None = None,
    ) -> pd.DataFrame:
        """Return deterministic predictions for one origin using causal history only."""

    def predict_origins(
        self,
        df_series: pd.DataFrame,
        origins: Iterable[Any],
        horizons: Sequence[float],
    ) -> pd.DataFrame:
        """Generate predictions across many origins for a single probe series."""
        frames: list[pd.DataFrame] = []
        for origin in origins:
            origin_ts = ensure_utc_timestamp(origin)
            pred = self.predict_at_origin(df_series, origin_ts, horizons)
            pred.insert(0, "origin_utc", origin_ts)
            frames.append(pred)
        if not frames:
            cols = ["origin_utc", *SINGLE_ORIGIN_COLUMNS]
            return pd.DataFrame(columns=cols)
        return pd.concat(frames, ignore_index=True)
