"""Canonical schema constants and validation helpers for Fishstral paired data."""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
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

OPTIONAL_COLUMNS: Final[tuple[str, ...]] = (
    "oxygen_available_at_utc",
    "sonar_available_at_utc",
    "oxygen_reconstructed",
    "is_synthetic",
)

ALL_KNOWN_COLUMNS: Final[tuple[str, ...]] = REQUIRED_COLUMNS + OPTIONAL_COLUMNS

TIMESTAMP_COLUMNS: Final[tuple[str, ...]] = (
    "time_utc",
    "available_at_utc",
    "oxygen_available_at_utc",
    "sonar_available_at_utc",
)

NUMERIC_COLUMNS: Final[tuple[str, ...]] = (
    "probe_depth_m",
    "oxygen_value",
    "temperature_c",
    "salinity",
    "school_depth_m",
    "depth_spread_m",
    "upper_share",
    "sonar_coverage",
    "n_oxygen_samples",
    "n_sonar_samples",
)

BOOLEAN_COLUMNS: Final[tuple[str, ...]] = (
    "oxygen_observed",
    "oxygen_reconstructed",
    "is_synthetic",
)

STRING_COLUMNS: Final[tuple[str, ...]] = (
    "site_id",
    "cage_id",
    "probe_id",
    "oxygen_unit",
    "quality_flags",
)

VALID_OXYGEN_UNITS: Final[frozenset[str]] = frozenset({"mg/L", "pct_sat"})


class SchemaValidationError(ValueError):
    """Raised when a paired DataFrame violates the Fishstral canonical schema."""


def _is_utc_datetime_series(series: pd.Series) -> bool:
    if not isinstance(series.dtype, pd.DatetimeTZDtype):
        return False
    tz_str = str(series.dtype.tz)
    return tz_str in {"UTC", "UTC+00:00", "tzutc()"}


def validate_paired_dataframe(
    df: pd.DataFrame,
    *,
    allow_synthetic: bool = False,
    allow_extra_columns: bool = True,
    require_monotonic_time: bool = True,
    require_non_empty: bool = True,
) -> None:
    """Validate a paired Fishstral DataFrame against the canonical schema.

    Raises SchemaValidationError if any constraint fails.
    """
    if require_non_empty and len(df) == 0:
        raise SchemaValidationError("Paired DataFrame is empty.")

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise SchemaValidationError(f"Missing required columns: {missing}")

    if not allow_extra_columns:
        extra = [col for col in df.columns if col not in ALL_KNOWN_COLUMNS]
        if extra:
            raise SchemaValidationError(f"Unexpected extra columns: {extra}")

    for col in TIMESTAMP_COLUMNS:
        if col in df.columns:
            if not _is_utc_datetime_series(df[col]):
                raise SchemaValidationError(
                    f"Column {col!r} must be UTC timezone aware datetime64, got {df[col].dtype}"
                )

    if df["time_utc"].isna().any():
        raise SchemaValidationError("Column 'time_utc' must not contain null values.")

    if df["available_at_utc"].isna().any():
        raise SchemaValidationError("Column 'available_at_utc' must not contain null values.")

    if (df["available_at_utc"] < df["time_utc"]).any():
        raise SchemaValidationError(
            "Column 'available_at_utc' must never precede 'time_utc'."
        )

    for col in ("oxygen_available_at_utc", "sonar_available_at_utc"):
        if col in df.columns:
            valid_mask = df[col].notna()
            if (df.loc[valid_mask, col] < df.loc[valid_mask, "time_utc"]).any():
                raise SchemaValidationError(
                    f"Column {col!r} must never precede 'time_utc' when present."
                )

    if "oxygen_observed" in df.columns:
        if df["oxygen_observed"].dtype != bool and not pd.api.types.is_bool_dtype(df["oxygen_observed"]):
            raise SchemaValidationError(
                f"Column 'oxygen_observed' must be boolean, got {df['oxygen_observed'].dtype}"
            )

    if "oxygen_reconstructed" in df.columns:
        if not pd.api.types.is_bool_dtype(df["oxygen_reconstructed"]):
            raise SchemaValidationError(
                f"Column 'oxygen_reconstructed' must be boolean, got {df['oxygen_reconstructed'].dtype}"
            )

    if "is_synthetic" in df.columns:
        if not pd.api.types.is_bool_dtype(df["is_synthetic"]):
            raise SchemaValidationError(
                f"Column 'is_synthetic' must be boolean, got {df['is_synthetic'].dtype}"
            )
        if not allow_synthetic and df["is_synthetic"].any():
            raise SchemaValidationError(
                "Synthetic rows (is_synthetic=True) are not permitted in real paired output."
            )

    for col in NUMERIC_COLUMNS:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            raise SchemaValidationError(
                f"Column {col!r} must be numeric, got {df[col].dtype}"
            )

    observed_units = set(df["oxygen_unit"].dropna().astype(str).unique())
    unknown_units = observed_units - VALID_OXYGEN_UNITS
    if unknown_units:
        raise SchemaValidationError(
            f"Unknown oxygen_unit values: {sorted(unknown_units)}; expected subset of {sorted(VALID_OXYGEN_UNITS)}"
        )

    if (df["n_oxygen_samples"].fillna(0) < 0).any():
        raise SchemaValidationError("Column 'n_oxygen_samples' must be non negative.")
    if (df["n_sonar_samples"].fillna(0) < 0).any():
        raise SchemaValidationError("Column 'n_sonar_samples' must be non negative.")

    obs_mask = df["oxygen_observed"].fillna(False).astype(bool)
    if (obs_mask & df["oxygen_value"].isna()).any():
        raise SchemaValidationError(
            "Rows with oxygen_observed=True must have non null oxygen_value."
        )
    if (obs_mask & (df["n_oxygen_samples"] <= 0)).any():
        raise SchemaValidationError(
            "Rows with oxygen_observed=True must have n_oxygen_samples > 0."
        )

    if "oxygen_reconstructed" in df.columns:
        recon_mask = df["oxygen_reconstructed"].fillna(False).astype(bool)
        if (recon_mask & obs_mask).any():
            raise SchemaValidationError(
                "Rows marked oxygen_reconstructed=True must not be marked oxygen_observed=True."
            )

    no_sonar = df["n_sonar_samples"].fillna(0) == 0
    for col in ("school_depth_m", "depth_spread_m", "upper_share"):
        if (no_sonar & df[col].notna()).any():
            raise SchemaValidationError(
                f"Column {col!r} must be NaN when n_sonar_samples == 0."
            )

    valid_upper = df["upper_share"].dropna()
    if ((valid_upper < -1e-9) | (valid_upper > 1.0 + 1e-9)).any():
        raise SchemaValidationError("Column 'upper_share' must lie within [0, 1].")

    valid_cov = df["sonar_coverage"].dropna()
    if ((valid_cov < -1e-9) | (valid_cov > 1.0 + 1e-9)).any():
        raise SchemaValidationError("Column 'sonar_coverage' must lie within [0, 1].")

    valid_spread = df["depth_spread_m"].dropna()
    if (valid_spread < -1e-9).any():
        raise SchemaValidationError("Column 'depth_spread_m' must be non negative.")

    if require_monotonic_time:
        key_cols = ["site_id", "cage_id", "probe_id", "time_utc"]
        dups = df.duplicated(subset=key_cols).sum()
        if dups > 0:
            raise SchemaValidationError(
                f"Found {dups} duplicate rows for key {key_cols}."
            )
        for _, grp in df.groupby(["site_id", "cage_id", "probe_id"], sort=False):
            if not grp["time_utc"].is_monotonic_increasing:
                raise SchemaValidationError(
                    "Timestamps in 'time_utc' must be strictly increasing per (site_id, cage_id, probe_id)."
                )


def coerce_paired_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df normalized to canonical Fishstral column dtypes."""
    out = df.copy()
    for col in TIMESTAMP_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], utc=True)
    for col in ("probe_depth_m", "oxygen_value", "temperature_c", "salinity", "school_depth_m", "depth_spread_m", "upper_share", "sonar_coverage"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float64)
    for col in ("n_oxygen_samples", "n_sonar_samples"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(np.int64)
    for col in BOOLEAN_COLUMNS:
        if col in out.columns:
            out[col] = out[col].fillna(False).astype(bool)
    for col in STRING_COLUMNS:
        if col in out.columns:
            out[col] = out[col].fillna("").astype(str)
    ordered = [c for c in ALL_KNOWN_COLUMNS if c in out.columns]
    extras = [c for c in out.columns if c not in ALL_KNOWN_COLUMNS]
    return out[ordered + extras]
