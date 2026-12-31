"""Chronological dataset splitting with strict forecast boundary embargo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

SPLIT_DEV = "dev"
SPLIT_VAL = "val"
SPLIT_TEST = "test"
SPLIT_NAMES = (SPLIT_DEV, SPLIT_VAL, SPLIT_TEST)


@dataclass(frozen=True)
class SplitBoundaries:
    """Common chronological split boundaries shared across cages and probes."""

    dev_start_utc: pd.Timestamp
    dev_end_utc: pd.Timestamp
    val_start_utc: pd.Timestamp
    val_end_utc: pd.Timestamp
    test_start_utc: pd.Timestamp
    test_end_utc: pd.Timestamp
    dev_fraction: float
    val_fraction: float
    test_fraction: float
    n_unique_timestamps: int
    n_dev_timestamps: int
    n_val_timestamps: int
    n_test_timestamps: int
    embargo_rule: str = (
        "Exclude dev rows with target_utc >= val_start_utc "
        "and val rows with target_utc >= test_start_utc"
    )
    boundary_rule: str = (
        "Common chronological date boundaries computed over sorted unique UTC timestamps"
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize boundaries to a JSON compatible dictionary."""
        return {
            "dev_start_utc": _format_utc(self.dev_start_utc),
            "dev_end_utc": _format_utc(self.dev_end_utc),
            "val_start_utc": _format_utc(self.val_start_utc),
            "val_end_utc": _format_utc(self.val_end_utc),
            "test_start_utc": _format_utc(self.test_start_utc),
            "test_end_utc": _format_utc(self.test_end_utc),
            "dev_fraction": float(self.dev_fraction),
            "val_fraction": float(self.val_fraction),
            "test_fraction": float(self.test_fraction),
            "n_unique_timestamps": int(self.n_unique_timestamps),
            "n_dev_timestamps": int(self.n_dev_timestamps),
            "n_val_timestamps": int(self.n_val_timestamps),
            "n_test_timestamps": int(self.n_test_timestamps),
            "boundary_rule": self.boundary_rule,
            "embargo_rule": self.embargo_rule,
        }


def _format_utc(ts: pd.Timestamp) -> str:
    ts_utc = pd.Timestamp(ts)
    if ts_utc.tzinfo is None:
        ts_utc = ts_utc.tz_localize("UTC")
    else:
        ts_utc = ts_utc.tz_convert("UTC")
    return ts_utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_utc_series(values: pd.Series | pd.DatetimeIndex | Sequence[Any]) -> pd.Series:
    parsed = pd.to_datetime(values, utc=True, errors="raise")
    if isinstance(parsed, pd.DatetimeIndex):
        return pd.Series(parsed)
    return parsed


def compute_split_boundaries(
    data: pd.DataFrame | pd.Series | pd.DatetimeIndex | Sequence[Any],
    dev_frac: float = 0.6,
    val_frac: float = 0.2,
    test_frac: float = 0.2,
    time_col: str = "time_utc",
) -> SplitBoundaries:
    """Compute common chronological dev, val, and test boundaries.

    Boundaries are derived strictly from unique sorted UTC timestamps so every
    cage and probe shares identical calendar cutoffs.
    """
    total_frac = dev_frac + val_frac + test_frac
    if not np.isclose(total_frac, 1.0, atol=1e-6):
        raise ValueError(f"Split fractions must sum to 1.0, got {total_frac:.6f}")
    if dev_frac <= 0 or val_frac <= 0 or test_frac <= 0:
        raise ValueError("All split fractions must be strictly positive")

    raw_ts = data[time_col] if isinstance(data, pd.DataFrame) else data
    ts_series = _to_utc_series(raw_ts).dropna()
    unique_ts = np.sort(ts_series.unique())
    n_unique = len(unique_ts)
    if n_unique < 3:
        raise ValueError(
            f"Need at least 3 unique UTC timestamps to split, got {n_unique}"
        )

    dev_end_idx = max(1, min(n_unique - 2, int(np.floor(n_unique * dev_frac))))
    val_end_idx = max(
        dev_end_idx + 1,
        min(n_unique - 1, int(np.floor(n_unique * (dev_frac + val_frac)))),
    )

    dev_ts = unique_ts[:dev_end_idx]
    val_ts = unique_ts[dev_end_idx:val_end_idx]
    test_ts = unique_ts[val_end_idx:]

    return SplitBoundaries(
        dev_start_utc=pd.Timestamp(dev_ts[0]).tz_convert("UTC")
        if pd.Timestamp(dev_ts[0]).tzinfo is not None
        else pd.Timestamp(dev_ts[0]).tz_localize("UTC"),
        dev_end_utc=pd.Timestamp(dev_ts[-1]).tz_convert("UTC")
        if pd.Timestamp(dev_ts[-1]).tzinfo is not None
        else pd.Timestamp(dev_ts[-1]).tz_localize("UTC"),
        val_start_utc=pd.Timestamp(val_ts[0]).tz_convert("UTC")
        if pd.Timestamp(val_ts[0]).tzinfo is not None
        else pd.Timestamp(val_ts[0]).tz_localize("UTC"),
        val_end_utc=pd.Timestamp(val_ts[-1]).tz_convert("UTC")
        if pd.Timestamp(val_ts[-1]).tzinfo is not None
        else pd.Timestamp(val_ts[-1]).tz_localize("UTC"),
        test_start_utc=pd.Timestamp(test_ts[0]).tz_convert("UTC")
        if pd.Timestamp(test_ts[0]).tzinfo is not None
        else pd.Timestamp(test_ts[0]).tz_localize("UTC"),
        test_end_utc=pd.Timestamp(test_ts[-1]).tz_convert("UTC")
        if pd.Timestamp(test_ts[-1]).tzinfo is not None
        else pd.Timestamp(test_ts[-1]).tz_localize("UTC"),
        dev_fraction=dev_frac,
        val_fraction=val_frac,
        test_fraction=test_frac,
        n_unique_timestamps=n_unique,
        n_dev_timestamps=len(dev_ts),
        n_val_timestamps=len(val_ts),
        n_test_timestamps=len(test_ts),
    )


def assign_split(
    df: pd.DataFrame,
    boundaries: SplitBoundaries,
    time_col: str = "time_utc",
) -> pd.Series:
    """Assign each row to dev, val, or test using common UTC boundaries."""
    ts = _to_utc_series(df[time_col])
    labels = np.where(
        ts < boundaries.val_start_utc,
        SPLIT_DEV,
        np.where(ts < boundaries.test_start_utc, SPLIT_VAL, SPLIT_TEST),
    )
    return pd.Series(labels, index=df.index, name="split", dtype="object")


def filter_split_rows(
    df: pd.DataFrame,
    split_name: str,
    boundaries: SplitBoundaries,
    time_col: str = "time_utc",
) -> pd.DataFrame:
    """Return rows belonging to the requested chronological split."""
    if split_name not in SPLIT_NAMES:
        raise ValueError(f"Unknown split name: {split_name}")
    labels = assign_split(df, boundaries, time_col=time_col)
    return df.loc[labels == split_name].copy()


def is_embargoed(
    split_name: str,
    target_utc: pd.Timestamp | str,
    boundaries: SplitBoundaries,
) -> bool:
    """Return True when a target timestamp crosses into a later split."""
    target = pd.Timestamp(target_utc)
    if target.tzinfo is None:
        target = target.tz_localize("UTC")
    else:
        target = target.tz_convert("UTC")
    if split_name == SPLIT_DEV and target >= boundaries.val_start_utc:
        return True
    if split_name == SPLIT_VAL and target >= boundaries.test_start_utc:
        return True
    return False


def apply_split_embargo(
    df: pd.DataFrame,
    boundaries: SplitBoundaries,
    origin_col: str = "origin_utc",
    target_col: str = "target_utc",
    split_col: str | None = "split",
) -> pd.DataFrame:
    """Drop forecast rows whose target crosses into a subsequent split.

    Excludes any dev row with target_utc >= val_start_utc and any val row with
    target_utc >= test_start_utc. If split_col is absent or None, splits are
    assigned from origin_col.
    """
    if df.empty:
        return df.copy()

    work = df.copy()
    origins = _to_utc_series(work[origin_col])
    targets = _to_utc_series(work[target_col])

    if split_col is not None and split_col in work.columns:
        splits = work[split_col].astype(str)
    else:
        splits = assign_split(
            pd.DataFrame({origin_col: origins}), boundaries, time_col=origin_col
        )
        splits.index = work.index

    dev_cross = (splits == SPLIT_DEV) & (targets >= boundaries.val_start_utc)
    val_cross = (splits == SPLIT_VAL) & (targets >= boundaries.test_start_utc)
    keep_mask = ~(dev_cross | val_cross)
    return work.loc[keep_mask].copy()


def check_split_embargo(
    df: pd.DataFrame,
    boundaries: SplitBoundaries,
    origin_col: str = "origin_utc",
    target_col: str = "target_utc",
    split_col: str | None = "split",
) -> dict[str, Any]:
    """Audit forecast rows for target boundary leakage across splits."""
    if df.empty:
        return {
            "passed": True,
            "n_rows_checked": 0,
            "n_dev_crossing_into_val": 0,
            "n_val_crossing_into_test": 0,
            "n_total_violations": 0,
        }

    origins = _to_utc_series(df[origin_col])
    targets = _to_utc_series(df[target_col])
    if split_col is not None and split_col in df.columns:
        splits = df[split_col].astype(str)
    else:
        splits = assign_split(
            pd.DataFrame({origin_col: origins}), boundaries, time_col=origin_col
        )
        splits.index = df.index

    n_dev_cross = int(((splits == SPLIT_DEV) & (targets >= boundaries.val_start_utc)).sum())
    n_val_cross = int(((splits == SPLIT_VAL) & (targets >= boundaries.test_start_utc)).sum())
    n_total = n_dev_cross + n_val_cross
    return {
        "passed": n_total == 0,
        "n_rows_checked": int(len(df)),
        "n_dev_crossing_into_val": n_dev_cross,
        "n_val_crossing_into_test": n_val_cross,
        "n_total_violations": n_total,
    }


def split_boundaries_to_dict(boundaries: SplitBoundaries) -> dict[str, Any]:
    """Return a JSON serializable dictionary representation of split boundaries."""
    return boundaries.to_dict()


def split_boundaries_from_config(
    data: pd.DataFrame | pd.Series | pd.DatetimeIndex | Sequence[Any],
    config: Mapping[str, Any] | None = None,
    time_col: str = "time_utc",
) -> SplitBoundaries:
    """Compute boundaries using optional split fractions from benchmark config."""
    cfg = config or {}
    splits_cfg = cfg.get("splits", {}) if isinstance(cfg, Mapping) else {}
    dev_frac = float(splits_cfg.get("dev", splits_cfg.get("dev_frac", 0.6)))
    val_frac = float(splits_cfg.get("val", splits_cfg.get("val_frac", 0.2)))
    test_frac = float(splits_cfg.get("test", splits_cfg.get("test_frac", 0.2)))
    return compute_split_boundaries(
        data,
        dev_frac=dev_frac,
        val_frac=val_frac,
        test_frac=test_frac,
        time_col=time_col,
    )


def split_summary_dict(
    df: pd.DataFrame,
    boundaries: SplitBoundaries,
    time_col: str = "time_utc",
) -> dict[str, Any]:
    """Summarize row counts and timestamp ranges per chronological split."""
    labels = assign_split(df, boundaries, time_col=time_col)
    summary = split_boundaries_to_dict(boundaries)
    counts: dict[str, int] = {}
    for name in SPLIT_NAMES:
        counts[name] = int((labels == name).sum())
    summary["row_counts"] = counts
    return summary
