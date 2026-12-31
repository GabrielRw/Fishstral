"""Schema validation tests for paired sensor and behavior tables."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics import filter_valid_observations

CANONICAL_PAIRED_COLUMNS = (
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

REAL_PAIRED_PATH = ROOT / "data" / "paired.parquet"
FIXTURE_PAIRED_PATH = ROOT / "data" / "fixtures" / "synthetic_paired.parquet"


def _make_valid_paired_df(n: int = 24, is_synthetic: bool = True) -> pd.DataFrame:
    times = pd.date_range("2020-08-01T00:00:00Z", periods=n, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "site_id": ["site_a"] * n,
            "cage_id": ["cage_1"] * n,
            "probe_id": ["probe_1"] * n,
            "probe_depth_m": [5.0] * n,
            "time_utc": times,
            "available_at_utc": times + pd.Timedelta(minutes=5),
            "oxygen_value": np.linspace(8.0, 9.2, n),
            "oxygen_unit": ["mg/L"] * n,
            "oxygen_observed": [True] * n,
            "temperature_c": [11.5] * n,
            "salinity": [33.1] * n,
            "school_depth_m": [np.nan if i % 4 == 0 else 6.5 for i in range(n)],
            "depth_spread_m": [np.nan if i % 4 == 0 else 1.8 for i in range(n)],
            "upper_share": [np.nan if i % 4 == 0 else 0.45 for i in range(n)],
            "sonar_coverage": [0.0 if i % 4 == 0 else 0.85 for i in range(n)],
            "quality_flags": ["ok"] * n,
            "n_oxygen_samples": [12] * n,
            "n_sonar_samples": [0 if i % 4 == 0 else 10 for i in range(n)],
            "oxygen_reconstructed": [False] * n,
            "is_synthetic": [is_synthetic] * n,
        }
    )


def _assert_canonical_schema(df: pd.DataFrame) -> None:
    missing = [col for col in CANONICAL_PAIRED_COLUMNS if col not in df.columns]
    assert not missing, f"Missing canonical columns: {missing}"


def _assert_utc_monotonic(df: pd.DataFrame) -> None:
    ts = pd.to_datetime(df["time_utc"], utc=True, errors="raise")
    assert ts.notna().all(), "time_utc contains null values"
    for _, group in df.groupby(["site_id", "cage_id", "probe_id"], dropna=False):
        gts = pd.to_datetime(group["time_utc"], utc=True, errors="raise")
        assert gts.is_monotonic_increasing, "time_utc must be monotonic increasing per probe"
        assert gts.is_unique, "Duplicate time_utc entries found for same probe"


def _assert_single_unit(df: pd.DataFrame) -> None:
    units = df["oxygen_unit"].dropna().astype(str).unique().tolist()
    assert len(units) == 1, f"Expected a single oxygen unit, found {units}"


def test_canonical_columns_present_in_valid_frame() -> None:
    df = _make_valid_paired_df()
    _assert_canonical_schema(df)
    _assert_utc_monotonic(df)
    _assert_single_unit(df)


def test_missing_canonical_column_fails() -> None:
    df = _make_valid_paired_df().drop(columns=["school_depth_m"])
    with pytest.raises(AssertionError, match="Missing canonical columns"):
        _assert_canonical_schema(df)


def test_non_monotonic_utc_fails() -> None:
    df = _make_valid_paired_df(n=6)
    swapped = df.iloc[[0, 2, 1, 3, 4, 5]].reset_index(drop=True)
    with pytest.raises(AssertionError, match="monotonic"):
        _assert_utc_monotonic(swapped)


def test_duplicate_utc_fails() -> None:
    df = _make_valid_paired_df(n=5)
    df.loc[3, "time_utc"] = df.loc[2, "time_utc"]
    with pytest.raises(AssertionError, match="Duplicate"):
        _assert_utc_monotonic(df)


def test_mixed_oxygen_units_fail() -> None:
    df = _make_valid_paired_df(n=6)
    df.loc[4, "oxygen_unit"] = "pct_sat"
    with pytest.raises(AssertionError, match="single oxygen unit"):
        _assert_single_unit(df)


def test_reconstructed_and_unobserved_oxygen_excluded_from_scoring() -> None:
    df = _make_valid_paired_df(n=10)
    df.loc[1, "oxygen_observed"] = False
    df.loc[3, "oxygen_reconstructed"] = True
    df.loc[5, "oxygen_value"] = np.nan

    valid = filter_valid_observations(df)
    assert len(valid) == 7
    assert (~valid["oxygen_reconstructed"]).all()
    assert valid["oxygen_observed"].all()
    assert np.isfinite(valid["oxygen_value"]).all()


def test_synthetic_flag_rejected_by_report_and_export(tmp_path: Path) -> None:
    from src.eval.export_web_data import export_web_data
    from src.eval.report import generate_reports

    df = _make_valid_paired_df(n=30, is_synthetic=True)
    data_path = tmp_path / "paired.parquet"
    df.to_parquet(data_path, index=False)

    preds = pd.DataFrame(
        {
            "site_id": ["site_a"],
            "cage_id": ["cage_1"],
            "probe_id": ["probe_1"],
            "origin_utc": [df["time_utc"].iloc[5]],
            "target_utc": [df["time_utc"].iloc[6]],
            "horizon_h": [1],
            "model_id": ["T1"],
            "observed_oxygen": [8.2],
            "oxygen_unit": ["mg/L"],
            "point_estimate": [8.1],
            "q05": [7.5],
            "q10": [7.7],
            "q25": [7.9],
            "q50": [8.1],
            "q75": [8.3],
            "q90": [8.5],
            "q95": [8.7],
            "has_paired_sonar": [True],
            "split": ["test"],
        }
    )
    preds_path = tmp_path / "predictions.parquet"
    preds.to_parquet(preds_path, index=False)

    with pytest.raises(ValueError, match="synthetic"):
        generate_reports(
            data_path=data_path,
            predictions_path=preds_path,
            config_path=None,
            manifest_path=None,
            vision_json_path=None,
            out_results=tmp_path / "results",
            out_reports=tmp_path / "reports",
            out_figures=tmp_path / "figures",
        )

    with pytest.raises(ValueError, match="synthetic"):
        export_web_data(
            data_path=data_path,
            predictions_path=preds_path,
            results_dir=tmp_path / "results",
            reports_dir=tmp_path / "reports",
            manifest_path=tmp_path / "manifest.csv",
            vision_manifest_path=tmp_path / "vision_manifest.csv",
            config_path=tmp_path / "benchmark.yaml",
            out_data=tmp_path / "web_data",
            out_figures=tmp_path / "web_figures",
        )


def test_real_paired_parquet_if_present() -> None:
    if not REAL_PAIRED_PATH.exists():
        pytest.skip("data/paired.parquet not generated yet")
    df = pd.read_parquet(REAL_PAIRED_PATH)
    _assert_canonical_schema(df)
    _assert_utc_monotonic(df)
    _assert_single_unit(df)
    if "is_synthetic" in df.columns:
        assert not df["is_synthetic"].fillna(False).astype(bool).any(), (
            "Real data/paired.parquet must never carry is_synthetic=True"
        )


def test_synthetic_fixture_tagged_if_present() -> None:
    if not FIXTURE_PAIRED_PATH.exists():
        pytest.skip("data/fixtures/synthetic_paired.parquet not generated yet")
    df = pd.read_parquet(FIXTURE_PAIRED_PATH)
    _assert_canonical_schema(df)
    assert "is_synthetic" in df.columns
    assert df["is_synthetic"].fillna(False).astype(bool).all(), (
        "Synthetic fixture rows must all have is_synthetic=True"
    )
