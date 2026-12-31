"""Schema, provenance, overlap, and embargo tests for Preore and Royer trout datasets."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml

from src.eval.multi_dataset import build_boundaries_from_trout_config
from src.eval.splits import check_split_embargo

PREORE_DATA = ROOT / "data" / "preore.parquet"
ROYER_DATA = ROOT / "data" / "royer.parquet"
PREORE_PREDS = ROOT / "results" / "preore_predictions.parquet"
ROYER_PREDS = ROOT / "results" / "royer_predictions.parquet"
PREORE_CFG = ROOT / "configs" / "preore.yaml"
ROYER_CFG = ROOT / "configs" / "royer.yaml"

CORE_CANONICAL_COLUMNS = (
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
    "oxygen_available_at_utc",
    "sonar_available_at_utc",
    "oxygen_reconstructed",
    "is_synthetic",
)

EXPECTED_TROUT_MODELS = {
    "P",
    "S",
    "OLS",
    "X",
    "X_res",
    "AquaPatch",
    "T0",
    "T1",
    "T0_28M",
    "T1_28M",
}


def _check_canonical_trout_frame(df: pd.DataFrame, expected_site: str) -> None:
    missing = [c for c in CORE_CANONICAL_COLUMNS if c not in df.columns]
    assert not missing, f"Missing canonical columns for {expected_site}: {missing}"
    assert len(df) > 0

    times = pd.to_datetime(df["time_utc"], utc=True)
    assert times.is_monotonic_increasing, f"{expected_site} time_utc not monotonic"
    assert not times.duplicated().any(), f"{expected_site} contains duplicate timestamps"

    units = df["oxygen_unit"].dropna().astype(str).unique().tolist()
    assert units == ["mg/L"], f"Expected single mg/L unit for {expected_site}, got {units}"

    assert not df["is_synthetic"].fillna(False).astype(bool).any()
    assert not df["oxygen_reconstructed"].fillna(False).astype(bool).any()

    # Neither trout archive contains sonar data.
    assert (pd.to_numeric(df["n_sonar_samples"], errors="coerce").fillna(0) == 0).all()
    for col in ("school_depth_m", "depth_spread_m", "upper_share", "sonar_coverage"):
        assert pd.to_numeric(df[col], errors="coerce").isna().all(), f"Unexpected sonar in {col}"

    # Observed oxygen rows must carry finite values and valid availability timestamps.
    obs_mask = df["oxygen_observed"].fillna(False).astype(bool)
    assert obs_mask.sum() > 0
    assert np.isfinite(pd.to_numeric(df.loc[obs_mask, "oxygen_value"], errors="coerce")).all()
    assert (pd.to_datetime(df["available_at_utc"], utc=True) >= times).all()


def test_preore_schema_integrity_and_drift_flags() -> None:
    df = pd.read_parquet(PREORE_DATA)
    _check_canonical_trout_frame(df, "PREORE")

    assert len(df) == 10453
    assert int(df["oxygen_observed"].sum()) == 3275
    assert "inlet_oxygen_value" in df.columns
    assert "inlet_temperature_c" in df.columns
    assert "nitrates_mg_l" in df.columns

    # Verify severe Campaign 3 exit nitrate drift is explicitly flagged.
    flags = df["quality_flags"].fillna("").astype(str)
    drift_count = int(flags.str.contains("exit_no3_drift_gt_20").sum())
    assert drift_count > 1000, f"Expected flagged Campaign 3 nitrate drift rows, got {drift_count}"


def test_royer_schema_and_integrity() -> None:
    df = pd.read_parquet(ROYER_DATA)
    _check_canonical_trout_frame(df, "ROYER")

    assert len(df) == 696
    assert int(df["oxygen_observed"].sum()) == 696
    assert "inlet_oxygen_value" in df.columns
    assert "vaki_weight_g" in df.columns
    assert "leo_biomass_kg" in df.columns


def test_royer_is_strict_subset_of_preore_campaign_1() -> None:
    pre = pd.read_parquet(PREORE_DATA)
    roy = pd.read_parquet(ROYER_DATA)
    pre["time_utc"] = pd.to_datetime(pre["time_utc"], utc=True)
    roy["time_utc"] = pd.to_datetime(roy["time_utc"], utc=True)

    merged = roy[["time_utc", "oxygen_value", "inlet_oxygen_value", "temperature_c"]].merge(
        pre[["time_utc", "oxygen_value", "inlet_oxygen_value", "temperature_c"]],
        on="time_utc",
        suffixes=("_royer", "_preore"),
        how="inner",
    )
    assert len(merged) == len(roy) == 696

    outlet_diff = np.abs(
        pd.to_numeric(merged["oxygen_value_royer"], errors="coerce")
        - pd.to_numeric(merged["oxygen_value_preore"], errors="coerce")
    )
    inlet_diff = np.abs(
        pd.to_numeric(merged["inlet_oxygen_value_royer"], errors="coerce")
        - pd.to_numeric(merged["inlet_oxygen_value_preore"], errors="coerce")
    )
    temp_diff = np.abs(
        pd.to_numeric(merged["temperature_c_royer"], errors="coerce")
        - pd.to_numeric(merged["temperature_c_preore"], errors="coerce")
    )
    assert float(outlet_diff.max()) == 0.0
    assert float(inlet_diff.max()) == 0.0
    assert float(temp_diff.max()) < 1e-12


def test_preore_and_royer_predictions_embargo_and_models() -> None:
    for data_path, pred_path, cfg_path, expected_origins in (
        (PREORE_DATA, PREORE_PREDS, PREORE_CFG, 654),
        (ROYER_DATA, ROYER_PREDS, ROYER_CFG, 279),
    ):
        df = pd.read_parquet(data_path)
        preds = pd.read_parquet(pred_path)
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        assert set(preds["model_id"].unique()) == EXPECTED_TROUT_MODELS
        assert sorted(preds["horizon_h"].astype(int).unique().tolist()) == [1, 3, 6, 12, 24]
        assert preds["oxygen_unit"].dropna().unique().tolist() == ["mg/L"]
        assert preds["origin_utc"].nunique() == expected_origins
        assert not preds["has_paired_sonar"].fillna(False).astype(bool).any()

        bounds = build_boundaries_from_trout_config(df, cfg)
        embargo = check_split_embargo(preds, bounds)
        assert embargo["passed"], f"Embargo failed for {pred_path}: {embargo}"
        assert embargo["n_total_violations"] == 0
        # Every evaluated test origin must lie on or after test_start_utc.
        assert (pd.to_datetime(preds["origin_utc"], utc=True) >= bounds.test_start_utc).all()
