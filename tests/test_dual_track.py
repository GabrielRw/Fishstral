"""Dual Track integrity, embargo, offline disclosure, and web export tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_CANONICAL_COLS = {
    "site_id",
    "cage_id",
    "probe_id",
    "time_utc",
    "available_at_utc",
    "oxygen_value",
    "oxygen_unit",
    "oxygen_observed",
    "oxygen_reconstructed",
    "is_synthetic",
    "n_sonar_samples",
}

EXPECTED_DATASETS = {"preore_20min", "iot_5min", "preore", "gifas", "royer"}
EXPECTED_MANIFEST_GROUPS = {
    "gifas",
    "trout",
    "vision",
    "vision_expanded",
    "highfreq",
    "feeding",
    "continuous_video",
    "iot_raw_ops",
    "external_validation",
}


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.mark.parametrize(
    ("parquet_rel", "expected_diff_s", "expected_min_rows"),
    [
        ("data/preore_20min.parquet", 1200.0, 4954),
        ("data/iot_5min.parquet", 300.0, 515),
    ],
)
def test_highfreq_parquet_schema_grid_and_integrity(
    parquet_rel: str,
    expected_diff_s: float,
    expected_min_rows: int,
) -> None:
    path = ROOT / parquet_rel
    assert path.exists(), f"Missing dataset parquet: {path}"
    df = pd.read_parquet(path)

    missing = REQUIRED_CANONICAL_COLS - set(df.columns)
    assert not missing, f"{parquet_rel} missing canonical columns: {sorted(missing)}"
    assert len(df) == expected_min_rows

    ts = pd.to_datetime(df["time_utc"], utc=True)
    avail = pd.to_datetime(df["available_at_utc"], utc=True)
    assert ts.is_monotonic_increasing and ts.is_unique
    assert (avail >= ts).all()

    diffs_s = ts.diff().dropna().dt.total_seconds().to_numpy()
    assert np.allclose(diffs_s, expected_diff_s), (
        f"Irregular grid diffs in {parquet_rel}: {np.unique(diffs_s)}"
    )

    units = df["oxygen_unit"].dropna().astype(str).unique().tolist()
    assert units == ["mg/L"], f"Expected single unit mg/L in {parquet_rel}, got {units}"
    assert not df["is_synthetic"].fillna(False).astype(bool).any()
    assert not df["oxygen_reconstructed"].fillna(False).astype(bool).any()
    assert (pd.to_numeric(df["n_sonar_samples"], errors="coerce").fillna(0) == 0).all()


@pytest.mark.parametrize(
    ("preds_rel", "cfg_rel"),
    [
        ("results/preore_20min_predictions.parquet", "configs/preore_20min.yaml"),
        ("results/iot_5min_predictions.parquet", "configs/iot_5min.yaml"),
    ],
)
def test_highfreq_predictions_zero_embargo_violations(
    preds_rel: str,
    cfg_rel: str,
) -> None:
    preds = pd.read_parquet(ROOT / preds_rel)
    cfg = _load_yaml(ROOT / cfg_rel)
    val_start = pd.Timestamp(cfg["benchmark"]["val_start_utc"]).tz_convert("UTC")
    test_start = pd.Timestamp(cfg["benchmark"]["test_start_utc"]).tz_convert("UTC")

    origin = pd.to_datetime(preds["origin_utc"], utc=True)
    target = pd.to_datetime(preds["target_utc"], utc=True)
    split = preds["split"].astype(str)

    assert (target > origin).all(), f"Non causal target <= origin in {preds_rel}"
    assert ((split == "dev") & (target >= val_start)).sum() == 0
    assert ((split == "val") & (target >= test_start)).sum() == 0
    assert ((split == "test") & (origin < test_start)).sum() == 0
    assert preds["oxygen_unit"].dropna().astype(str).unique().tolist() == ["mg/L"]


def test_aeration_replay_offline_flag_and_bounds() -> None:
    data = _load_json(ROOT / "results" / "aeration_replay.json")
    assert data.get("is_offline_replay") is True

    thresholds = data.get("thresholds", {})
    assert len(thresholds) >= 2
    for thr_key, thr_block in thresholds.items():
        policies = thr_block.get("policies", {})
        assert "reactive_probe" in policies
        assert policies["reactive_probe"]["preemption_rate"] == 0.0
        for pol_id, pol in policies.items():
            rate = pol["preemption_rate"]
            assert 0.0 <= rate <= 1.0, f"Invalid preemption_rate {rate} for {thr_key}/{pol_id}"


def test_feeding_windows_chronological_embargo_and_intro_exclusion() -> None:
    df = pd.read_csv(ROOT / "results" / "feeding_windows.csv")
    assert len(df) == 117
    assert "excluded_intro" in set(df["split"].astype(str).unique())

    summary = _load_json(ROOT / "results" / "feeding_summary.json")
    assert summary["split_info"]["zero_overlap_verified"] is True

    for clip_id, grp in df.groupby("clip_id"):
        splits = set(grp["split"].astype(str).unique())
        assert "excluded_intro" in splits, f"Missing excluded_intro rows in {clip_id}"
        train = grp.loc[grp["split"] == "train"]
        test = grp.loc[grp["split"] == "test"]
        assert not train.empty and not test.empty
        train_end_max = float(train["window_end_s"].max())
        test_start_min = float(test["window_start_s"].min())
        gap_s = test_start_min - train_end_max
        assert gap_s >= 5.0, (
            f"Clip {clip_id} violates 5.0 s embargo (end to start gap {gap_s:.2f} s)"
        )
        overlap = set(train["second_idx"]).intersection(set(test["second_idx"]))
        assert not overlap, f"Train/test overlap detected in {clip_id}: {overlap}"


def test_anomaly_summary_and_continuous_tracks() -> None:
    summary = _load_json(ROOT / "results" / "anomaly_summary.json")
    assert summary.get("is_offline_fault_injection") is True

    base_eval = summary.get("baseline_normal_evaluation", {})
    assert base_eval.get("false_alarm_rate") == pytest.approx(0.55, abs=1e-6)
    component_counts = base_eval.get("component_alerts", {})
    if "isoforest_only_alerts" in component_counts:
        assert component_counts["isoforest_only_alerts"] == 0

    tracks = pd.read_csv(ROOT / "results" / "continuous_tracks.csv")
    assert len(tracks) == 40
    assert tracks["second_idx"].tolist() == list(range(40))
    for col in (
        "active_tracks_mean",
        "optical_flow_mean_px",
        "surface_zone_share",
        "inlet_crowding_index",
        "spatial_entropy",
        "school_dispersion_norm",
        "mad_max_z",
        "isoforest_score",
        "anomaly_score",
    ):
        assert col in tracks.columns
        assert np.isfinite(tracks[col].to_numpy(dtype=float)).all()


def test_exported_web_data_datasets_provenance_and_figures() -> None:
    data_dir = ROOT / "web" / "public" / "data"
    fig_dir = ROOT / "web" / "public" / "figures"

    datasets_payload = _load_json(data_dir / "datasets.json")
    ds_list = datasets_payload["datasets"]
    ds_ids = [d["id"] for d in ds_list]
    assert set(ds_ids) == EXPECTED_DATASETS
    assert len(ds_ids) == 5

    by_id = {d["id"]: d for d in ds_list}
    assert by_id["royer"]["independent_site"] is False
    assert "subset" in str(by_id["royer"]["overlap_note"]).lower()

    for ds_id in ("preore_20min", "iot_5min"):
        fs = _load_json(data_dir / ds_id / "forecast_series.json")
        assert fs["oxygen_unit"] == "mg/L"
        assert "horizons_min" in fs and len(fs["horizons_min"]) >= 4
        assert "horizon_labels" in fs
        for h_key, label in fs["horizon_labels"].items():
            assert "min" in label
            assert len(fs["series_by_horizon"][h_key]) > 0

    replay = _load_json(data_dir / "aeration_replay.json")
    assert replay.get("is_offline_replay") is True

    track2 = _load_json(data_dir / "track2_camera.json")
    assert "pillar_a_feeding" in track2
    assert "pillar_b_continuous_anomaly" in track2
    assert "pillar_c_cross_camera_vision" in track2
    assert track2["pillar_b_continuous_anomaly"]["is_offline_fault_injection"] is True
    assert track2["pillar_b_continuous_anomaly"]["timeline_rows"] == 40
    assert track2["pillar_a_feeding"]["window_count"] == 117

    prov = _load_json(data_dir / "provenance.json")
    assert set(prov["manifest_groups"]) == EXPECTED_MANIFEST_GROUPS
    counts = prov["manifest_group_counts"]
    assert set(counts.keys()) == EXPECTED_MANIFEST_GROUPS
    assert sum(counts.values()) == prov["total_manifest_entries"]
    exported_groups = {row["manifest_group"] for row in prov["all_manifest_entries"]}
    assert exported_groups == EXPECTED_MANIFEST_GROUPS

    pilot = _load_json(data_dir / "pilot_protocol.json")
    assert pilot.get("architecture") == "dual_track"
    assert len(pilot.get("readiness_gates", [])) >= 10

    src_pngs = {p.name for p in (ROOT / "reports" / "figures").glob("*.png")}
    dst_pngs = {p.name for p in fig_dir.glob("*.png")}
    assert src_pngs, "Expected report figures on disk"
    assert src_pngs.issubset(dst_pngs), f"Missing exported figures: {sorted(src_pngs - dst_pngs)}"
