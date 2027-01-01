"""Tests for Track 1 conformal trigger frontier and Track 2 YOLOv8n v2 integration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api.server import app

RESULTS_DIR = REPO_ROOT / "results"
WEB_DATA_DIR = REPO_ROOT / "web" / "public" / "data"
WEB_FIGURES_DIR = REPO_ROOT / "web" / "public" / "figures"
TEST_START_UTC = pd.Timestamp("2020-08-25T16:20:00Z")


def test_val_predictions_strict_embargo_and_no_test_overlap() -> None:
    """Embargoed validation predictions must never cross into the test split."""
    val_path = RESULTS_DIR / "preore_20min_val_predictions.parquet"
    test_path = RESULTS_DIR / "preore_20min_predictions.parquet"
    assert val_path.is_file(), "Missing preore_20min_val_predictions.parquet"
    assert test_path.is_file(), "Missing preore_20min_predictions.parquet"

    val_df = pd.read_parquet(val_path)
    test_df = pd.read_parquet(test_path)

    val_df["target_utc"] = pd.to_datetime(val_df["target_utc"], utc=True)
    val_df["origin_utc"] = pd.to_datetime(val_df["origin_utc"], utc=True)
    test_df["origin_utc"] = pd.to_datetime(test_df["origin_utc"], utc=True)

    # Apply the exact same target embargo rule used by conformal_trigger.py.
    embargoed_val = val_df.loc[val_df["target_utc"] < TEST_START_UTC]
    assert not embargoed_val.empty
    assert embargoed_val["target_utc"].max() < TEST_START_UTC

    # Summary audit must corroborate strict embargo and zero origin overlap.
    summary = json.loads((RESULTS_DIR / "conformal_trigger_summary.json").read_text("utf-8"))
    audit = summary["embargo_audit"]
    assert pd.Timestamp(audit["val_max_target_utc"]) < TEST_START_UTC
    assert audit["origin_overlap_count"] == 0
    assert audit["val_embargoed_rows"] == len(embargoed_val)

    # Origins in val and test must be strictly disjoint.
    val_origins = set(val_df["origin_utc"].unique())
    test_origins = set(test_df["origin_utc"].unique())
    assert val_origins.isdisjoint(test_origins)


def test_conformal_summary_offline_flag_and_pareto_bounds() -> None:
    """Conformal trigger outputs declare offline replay and valid [0, 1] rate bounds."""
    summary_path = RESULTS_DIR / "conformal_trigger_summary.json"
    pareto_path = RESULTS_DIR / "conformal_pareto.csv"
    assert summary_path.is_file()
    assert pareto_path.is_file()

    summary = json.loads(summary_path.read_text("utf-8"))
    assert summary["is_offline_replay"] is True
    assert summary["pareto"]["is_offline_replay"] is True

    df = pd.read_csv(pareto_path)
    assert not df.empty
    assert (df["is_offline_replay"].astype(bool)).all()

    for col in ("val_preemption_rate", "test_preemption_rate"):
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        assert not vals.empty
        assert (vals >= 0.0).all()
        assert (vals <= 1.0).all()

    alphas = pd.to_numeric(df["alpha"], errors="coerce").dropna()
    assert (alphas > 0.0).all()
    assert (alphas <= 1.0).all()


def test_yolo_v2_zero_ts_train_leakage() -> None:
    """YOLOv8n v2 dataset audit confirms zero TS_train SHA256 or session overlaps."""
    summary_path = RESULTS_DIR / "yolo_v2_summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text("utf-8"))

    assert summary["ts_train_touched_for_training_or_tuning"] is False
    audit = summary["dataset_audit"]
    assert audit["ts_train_fingerprints_checked"] == 8
    assert audit["ts_train_leakage_violations_in_built_dataset"] == 0
    assert audit["total_ts_train_candidates_excluded"] == 0
    assert summary["zero_leakage_verified_images_checked"] == 290

    for src in audit["sources"]:
        assert src["excluded_ts_train_leakage_count"] == 0


def test_exported_provenance_and_roi_bundles() -> None:
    """Web exports include conformal_trigger.json, yolo_v2.json, and 705 manifest entries."""
    conformal = json.loads((WEB_DATA_DIR / "conformal_trigger.json").read_text("utf-8"))
    yolo = json.loads((WEB_DATA_DIR / "yolo_v2.json").read_text("utf-8"))
    provenance = json.loads((WEB_DATA_DIR / "provenance.json").read_text("utf-8"))

    assert conformal["is_offline_replay"] is True
    assert conformal["pareto_row_count"] > 0
    assert yolo["dataset_audit"]["ts_train_leakage_violations_in_built_dataset"] == 0
    assert "vision_expanded" in provenance["manifest_groups"]
    assert provenance["vision_expanded_manifest_count"] == 524
    assert provenance["total_manifest_entries"] == 705


def test_api_conformal_yolo_v2_health_and_all_26_figures() -> None:
    """FastAPI serves conformal trigger, YOLOv8n v2, health, and all 26 PNG figures."""
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    health_data = health.json()
    assert health_data["status"] == "ok"
    assert health_data["resources"]["conformal_trigger"] is True
    assert health_data["resources"]["yolo_v2"] is True

    conformal = client.get("/api/conformal-trigger")
    assert conformal.status_code == 200
    assert conformal.json()["is_offline_replay"] is True

    yolo = client.get("/api/yolo-v2")
    assert yolo.status_code == 200
    assert yolo.json()["dataset_audit"]["ts_train_leakage_violations_in_built_dataset"] == 0

    pngs = sorted(p.name for p in WEB_FIGURES_DIR.glob("*.png"))
    assert len(pngs) == 26
    for name in pngs:
        resp = client.get(f"/api/figures/{name}")
        assert resp.status_code == 200, f"Figure endpoint failed for {name}"
        assert resp.headers["content-type"] == "image/png"
