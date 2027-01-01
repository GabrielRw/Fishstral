"""Tests for the causal three layer safety supervisor and Oman 1 min ops ablation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api.server import app
from src.safety.benchmark_safety import load_iot_ops, load_preore_frame
from src.safety.supervisor import (
    CausalSafetySupervisor,
    freshwater_raceway_config,
    tank_config,
    verify_causal_invariance,
)

RESULTS_DIR = REPO_ROOT / "results"
DATA_DIR = REPO_ROOT / "data"
WEB_DATA_DIR = REPO_ROOT / "web" / "public" / "data"
WEB_FIGURES_DIR = REPO_ROOT / "web" / "public" / "figures"


def test_causal_invariance_of_safety_supervisor() -> None:
    """Decisions at ticks <= t must not change when rows strictly after t are mutated."""
    iot_frame, maint, _ = load_iot_ops(DATA_DIR / "iot_1min_ops.parquet")
    iot_slice = iot_frame.iloc[:400].copy()
    if maint is not None:
        iot_slice["maintenance"] = maint.iloc[:400].to_numpy(dtype=bool)
    iot_res = verify_causal_invariance(
        iot_slice,
        lambda: CausalSafetySupervisor(tank_config()),
        cut_indices=[80, 160, 280, 350],
        seed=42,
    )
    assert iot_res["passed"] is True
    assert iot_res["max_state_diff"] == 0
    assert iot_res["max_decision_diff"] == 0
    assert iot_res["max_truncation_diff"] == 0

    preore_raw = DATA_DIR / "raw" / "preore" / "extracted" / "PREORE_FEM_ENTRANCE-ODO.csv"
    if preore_raw.is_file():
        preore_slice = load_preore_frame().iloc[:400].copy()
        res = verify_causal_invariance(
            preore_slice,
            lambda: CausalSafetySupervisor(freshwater_raceway_config()),
            cut_indices=[80, 160, 280, 350],
            seed=42,
        )
        assert res["passed"] is True
        assert res["max_state_diff"] == 0
        assert res["max_decision_diff"] == 0
        assert res["max_truncation_diff"] == 0


def test_safety_supervisor_summary_real_fault_isolation_and_honesty() -> None:
    """EXP-014 summary isolates 16/16 real fault episodes and keeps zero ENTRANCE drift tickets."""
    summary = json.loads((RESULTS_DIR / "safety_supervisor_summary.json").read_text("utf-8"))

    assert summary["experiment"] == "EXP-014"
    assert summary["is_offline_replay"] is True
    assert summary["causal_invariance"]["passed"] is True
    assert summary["causal_invariance"]["max_state_diff"] == 0

    head = summary["headline_before_after"]
    assert head["fault_episodes_total"] == 16
    assert head["fault_episodes_isolated"] == 16
    assert head["fault_isolation_episode_recall"] == 1.0
    assert head["gifas_spurious_pages_inside_faults_supervisor"] == 0

    faults = summary["preore_faults"]
    assert faults["entrance_probe_tickets"]["entrance_no3_tickets"] == 0
    assert faults["entrance_probe_tickets"]["false_drift_tickets_on_entrance_probes"] == 0
    assert faults["odo_pair_false_drift_tickets"] == 0

    crit = summary["preore_oxygen"]["test_window"]["critical_episodes"]
    assert crit["supervisor_captured"] == 3
    assert crit["naive_7_0_captured"] == 6
    assert crit["n_episodes"] == 6

    gaps = summary["production_readiness_gaps"]
    assert any(g["blocks_99_9_percent_zero_false_alarm_autonomy"] for g in gaps)


def test_iot_1min_ops_parquet_schema_cadence_and_flags() -> None:
    """data/iot_1min_ops.parquet keeps real 1 min cadence with zero synthetic or reconstructed DO."""
    df = pd.read_parquet(DATA_DIR / "iot_1min_ops.parquet")
    required = {
        "site_id",
        "time_utc",
        "available_at_utc",
        "oxygen_value",
        "oxygen_unit",
        "oxygen_observed",
        "temperature_c",
        "ph",
        "pump_closed_flag",
        "feeding_flag",
        "water_change_flag",
        "maintenance_flag",
        "aerator_incident_flag",
        "is_synthetic",
        "oxygen_reconstructed",
    }
    assert required.issubset(set(df.columns))
    assert len(df) == 20874
    assert bool(df["is_synthetic"].any()) is False
    assert bool(df["oxygen_reconstructed"].any()) is False

    times = pd.to_datetime(df["time_utc"], utc=True).sort_values()
    diffs = times.diff().dropna().dt.total_seconds().to_numpy()
    assert np.all(diffs == 60.0)


def test_exported_safety_bundle_and_manifest_count() -> None:
    """Web exports include safety_supervisor.json and 708 entries across 8 manifest groups."""
    bundle = json.loads((WEB_DATA_DIR / "safety_supervisor.json").read_text("utf-8"))
    provenance = json.loads((WEB_DATA_DIR / "provenance.json").read_text("utf-8"))

    assert bundle["is_offline_replay"] is True
    assert bundle["is_synthetic"] is False
    assert bundle["oxygen_reconstructed"] is False
    assert bundle["incident_count"] == len(bundle["incidents"])
    assert len(bundle["production_readiness_gaps"]) >= 6
    assert "iot_raw_ops" in provenance["manifest_groups"]
    assert provenance["iot_raw_ops_manifest_count"] == 3
    assert len(provenance["manifest_groups"]) == 8
    assert provenance["total_manifest_entries"] == 708


def test_api_safety_supervisor_health_and_all_29_figures() -> None:
    """FastAPI serves safety supervisor, health, and all 29 PNG figures."""
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    health_data = health.json()
    assert health_data["status"] == "ok"
    assert health_data["resources"]["safety_supervisor"] is True

    resp = client.get("/api/safety-supervisor")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["is_offline_replay"] is True
    assert payload["summary"]["headline_before_after"]["fault_episodes_isolated"] == 16

    pngs = sorted(p.name for p in WEB_FIGURES_DIR.glob("*.png"))
    assert len(pngs) == 29
    for name in pngs:
        fig = client.get(f"/api/figures/{name}")
        assert fig.status_code == 200, f"Figure endpoint failed for {name}"
        assert fig.headers["content-type"] == "image/png"
