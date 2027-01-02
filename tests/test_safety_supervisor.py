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
from src.safety.plc_interlock import (
    InterlockState,
    PlcInterlockConfig,
    PlcTickInput,
    benchmark_latency,
    evaluate_plc_interlock,
)
from src.safety.supervisor import (
    CausalSafetySupervisor,
    State,
    freshwater_raceway_config,
    marine_cage_config,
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
    assert crit["supervisor_captured"] == 6
    assert crit["naive_7_0_captured"] == 6
    assert crit["n_episodes"] == 6
    assert crit["supervisor_page_offset_ticks_mean"] == 0.0

    tw_sup = summary["preore_oxygen"]["test_window"]["supervisor"]
    assert (
        tw_sup["human_pages_per_day"]
        < summary["preore_oxygen"]["test_window"]["naive_alarms"]["8.5"]["alarm_onsets_per_day"]
    )

    assert head["silent_preemption_rate_supervisor"] > 0.69
    assert head["gifas_spurious_pages_inside_faults_supervisor"] == 0

    gaps = summary["production_readiness_gaps"]
    assert any(g["blocks_99_9_percent_zero_false_alarm_autonomy"] for g in gaps)


def test_fail_safe_critical_bypass_cold_ci() -> None:
    """Uncorroborated downward crashes page at 0 tick delay unless independently confirmed."""
    from dataclasses import replace

    base_cfg = freshwater_raceway_config()
    names = [c.name for c in base_cfg.channels]

    def base_row(exit_do: float, ent_do: float = 11.5, ent_depth: float = 0.7) -> dict[str, float]:
        row = {c: 1.0 for c in names}
        row["EXIT-ODO"] = exit_do
        row["ENTRANCE-ODO"] = ent_do
        row["EXIT-Temp"] = 15.0
        row["ENTRANCE-Temp"] = 15.0
        row["EXIT-pH"] = 7.8
        row["ENTRANCE-pH"] = 7.8
        row["EXIT-NO3"] = 1.0
        row["ENTRANCE-NO3"] = 1.0
        row["EXIT-NH4+"] = 0.5
        row["ENTRANCE-NH4+"] = 0.5
        row["EXIT-Cond"] = 140.0
        row["ENTRANCE-Cond"] = 140.0
        row["EXIT-Depth"] = 0.7
        row["ENTRANCE-Depth"] = ent_depth
        return row

    # Uncorroborated single tick step drop below 7.0 pages immediately with bypass enabled.
    sup = CausalSafetySupervisor(base_cfg)
    for i in range(15):
        sup.update(base_row(9.2 + 0.01 * (i % 3)))
    crash = sup.update(base_row(6.1))
    assert crash.state == State.TIER_2
    assert crash.page_human is True
    assert crash.reason == "fail_safe_critical_bypass"

    # Legacy bypass disabled suppresses the uncorroborated single tick step drop.
    sup_off = CausalSafetySupervisor(replace(base_cfg, fail_safe_critical_bypass=False))
    for i in range(15):
        sup_off.update(base_row(9.2 + 0.01 * (i % 3)))
    suppressed = sup_off.update(base_row(6.1))
    assert suppressed.state == State.TIER_0
    assert suppressed.page_human is False

    # Explicit maintenance lockout suppresses downward crash.
    sup_maint = CausalSafetySupervisor(base_cfg)
    for i in range(15):
        sup_maint.update(base_row(9.2 + 0.01 * (i % 3)))
    maint_dec = sup_maint.update(base_row(5.5), maintenance=True)
    assert maint_dec.state == State.TIER_0
    assert maint_dec.page_human is False

    # Healthy secondary co located probe staying safe suppresses single probe crash.
    coloc_cfg = replace(base_cfg, secondary_colocated_probe="ENTRANCE-ODO")
    sup_coloc = CausalSafetySupervisor(coloc_cfg)
    for i in range(15):
        sup_coloc.update(base_row(9.2 + 0.01 * (i % 3), ent_do=10.8 + 0.01 * (i % 3)))
    coloc_dec = sup_coloc.update(base_row(5.8, ent_do=10.82))
    assert coloc_dec.state == State.TIER_0
    assert coloc_dec.page_human is False

    # Marine salinity below 25 PSU confirms air exposure and suppresses crash page.
    sup_mar = CausalSafetySupervisor(marine_cage_config())
    for i in range(10):
        sup_mar.update({"do": 92.0 + 0.1 * (i % 2), "sal": 31.0, "temp": 12.0})
    air_dec = sup_mar.update({"do": 45.0, "sal": 1.0, "temp": 12.0})
    assert air_dec.state == State.TIER_0
    assert air_dec.page_human is False

    # Confirmed depth loss on same probe group suppresses crash page.
    sup_dep = CausalSafetySupervisor(base_cfg)
    for i in range(25):
        sup_dep.update(base_row(9.2 + 0.01 * (i % 3)))
    dep_row = base_row(5.5)
    dep_row["EXIT-Depth"] = 0.1
    dep_dec = sup_dep.update(dep_row)
    assert dep_dec.state == State.TIER_0
    assert dep_dec.page_human is False


def test_plc_interlock_voting_overrides_and_latency() -> None:
    """Layer 1 PLC interlock enforces 2oo2/1oo2 voting, hardwired trips, and < 1 ms latency."""
    cfg = PlcInterlockConfig()

    # Normal dual healthy operation.
    d_norm = evaluate_plc_interlock(
        PlcTickInput(9.2, 9.4, True, True, 8.5, True, 6.0, True, False), cfg
    )
    assert d_norm.state == InterlockState.NORMAL
    assert d_norm.emergency_interlock is False
    assert d_norm.ai_gated is False

    # Dual probe drop triggers instant emergency interlock.
    d_dual = evaluate_plc_interlock(
        PlcTickInput(6.5, 6.4, True, True, 8.5, True, 6.0, True, False), cfg
    )
    assert d_dual.state == InterlockState.TIER_2_EMERGENCY_INTERLOCK
    assert d_dual.emergency_interlock is True
    assert d_dual.delay_ticks == 0
    assert d_dual.voting_mode == "2oo2_dual_drop"

    # Single probe crash while partner and PLC utilities stay healthy isolates divergence.
    d_div = evaluate_plc_interlock(
        PlcTickInput(5.2, 9.4, True, True, 8.5, True, 6.0, True, False), cfg
    )
    assert d_div.state == InterlockState.TIER_0_PROBE_DIVERGENCE
    assert d_div.emergency_interlock is False
    assert d_div.maintenance_ticket is True
    assert d_div.suspect_probe == "probe_a"

    # Single surviving probe drop when partner is offline triggers fail safe interlock.
    d_surv_drop = evaluate_plc_interlock(
        PlcTickInput(None, 6.6, False, True, 8.5, True, 6.0, True, False), cfg
    )
    assert d_surv_drop.state == InterlockState.TIER_2_EMERGENCY_INTERLOCK
    assert d_surv_drop.emergency_interlock is True
    assert d_surv_drop.voting_mode == "1oo2_surviving_probe_drop"

    # Single surviving probe safe logs maintenance ticket without emergency alarm.
    d_surv_safe = evaluate_plc_interlock(
        PlcTickInput(None, 9.1, False, True, 8.5, True, 6.0, True, False), cfg
    )
    assert d_surv_safe.state == InterlockState.TIER_0_PROBE_DIVERGENCE
    assert d_surv_safe.emergency_interlock is False
    assert d_surv_safe.maintenance_ticket is True

    # Dual probe loss fails safe to emergency interlock.
    d_loss = evaluate_plc_interlock(
        PlcTickInput(None, float("nan"), False, False, 8.5, True, 6.0, True, False), cfg
    )
    assert d_loss.state == InterlockState.TIER_2_EMERGENCY_INTERLOCK
    assert d_loss.voting_mode == "0oo2_dual_probe_loss"

    # Hardwired PLC trips override healthy probes instantly.
    for trip_scan, expected_trip in (
        (PlcTickInput(9.5, 9.5, True, True, 0.5, True, 6.0, True, False), "pump_current_drop"),
        (PlcTickInput(9.5, 9.5, True, True, 8.5, False, 6.0, True, False), "flow_switch_open"),
        (PlcTickInput(9.5, 9.5, True, True, 8.5, True, 0.9, True, False), "lox_pressure_drop"),
        (PlcTickInput(9.5, 9.5, True, True, 8.5, True, 6.0, False, False), "aerator_power_loss"),
    ):
        d_trip = evaluate_plc_interlock(trip_scan, cfg)
        assert d_trip.state == InterlockState.TIER_2_EMERGENCY_INTERLOCK
        assert expected_trip in d_trip.active_trips
        assert d_trip.delay_ticks == 0

    # Maintenance switch suppresses probe lift but NOT hardwired utility trips.
    d_maint = evaluate_plc_interlock(
        PlcTickInput(1.0, 1.2, True, True, 8.5, True, 6.0, True, True), cfg
    )
    assert d_maint.state == InterlockState.MAINTENANCE_OVERRIDE
    assert d_maint.emergency_interlock is False
    assert d_maint.maintenance_ticket is True

    d_maint_trip = evaluate_plc_interlock(
        PlcTickInput(9.5, 9.5, True, True, 8.5, False, 6.0, True, True), cfg
    )
    assert d_maint_trip.state == InterlockState.TIER_2_EMERGENCY_INTERLOCK
    assert "flow_switch_open" in d_maint_trip.active_trips

    # Verification JSON artifact and sub millisecond latency benchmark.
    lat = benchmark_latency(n_ticks=5_000)
    assert lat["passed_under_1ms_p99"] is True
    plc_json = json.loads((RESULTS_DIR / "plc_interlock_verification.json").read_text("utf-8"))
    assert plc_json["experiment"] == "EXP-015"
    assert plc_json["is_offline_hardware_emulation"] is True
    assert plc_json["overall_passed"] is True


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
    """Web exports include safety_supervisor.json and 715 entries across 9 manifest groups."""
    bundle = json.loads((WEB_DATA_DIR / "safety_supervisor.json").read_text("utf-8"))
    provenance = json.loads((WEB_DATA_DIR / "provenance.json").read_text("utf-8"))

    assert bundle["is_offline_replay"] is True
    assert bundle["is_offline_hardware_emulation"] is True
    assert bundle["plc_interlock_verification"]["experiment"] == "EXP-015"
    assert bundle["plc_interlock_verification"]["scenarios_total"] == 20
    assert bundle["plc_interlock_verification"]["scenarios_passed"] == 20
    assert bundle["modbus_map"]["stdlib_only"] is True
    assert bundle["is_synthetic"] is False
    assert bundle["oxygen_reconstructed"] is False
    assert bundle["incident_count"] == len(bundle["incidents"])
    assert len(bundle["production_readiness_gaps"]) >= 6
    assert "iot_raw_ops" in provenance["manifest_groups"]
    assert provenance["iot_raw_ops_manifest_count"] == 3
    assert "external_validation" in provenance["manifest_groups"]
    assert provenance["external_validation_manifest_count"] == 7
    assert len(provenance["manifest_groups"]) == 9
    assert provenance["total_manifest_entries"] == 715


def test_api_safety_supervisor_health_and_all_32_figures() -> None:
    """FastAPI serves safety supervisor, industrial parity routes, health, and all 32 PNG figures."""
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    health_data = health.json()
    assert health_data["status"] == "ok"
    assert health_data["resources"]["safety_supervisor"] is True
    assert health_data["resources"]["virtual_probe"] is True
    assert health_data["resources"]["mpc_benchmark"] is True
    assert health_data["resources"]["external_validation"] is True

    resp = client.get("/api/safety-supervisor")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["is_offline_replay"] is True
    assert payload["summary"]["headline_before_after"]["fault_episodes_isolated"] == 16

    vp = client.get("/api/virtual-probe")
    assert vp.status_code == 200
    assert vp.json()["is_injected_drift_eval"] is True

    mpc = client.get("/api/mpc-benchmark")
    assert mpc.status_code == 200
    assert mpc.json()["is_closed_loop_control_simulation"] is True

    ext = client.get("/api/external-validation")
    assert ext.status_code == 200
    assert ext.json()["parquet_synthetic_rows"] == 0

    pngs = sorted(p.name for p in WEB_FIGURES_DIR.glob("*.png"))
    assert len(pngs) == 32
    for name in pngs:
        fig = client.get(f"/api/figures/{name}")
        assert fig.status_code == 200, f"Figure endpoint failed for {name}"
        assert fig.headers["content-type"] == "image/png"
