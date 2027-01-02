"""Tests for EXP-016 virtual third probe, 2oo3 hybrid PLC interlock, and Modbus RTU map."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.safety.modbus_map import (
    COILS,
    HOLDING_REGISTERS,
    INPUT_REGISTERS,
    decision_to_registers,
    export_register_map_dict,
    registers_to_scan,
    scan_to_registers,
)
from src.safety.plc_interlock import (
    InterlockState,
    PlcInterlockConfig,
    PlcTickInput,
    evaluate_plc_interlock,
)
from src.safety.virtual_probe import (
    _prepare_features,
    apply_cusum,
    benson_krause_do_sat_mg_l,
    calibrate_cusum,
    fit_mass_balance_params,
    load_preore_splits,
    run_anchored_ekf,
    verify_causal_invariance,
)

RESULTS_DIR = REPO_ROOT / "results"
DATA_DIR = REPO_ROOT / "data"


def test_benson_krause_freshwater_bounds() -> None:
    """Benson and Krause saturation matches physical freshwater reference values."""
    c0 = benson_krause_do_sat_mg_l(0.0)
    c10 = benson_krause_do_sat_mg_l(10.0)
    c15 = benson_krause_do_sat_mg_l(15.0)
    c20 = benson_krause_do_sat_mg_l(20.0)
    c25 = benson_krause_do_sat_mg_l(25.0)

    assert c0 == pytest.approx(14.62, abs=0.05)
    assert c10 == pytest.approx(11.29, abs=0.05)
    assert c15 == pytest.approx(10.08, abs=0.05)
    assert c20 == pytest.approx(9.09, abs=0.05)
    assert c25 == pytest.approx(8.26, abs=0.05)
    assert c0 > c10 > c15 > c20 > c25 > 0.0
    assert benson_krause_do_sat_mg_l(15.0, pressure_atm=0.5) == pytest.approx(0.5 * c15, rel=1e-9)


def test_ekf_causal_invariance_and_drift_detection_on_preore() -> None:
    """Virtual probe EKF is strictly causal and detects injected drift on tracked Preore."""
    val_start, test_start = load_preore_splits(REPO_ROOT / "configs" / "preore_20min.yaml")
    raw = pd.read_parquet(DATA_DIR / "preore_20min.parquet")
    prep = _prepare_features(raw)

    dev_df = prep[prep["time_utc"] < val_start].reset_index(drop=True)
    params = fit_mass_balance_params(dev_df, use_biomass=False, q_proc=1e-4, r_meas=1.0)
    assert 0.0 < params.jacobian_f < 1.0

    sub = prep[prep["inlet_do_ff"].notna()].copy().reset_index(drop=True)
    val_mask = ((sub["time_utc"] >= val_start) & (sub["time_utc"] < test_start)).to_numpy()
    test_mask = (sub["time_utc"] >= test_start).to_numpy()

    ekf_base = run_anchored_ekf(sub, params)
    cusum = calibrate_cusum(ekf_base["innovation"][val_mask])

    test_indices = sub.index[test_mask].to_numpy()
    mid_cut = int(test_indices[len(test_indices) // 2])
    inv = verify_causal_invariance(sub, params, cusum, cut_index=mid_cut)
    assert inv["passed"] is True
    assert inv["max_state_diff"] == 0.0

    # Inject a -1.3 mg/L 7 day biofouling ramp on test and confirm CUSUM detection.
    y_inj = sub["oxygen_value"].to_numpy().copy()
    n_ramp = min(7 * 72, len(test_indices))
    y_inj[test_indices[:n_ramp]] += [(-1.3 * i / (n_ramp - 1)) for i in range(n_ramp)]
    y_inj[test_indices[n_ramp:]] += -1.3
    ekf_inj = run_anchored_ekf(sub, params, y_override=y_inj)
    cus_inj = apply_cusum(ekf_inj["innovation"][test_indices], cusum, symmetric=False)
    assert bool(cus_inj["neg_flag"].any()) is True

    # Confirm tracked summary artifact exists with honest flags.
    summary = json.loads((RESULTS_DIR / "virtual_probe_summary.json").read_text(encoding="utf-8"))
    assert summary["experiment"] == "EXP-016"
    assert summary["is_injected_drift_eval"] is True
    assert summary["causal_invariance"]["max_state_diff"] == 0.0
    assert summary["royer_biomass_check"]["is_independent_farm"] is False
    assert summary["preore_test_drops_audit"]["separates_probe_lift_from_pump_failure"] is False


def test_plc_2oo3_hybrid_and_1oo2_virtual_audit() -> None:
    """PLC interlock runs 2oo3 hybrid voting and 1oo2 virtual audit while preserving legacy rules."""
    cfg = PlcInterlockConfig()

    # 2oo3 hybrid isolates crashing probe_a when probe_b and virtual agree safe.
    d_iso = evaluate_plc_interlock(
        PlcTickInput(5.2, 9.4, True, True, 8.5, True, 6.0, True, False, 9.3, True, False),
        cfg,
    )
    assert d_iso.state == InterlockState.TIER_0_PROBE_DIVERGENCE
    assert d_iso.voting_mode == "2oo3_hybrid"
    assert d_iso.suspect_probe == "probe_a"
    assert d_iso.emergency_interlock is False
    assert d_iso.maintenance_ticket is True

    # 2oo3 hybrid fires instant emergency interlock when 2oo3 median drops below critical.
    d_med_crit = evaluate_plc_interlock(
        PlcTickInput(6.2, 9.1, True, True, 8.5, True, 6.0, True, False, 6.4, True, False),
        cfg,
    )
    assert d_med_crit.state == InterlockState.TIER_2_EMERGENCY_INTERLOCK
    assert d_med_crit.voting_mode == "2oo3_hybrid"
    assert d_med_crit.suspect_probe == "probe_b"
    assert d_med_crit.emergency_interlock is True
    assert d_med_crit.delay_ticks == 0

    # Two agreeing critical physical probes still trip even if virtual probe reads high.
    d_dual = evaluate_plc_interlock(
        PlcTickInput(6.4, 6.5, True, True, 8.5, True, 6.0, True, False, 10.2, True, False),
        cfg,
    )
    assert d_dual.state == InterlockState.TIER_2_EMERGENCY_INTERLOCK
    assert d_dual.voting_mode == "2oo2_dual_drop"

    # 1oo2 virtual audit triggers on CUSUM drift flag or divergence >= 1.5 mg/L.
    d_audit_cusum = evaluate_plc_interlock(
        PlcTickInput(9.5, None, True, False, 8.5, True, 6.0, True, False, 9.3, True, True),
        cfg,
    )
    assert d_audit_cusum.state == InterlockState.TIER_0_PROBE_DIVERGENCE
    assert d_audit_cusum.voting_mode == "1oo2_virtual_audit"
    assert d_audit_cusum.suspect_probe == "probe_a"

    d_audit_div = evaluate_plc_interlock(
        PlcTickInput(11.4, None, True, False, 8.5, True, 6.0, True, False, 9.3, True, False),
        cfg,
    )
    assert d_audit_div.state == InterlockState.TIER_0_PROBE_DIVERGENCE
    assert d_audit_div.voting_mode == "1oo2_virtual_audit"

    # Surviving physical probe below critical still fires emergency interlock immediately.
    d_surv_crit = evaluate_plc_interlock(
        PlcTickInput(6.5, None, True, False, 8.5, True, 6.0, True, False, 9.4, True, False),
        cfg,
    )
    assert d_surv_crit.state == InterlockState.TIER_2_EMERGENCY_INTERLOCK
    assert d_surv_crit.voting_mode == "1oo2_surviving_probe_drop"

    # Virtual probe disabled preserves original 2oo2 behavior exactly.
    d_legacy = evaluate_plc_interlock(
        PlcTickInput(5.2, 9.4, True, True, 8.5, True, 6.0, True, False, 6.0, False, True),
        cfg,
    )
    assert d_legacy.state == InterlockState.TIER_0_PROBE_DIVERGENCE
    assert d_legacy.voting_mode == "2oo2_divergence_isolated"

    plc_json = json.loads(
        (RESULTS_DIR / "plc_interlock_verification.json").read_text(encoding="utf-8")
    )
    assert plc_json["is_offline_hardware_emulation"] is True
    assert plc_json["scenarios_total"] == 20
    assert plc_json["scenarios_passed"] == 20
    assert plc_json["overall_passed"] is True


def test_modbus_rtu_register_round_trip() -> None:
    """Modbus RTU / OpenPLC register helpers preserve scan and decision values cleanly."""
    assert len(INPUT_REGISTERS) == 6
    assert len(HOLDING_REGISTERS) == 5
    assert len(COILS) == 7

    scan = PlcTickInput(
        do_probe_a_mg_l=8.73,
        do_probe_b_mg_l=9.12,
        probe_a_ok=True,
        probe_b_ok=True,
        pump_current_amps=7.45,
        flow_switch_ok=True,
        lox_pressure_bar=5.82,
        aerator_power_ok=True,
        maintenance_switch_on=False,
        virtual_do_mg_l=9.05,
        virtual_do_ok=True,
        virtual_cusum_drift=True,
    )
    regs = scan_to_registers(scan)
    decoded = registers_to_scan(regs)
    assert decoded.do_probe_a_mg_l == pytest.approx(8.73, abs=0.01)
    assert decoded.do_probe_b_mg_l == pytest.approx(9.12, abs=0.01)
    assert decoded.pump_current_amps == pytest.approx(7.45, abs=0.01)
    assert decoded.lox_pressure_bar == pytest.approx(5.82, abs=0.01)
    assert decoded.virtual_do_mg_l == pytest.approx(9.05, abs=0.01)
    assert decoded.probe_a_ok is True
    assert decoded.probe_b_ok is True
    assert decoded.flow_switch_ok is True
    assert decoded.aerator_power_ok is True
    assert decoded.maintenance_switch_on is False
    assert decoded.virtual_do_ok is True
    assert decoded.virtual_cusum_drift is True

    # Invalid / missing values encode to sentinel and decode cleanly back to None.
    scan_missing = PlcTickInput(
        None, math.nan, False, False, None, False, None, True, True, None, False, False
    )
    decoded_missing = registers_to_scan(scan_to_registers(scan_missing))
    assert decoded_missing.do_probe_a_mg_l is None
    assert decoded_missing.do_probe_b_mg_l is None
    assert decoded_missing.pump_current_amps is None
    assert decoded_missing.lox_pressure_bar is None
    assert decoded_missing.virtual_do_mg_l is None
    assert decoded_missing.flow_switch_ok is False
    assert decoded_missing.maintenance_switch_on is True

    decision = evaluate_plc_interlock(
        PlcTickInput(6.2, 9.1, True, True, 8.5, True, 6.0, True, False, 6.4, True, False)
    )
    out = decision_to_registers(decision)
    assert out["holding_registers"][40001] == 2
    assert out["holding_registers"][40002] == 10
    assert out["holding_registers"][40003] == 2
    assert out["holding_registers"][40004] == (1 << 8)
    assert out["holding_registers"][40005] == 0
    assert out["coils"][1] is True
    assert out["coils"][2] is True
    assert out["coils"][3] is True
    assert out["coils"][4] is False

    spec_dict = export_register_map_dict()
    assert spec_dict["stdlib_only"] is True
    assert spec_dict["is_offline_hardware_emulation"] is True
    json.dumps(spec_dict)
