"""Unit tests for the closed loop raceway plant and Conformal MPC benchmark."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control.mpc_benchmark import (
    CONTROLLER_NAMES,
    MPC_HORIZON_MIN,
    RESULTS_JSON_PATH,
    ConformalMPCController,
    CUSUMParams,
    MPCParams,
    PIDParams,
    ScenarioSpec,
    build_scenario_arrays,
    run_episode,
)
from src.control.raceway_plant import (
    ForcingTrace,
    RacewayConfig,
    RacewayPlant,
    benson_krause_do_sat,
    load_preore_forcing,
)


def _synthetic_forcing(
    n_steps: int = 360, inlet_do: float = 12.0, temp_c: float = 15.0
) -> ForcingTrace:
    t0 = np.datetime64("2020-08-26T00:00:00", "m")
    times = t0 + np.arange(n_steps, dtype=np.int64) * np.timedelta64(1, "m")
    hours = (np.arange(n_steps, dtype=np.float64) / 60.0) % 24.0
    return ForcingTrace(
        split_name="test",
        times_utc=times,
        hour_utc=hours,
        inlet_do_mg_l=np.full(n_steps, inlet_do, dtype=np.float64),
        inlet_temp_c=np.full(n_steps, temp_c, dtype=np.float64),
        ref_exit_do_mg_l=np.full(n_steps, 9.0, dtype=np.float64),
    )


def test_benson_krause_saturation_values() -> None:
    assert benson_krause_do_sat(0.0) == pytest.approx(14.621, abs=0.01)
    assert benson_krause_do_sat(10.0) == pytest.approx(11.288, abs=0.01)
    assert benson_krause_do_sat(15.0) == pytest.approx(10.084, abs=0.01)
    assert benson_krause_do_sat(20.0) == pytest.approx(9.092, abs=0.01)
    assert benson_krause_do_sat(25.0) == pytest.approx(8.264, abs=0.01)


def test_no_imports_from_virtual_probe() -> None:
    for path in Path("src/control").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "virtual_probe" not in node.module, (
                    f"Forbidden import in {path}: {node.module}"
                )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "virtual_probe" not in alias.name, (
                        f"Forbidden import in {path}: {alias.name}"
                    )


def test_ode_stability_and_physical_bounds() -> None:
    cfg = RacewayConfig()
    for valve_cmd, flow_mult, temp_c, inlet_do in (
        (0.0, 1.0, 22.0, 6.0),
        (1.0, 1.0, 8.0, 18.0),
        (0.0, 0.05, 25.0, 5.0),
        (1.0, 0.05, 30.0, 20.0),
    ):
        forcing = _synthetic_forcing(n_steps=480, inlet_do=inlet_do, temp_c=temp_c)
        plant = RacewayPlant(
            forcing,
            cfg=cfg,
            seed=42,
            flow_multiplier=np.full(480, flow_mult, dtype=np.float64),
        )
        dos = []
        for _ in range(480):
            obs = plant.step(valve_cmd)
            assert np.isfinite(obs.true_do_mg_l)
            assert 0.0 <= obs.true_do_mg_l <= 25.0
            assert 0.0 <= obs.true_valve_act <= 1.0
            assert obs.lox_used_kg >= 0.0
            dos.append(obs.true_do_mg_l)
        assert min(dos) >= 0.0
        assert max(dos) <= 25.0


def test_deterministic_repeatability_seed_42() -> None:
    forcing = load_preore_forcing("val")
    short = ForcingTrace(
        split_name="val",
        times_utc=forcing.times_utc[:1440],
        hour_utc=forcing.hour_utc[:1440],
        inlet_do_mg_l=forcing.inlet_do_mg_l[:1440],
        inlet_temp_c=forcing.inlet_temp_c[:1440],
        ref_exit_do_mg_l=forcing.ref_exit_do_mg_l[:1440],
    )
    cfg = RacewayConfig()
    spec = ScenarioSpec(name="repeat", description="Repeatability check.")
    pid = PIDParams()
    pid_ff = PIDParams(ff_gain=0.45)
    mpc = MPCParams()
    q = np.linspace(0.05, 0.45, MPC_HORIZON_MIN)
    cusum = CUSUMParams()

    for cname in ("industrial_pid", "fishstral_conformal_mpc", "fishstral_mpc_2oo3"):
        r1 = run_episode(cname, short, spec, cfg, pid, pid_ff, mpc, q, cusum, seed=42)
        r2 = run_episode(cname, short, spec, cfg, pid, pid_ff, mpc, q, cusum, seed=42)
        assert np.array_equal(r1.true_do, r2.true_do)
        assert np.array_equal(r1.valve_cmd, r2.valve_cmd)
        assert r1.metrics["total_lox_kg"] == r2.metrics["total_lox_kg"]
        assert r1.metrics["valve_total_variation"] == r2.metrics["valve_total_variation"]


def test_mpc_strict_causality_under_future_mutation() -> None:
    n = 300
    t_cut = 150
    base_forcing = _synthetic_forcing(n_steps=n, inlet_do=12.0, temp_c=15.0)
    inlet_hi = base_forcing.inlet_do_mg_l.copy()
    inlet_lo = base_forcing.inlet_do_mg_l.copy()
    inlet_hi[t_cut + 1 :] = 22.0
    inlet_lo[t_cut + 1 :] = 0.5

    f_hi = ForcingTrace(
        split_name="test",
        times_utc=base_forcing.times_utc,
        hour_utc=base_forcing.hour_utc,
        inlet_do_mg_l=inlet_hi,
        inlet_temp_c=base_forcing.inlet_temp_c,
        ref_exit_do_mg_l=base_forcing.ref_exit_do_mg_l,
    )
    f_lo = ForcingTrace(
        split_name="test",
        times_utc=base_forcing.times_utc,
        hour_utc=base_forcing.hour_utc,
        inlet_do_mg_l=inlet_lo,
        inlet_temp_c=base_forcing.inlet_temp_c,
        ref_exit_do_mg_l=base_forcing.ref_exit_do_mg_l,
    )

    cfg = RacewayConfig()
    spec = ScenarioSpec(name="causal", description="Causality test.")
    q = np.linspace(0.05, 0.35, MPC_HORIZON_MIN)
    r_base = run_episode(
        "fishstral_mpc_2oo3",
        base_forcing,
        spec,
        cfg,
        PIDParams(),
        PIDParams(ff_gain=0.4),
        MPCParams(),
        q,
        CUSUMParams(),
        seed=42,
    )
    r_hi = run_episode(
        "fishstral_mpc_2oo3",
        f_hi,
        spec,
        cfg,
        PIDParams(),
        PIDParams(ff_gain=0.4),
        MPCParams(),
        q,
        CUSUMParams(),
        seed=42,
    )
    r_lo = run_episode(
        "fishstral_mpc_2oo3",
        f_lo,
        spec,
        cfg,
        PIDParams(),
        PIDParams(ff_gain=0.4),
        MPCParams(),
        q,
        CUSUMParams(),
        seed=42,
    )

    # All commands and states up through t_cut must be bitwise identical.
    assert np.array_equal(r_base.valve_cmd[: t_cut + 1], r_hi.valve_cmd[: t_cut + 1])
    assert np.array_equal(r_base.valve_cmd[: t_cut + 1], r_lo.valve_cmd[: t_cut + 1])
    assert np.array_equal(r_base.true_do[: t_cut + 1], r_hi.true_do[: t_cut + 1])
    assert np.array_equal(r_base.true_do[: t_cut + 1], r_lo.true_do[: t_cut + 1])


def test_layer1_emergency_plc_override_on_flow_loss() -> None:
    cfg = RacewayConfig()
    n = 120
    drop_tick = 40
    flow_mult = np.ones(n, dtype=np.float64)
    flow_mult[drop_tick : drop_tick + 45] = 0.35
    forcing = _synthetic_forcing(n_steps=n, inlet_do=12.0, temp_c=15.0)
    plant = RacewayPlant(forcing, cfg=cfg, seed=42, flow_multiplier=flow_mult)
    ctrl = ConformalMPCController(
        MPCParams(),
        cfg,
        conformal_q=np.linspace(0.05, 0.30, MPC_HORIZON_MIN),
        use_2oo3=True,
    )

    obs = plant.observe(valve_cmd=cfg.initial_valve, lox_used_kg=0.0)
    cmds = []
    for _ in range(n):
        cmd = ctrl.step(obs)
        cmds.append(cmd)
        obs = plant.step(cmd)

    # Exact 0 tick override when flow falls below 55 percent nominal.
    assert cmds[drop_tick] == 1.0
    assert all(c == 1.0 for c in cmds[drop_tick : drop_tick + 45])
    assert ctrl.plc_override_ticks >= 45


def test_2oo3_protection_against_biofouling_drift() -> None:
    cfg = RacewayConfig(ar1_sigma_mg_l_min=0.0)
    n = 2880  # 2 days fast synthetic drift test isolating biofouling response.
    forcing = _synthetic_forcing(n_steps=n, inlet_do=12.0, temp_c=15.0)
    pid = PIDParams(kp=0.5, ki=0.06, kd=0.10)
    pid_ff = PIDParams(kp=0.5, ki=0.06, kd=0.10, ff_gain=0.4)
    mpc = MPCParams()
    q = np.linspace(0.05, 0.30, MPC_HORIZON_MIN)
    cusum = CUSUMParams(
        slack_mg_l=0.22, threshold_mg_l=12.0, ekf_q_do=0.008, ekf_q_bias=0.0, ekf_r_probe=0.02
    )

    # Negative drift: Probe A drifts minus 1.2 mg/L; 2oo3 prevents LOX waste.
    neg_spec = ScenarioSpec(
        name="neg_drift",
        description="Fast negative drift test.",
        probe_a_drift_mg_l=-1.2,
        drift_start_day=0.2,
        drift_end_day=1.0,
    )
    bias_a, _, _ = build_scenario_arrays(neg_spec, n)
    assert bias_a[-1] == pytest.approx(-1.2)
    ep_pid_neg = run_episode(
        "industrial_pid", forcing, neg_spec, cfg, pid, pid_ff, mpc, q, cusum, seed=42
    )
    ep_2oo3_neg = run_episode(
        "fishstral_mpc_2oo3", forcing, neg_spec, cfg, pid, pid_ff, mpc, q, cusum, seed=42
    )
    assert ep_2oo3_neg.metrics["drift_detected_tick"] is not None
    assert ep_2oo3_neg.metrics["faulted_probe"] == "probe_a"
    assert ep_2oo3_neg.metrics["total_lox_kg"] < ep_pid_neg.metrics["total_lox_kg"] * 0.85

    # Positive drift: Probe A drifts plus 1.5 mg/L; 2oo3 prevents silent hypoxia.
    pos_spec = ScenarioSpec(
        name="pos_drift",
        description="Fast positive drift test.",
        probe_a_drift_mg_l=1.5,
        drift_start_day=0.2,
        drift_end_day=1.0,
    )
    ep_pid_pos = run_episode(
        "industrial_pid", forcing, pos_spec, cfg, pid, pid_ff, mpc, q, cusum, seed=42
    )
    ep_2oo3_pos = run_episode(
        "fishstral_mpc_2oo3", forcing, pos_spec, cfg, pid, pid_ff, mpc, q, cusum, seed=42
    )
    assert ep_2oo3_pos.metrics["drift_detected_tick"] is not None
    assert ep_2oo3_pos.metrics["faulted_probe"] == "probe_a"
    assert ep_2oo3_pos.metrics["min_do_mg_l"] > ep_pid_pos.metrics["min_do_mg_l"] + 0.8
    assert (
        ep_2oo3_pos.metrics["hypoxia_min_below_7_0"] <= ep_pid_pos.metrics["hypoxia_min_below_7_0"]
    )


def test_summary_json_schema_and_size() -> None:
    if not RESULTS_JSON_PATH.exists():
        pytest.skip("Benchmark summary JSON not generated yet.")
    size_bytes = RESULTS_JSON_PATH.stat().st_size
    assert size_bytes < 200 * 1024, f"Summary JSON too large: {size_bytes} bytes"
    data = json.loads(RESULTS_JSON_PATH.read_text(encoding="utf-8"))
    assert data["is_closed_loop_control_simulation"] is True
    assert data["seed"] == 42
    assert data["metrics"]["nominal_real_inlet"]["fishstral_mpc_2oo3"]["faulted_probe"] is None
    assert (
        data["metrics"]["probe_a_negative_biofouling"]["fishstral_mpc_2oo3"]["faulted_probe"]
        == "probe_a"
    )
    assert (
        data["metrics"]["probe_a_positive_fouling_masked_drop"]["fishstral_mpc_2oo3"][
            "faulted_probe"
        ]
        == "probe_a"
    )
    assert (
        data["metrics"]["sudden_pump_flow_loss"]["fishstral_conformal_mpc"]["plc_override_ticks"]
        >= 45
    )
    assert (
        data["metrics"]["sudden_pump_flow_loss"]["fishstral_mpc_2oo3"]["plc_override_ticks"] >= 45
    )
    for sname in (
        "nominal_real_inlet",
        "probe_a_negative_biofouling",
        "probe_a_positive_fouling_masked_drop",
        "sudden_pump_flow_loss",
    ):
        assert sname in data["metrics"]
        for cname in CONTROLLER_NAMES:
            row = data["metrics"][sname][cname]
            for key in (
                "total_lox_kg",
                "lox_savings_vs_pid_pct",
                "valve_total_variation",
                "valve_wear_reduction_vs_pid_pct",
                "hypoxia_min_below_7_0",
                "warning_min_below_8_5",
                "min_do_mg_l",
                "tracking_rmse_mg_l",
                "drift_detected_tick",
                "mean_step_ms",
                "p99_step_ms",
            ):
                assert key in row
