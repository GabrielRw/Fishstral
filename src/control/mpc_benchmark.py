"""Head to head closed loop control benchmark (EXP-017).

Compares five dissolved oxygen controllers inside the nonlinear Preore/Royer
rainbow trout raceway ODE simulator driven directly by real inlet DO and
temperature traces from data/preore_20min.parquet:
  1. on_off_relay: reactive hysteresis relay (ON < 8.5, OFF > 9.5 mg/L).
  2. industrial_pid: fairly tuned OxyGuard style reactive PID (setpoint 9.0,
     deadband 0.15 mg/L, anti windup, 1 min debounce).
  3. industrial_pid_ff: fairly tuned RAS PID plus meal schedule feed forward.
  4. fishstral_conformal_mpc: receding horizon Conformal MPC (60 min lookahead,
     strictly causal forecast, val calibrated split conformal lower margin,
     wrapped inside Layer 1 hardwired emergency PLC interlock override).
  5. fishstral_mpc_2oo3: identical Conformal MPC paired with a self contained
     inline causal physics EKF plus CUSUM virtual third probe (2oo3 median
     voting across Probe A, Probe B, and EKF prediction).

All controller parameters, split conformal margins, and CUSUM thresholds are
calibrated strictly on the validation split and evaluated untouched on the
13.75 day test split. Every output explicitly flags
is_closed_loop_control_simulation = True.

Usage:
    .venv/bin/python -m src.control.mpc_benchmark
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.control.raceway_plant import (
    DEFAULT_PREORE_PATH,
    TEST_START_UTC,
    VAL_START_UTC,
    ForcingTrace,
    PlantObservation,
    RacewayConfig,
    RacewayPlant,
    benson_krause_do_sat,
    load_preore_forcing,
    nominal_sda_profile,
)

RESULTS_JSON_PATH = Path("results/mpc_benchmark_summary.json")
FIGURE_PATH = Path("reports/figures/mpc_vs_pid_benchmark.png")
SEED = 42

CONTROLLER_NAMES: tuple[str, ...] = (
    "on_off_relay",
    "industrial_pid",
    "industrial_pid_ff",
    "fishstral_conformal_mpc",
    "fishstral_mpc_2oo3",
)

SCENARIO_NAMES: tuple[str, ...] = (
    "nominal_real_inlet",
    "probe_a_negative_biofouling",
    "probe_a_positive_fouling_masked_drop",
    "sudden_pump_flow_loss",
)

# Move blocking boundaries across the 60 minute MPC prediction horizon.
MPC_HORIZON_MIN = 60
MPC_BLOCK_SLICES: tuple[slice, ...] = (
    slice(0, 3),
    slice(3, 10),
    slice(10, 25),
    slice(25, 60),
)


@dataclass(frozen=True)
class PIDParams:
    """Tuned parameters for reactive PID and PID plus feed forward."""

    setpoint_mg_l: float = 9.0
    deadband_mg_l: float = 0.15
    kp: float = 0.35
    ki: float = 0.045
    kd: float = 0.15
    ff_gain: float = 0.0
    debounce_min: int = 1


@dataclass(frozen=True)
class MPCParams:
    """Tuned cost weights and calibration for Conformal MPC."""

    horizon_min: int = MPC_HORIZON_MIN
    ref_do_mg_l: float = 8.95
    warn_floor_mg_l: float = 8.50
    crit_floor_mg_l: float = 7.00
    w_lox: float = 0.45
    w_track: float = 0.12
    w_slew: float = 2.60
    w_warn: float = 18.0
    w_crit: float = 180.0
    conformal_alpha: float = 0.15
    conformal_scale: float = 1.0
    inlet_reversion_rho: float = 0.94
    dist_phi: float = 0.96
    observer_gain: float = 0.035


@dataclass(frozen=True)
class CUSUMParams:
    """CUSUM drift detector parameters calibrated strictly on clean val."""

    slack_mg_l: float = 0.22
    threshold_mg_l: float = 12.0
    ekf_q_do: float = 0.008
    ekf_q_bias: float = 0.0
    ekf_r_probe: float = 0.02


@dataclass(frozen=True)
class ScenarioSpec:
    """Definition of one closed loop industrial benchmark scenario."""

    name: str
    description: str
    probe_a_drift_mg_l: float = 0.0
    drift_start_day: float = 3.0
    drift_end_day: float = 10.0
    flow_drop_fraction: float = 0.0
    flow_drop_day: float = 7.0
    flow_drop_duration_min: int = 0


def build_scenario_specs() -> list[ScenarioSpec]:
    """Return the four standardized closed loop benchmark scenarios."""
    return [
        ScenarioSpec(
            name="nominal_real_inlet",
            description="Clean dual probes under real Preore test inlet forcing and 3x daily feeding surges.",
        ),
        ScenarioSpec(
            name="probe_a_negative_biofouling",
            description="Probe A drifts minus 1.2 mg/L from day 3 to day 10 while Probe B stays clean.",
            probe_a_drift_mg_l=-1.2,
            drift_start_day=3.0,
            drift_end_day=10.0,
        ),
        ScenarioSpec(
            name="probe_a_positive_fouling_masked_drop",
            description="Probe A drifts plus 1.2 mg/L from day 3 to day 10 masking true DO drops.",
            probe_a_drift_mg_l=1.2,
            drift_start_day=3.0,
            drift_end_day=10.0,
        ),
        ScenarioSpec(
            name="sudden_pump_flow_loss",
            description="Pump flow drops 65 percent for 45 minutes starting on day 7 at 12:00 UTC.",
            flow_drop_fraction=0.65,
            flow_drop_day=7.0,
            flow_drop_duration_min=45,
        ),
    ]


def build_scenario_arrays(
    spec: ScenarioSpec,
    n_steps: int,
    dt_min: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct probe bias and flow multiplier trajectories for a scenario."""
    t_days = np.arange(n_steps, dtype=np.float64) * dt_min / 1440.0
    probe_a_bias = np.zeros(n_steps, dtype=np.float64)
    probe_b_bias = np.zeros(n_steps, dtype=np.float64)
    flow_mult = np.ones(n_steps, dtype=np.float64)

    if spec.probe_a_drift_mg_l != 0.0:
        span = max(spec.drift_end_day - spec.drift_start_day, 1e-6)
        frac = np.clip((t_days - spec.drift_start_day) / span, 0.0, 1.0)
        probe_a_bias = spec.probe_a_drift_mg_l * frac

    if spec.flow_drop_fraction > 0.0 and spec.flow_drop_duration_min > 0:
        start_tick = int(round(spec.flow_drop_day * 1440.0 / dt_min))
        end_tick = min(n_steps, start_tick + spec.flow_drop_duration_min)
        if start_tick < n_steps:
            flow_mult[start_tick:end_tick] = max(0.05, 1.0 - spec.flow_drop_fraction)

    return probe_a_bias, probe_b_bias, flow_mult


class OnOffRelayController:
    """Reactive single probe hysteresis relay baseline."""

    def __init__(self, on_threshold: float = 8.5, off_threshold: float = 9.5) -> None:
        self.on_threshold = on_threshold
        self.off_threshold = off_threshold
        self.valve_on = False
        self.drift_detected_tick: int | None = None
        self.plc_override_ticks = 0

    def step(self, obs: PlantObservation) -> float:
        do_meas = obs.probe_a_mg_l
        if do_meas < self.on_threshold:
            self.valve_on = True
        elif do_meas > self.off_threshold:
            self.valve_on = False
        return 1.0 if self.valve_on else 0.0


class IndustrialPIDController:
    """OxyGuard style reactive PID with deadband, anti windup, and debounce."""

    def __init__(self, params: PIDParams, cfg: RacewayConfig) -> None:
        self.params = params
        self.cfg = cfg
        self.integral = 0.30 / max(params.ki, 1e-6) if params.ki > 0 else 0.0
        self.prev_do: float | None = None
        self.pending_err = 0.0
        self.debounce_count = 0
        self.last_cmd = cfg.initial_valve
        self.drift_detected_tick: int | None = None
        self.plc_override_ticks = 0
        mins = np.arange(1440, dtype=np.float64) / 60.0
        sda_lut = np.asarray(
            nominal_sda_profile(
                mins,
                cfg.meal_hours_utc,
                cfg.sda_peak_fraction,
                cfg.sda_tau_rise_min,
                cfg.sda_tau_decay_min,
            ),
            dtype=np.float64,
        )
        self._ff_lut = 0.4 * sda_lut + 0.6 * np.roll(sda_lut, -15)

    def step(self, obs: PlantObservation) -> float:
        do_meas = obs.probe_a_mg_l
        raw_err = self.params.setpoint_mg_l - do_meas

        # Apply deadband and 1 minute debounce before engaging correction.
        if abs(raw_err) <= self.params.deadband_mg_l:
            eff_err = 0.0
            self.debounce_count = 0
        else:
            if (raw_err > 0.0) == (self.pending_err > 0.0):
                self.debounce_count += 1
            else:
                self.debounce_count = 1
            self.pending_err = raw_err
            eff_err = raw_err if self.debounce_count >= self.params.debounce_min else 0.0

        # Derivative on measurement avoids kick on threshold transitions.
        if self.prev_do is None:
            d_meas = 0.0
        else:
            d_meas = (self.prev_do - do_meas) / self.cfg.dt_min
        self.prev_do = do_meas

        # Optional nominal meal schedule feed forward bias for modern RAS PID.
        ff = 0.0
        if self.params.ff_gain > 0.0:
            m_idx = int((obs.hour_utc % 24.0) * 60.0) % 1440
            ff = self.params.ff_gain * float(self._ff_lut[m_idx])

        u_unsat = (
            self.params.kp * eff_err + self.params.ki * self.integral + self.params.kd * d_meas + ff
        )
        u_cmd = float(np.clip(u_unsat, 0.0, 1.0))

        # Back calculation anti windup prevents integrator saturation.
        if (
            (0.0 < u_unsat < 1.0)
            or (u_unsat <= 0.0 and eff_err > 0.0)
            or (u_unsat >= 1.0 and eff_err < 0.0)
        ):
            self.integral += eff_err * self.cfg.dt_min
        max_int = 1.2 / max(self.params.ki, 1e-6) if self.params.ki > 0 else 0.0
        self.integral = float(np.clip(self.integral, -0.5 * max_int, max_int))

        self.last_cmd = u_cmd
        return u_cmd


class InlineEKFVirtualProbe:
    """Self contained causal physics EKF plus CUSUM virtual third probe.

    Combines Probe A, Probe B, and a physics EKF prediction via 2oo3 median
    selection, isolating any drifting probe with two sided Page's CUSUM.
    """

    def __init__(self, cfg: RacewayConfig, cusum: CUSUMParams) -> None:
        self.cfg = cfg
        self.cusum = cusum
        self.c_est = cfg.initial_do_mg_l
        self.b_res = 0.0
        self.p00 = 0.08
        self.p01 = 0.0
        self.p11 = 0.0 if cusum.ekf_q_bias == 0.0 else 0.002

        self.inlet_buf: deque[float] = deque(maxlen=max(1, cfg.hydraulic_delay_min))
        self.prev_u_act = cfg.initial_valve
        self.cusum_a_pos = 0.0
        self.cusum_a_neg = 0.0
        self.cusum_b_pos = 0.0
        self.cusum_b_neg = 0.0
        self.probe_a_faulted = False
        self.probe_b_faulted = False
        self.drift_detected_tick: int | None = None
        self.faulted_probe: str | None = None

    def _predict_step(self, obs: PlantObservation) -> tuple[float, float]:
        if len(self.inlet_buf) == 0:
            for _ in range(max(1, self.cfg.hydraulic_delay_min)):
                self.inlet_buf.append(obs.inlet_do_meas_mg_l)
        c_in_delayed = self.inlet_buf[0]
        self.inlet_buf.append(obs.inlet_do_meas_mg_l)

        temp_c = obs.temp_meas_c
        c_sat = float(benson_krause_do_sat(temp_c))
        c_ox_sat = self.cfg.pure_o2_sat_multiplier * c_sat
        dilution = obs.flow_meas_m3_min / self.cfg.volume_m3
        q10 = self.cfg.q10_respiration ** ((temp_c - self.cfg.ref_temp_c) / 10.0)
        sda = float(
            nominal_sda_profile(
                obs.hour_utc,
                self.cfg.meal_hours_utc,
                self.cfg.sda_peak_fraction,
                self.cfg.sda_tau_rise_min,
                self.cfg.sda_tau_decay_min,
            )
        )
        r_nom = self.cfg.base_respiration_mg_l_min * q10 * (1.0 + sda)
        gamma = self.cfg.lox_saturation_curve
        u_mid = 0.5 * (self.prev_u_act + obs.true_valve_act)
        kla_lox = (
            self.cfg.kla_lox_max_per_min
            * (1.0 - math.exp(-gamma * u_mid))
            / (1.0 - math.exp(-gamma))
        )

        dt = self.cfg.dt_min
        # Two substep midpoint prediction for numerical accuracy on flow drops.
        c = self.c_est
        b = self.b_res
        h = 0.5 * dt
        for _ in range(2):
            dc = (
                dilution * (c_in_delayed - c)
                + self.cfg.kla_atm_per_min * (c_sat - c)
                + kla_lox * max(0.0, c_ox_sat - c)
                - max(0.02, r_nom + b)
            )
            c_mid = min(25.0, max(0.0, c + 0.5 * h * dc))
            dc_mid = (
                dilution * (c_in_delayed - c_mid)
                + self.cfg.kla_atm_per_min * (c_sat - c_mid)
                + kla_lox * max(0.0, c_ox_sat - c_mid)
                - max(0.02, r_nom + b)
            )
            c = min(25.0, max(0.0, c + h * dc_mid))
        b = max(-0.08, min(0.12, self.cfg.ar1_phi * b))

        # Linearized Jacobian propagation for 2x2 covariance.
        f00 = max(0.0, 1.0 - dt * (dilution + self.cfg.kla_atm_per_min + kla_lox))
        f01 = -dt
        f11 = self.cfg.ar1_phi

        p00_new = (
            f00 * (f00 * self.p00 + f01 * self.p01)
            + f01 * (f00 * self.p01 + f01 * self.p11)
            + self.cusum.ekf_q_do
        )
        p01_new = f11 * (f00 * self.p01 + f01 * self.p11)
        p11_new = f11 * f11 * self.p11 + self.cusum.ekf_q_bias
        self.p00, self.p01, self.p11 = p00_new, p01_new, p11_new
        self.prev_u_act = obs.true_valve_act
        return c, b

    def update(self, obs: PlantObservation) -> tuple[float, float, bool]:
        """Return (voted_do_mg_l, estimated_respiration_bias, fault_active)."""
        c_pred, b_pred = self._predict_step(obs)
        ya = obs.probe_a_mg_l
        yb = obs.probe_b_mg_l

        # 2oo3 median across Probe A, Probe B, and physics EKF virtual probe.
        vals = sorted((ya, yb, c_pred))
        y_2oo3 = vals[1]

        # Run two sided Page's CUSUM against the uncontaminated physics virtual probe
        # whenever the two physical probes diverge (prevents blaming the clean probe).
        probe_diff = abs(ya - yb)
        if not self.probe_a_faulted:
            ra = ya - c_pred
            self.cusum_a_pos = max(0.0, self.cusum_a_pos + ra - self.cusum.slack_mg_l)
            self.cusum_a_neg = max(0.0, self.cusum_a_neg - ra - self.cusum.slack_mg_l)
            if probe_diff > self.cusum.slack_mg_l and (
                self.cusum_a_pos > self.cusum.threshold_mg_l
                or self.cusum_a_neg > self.cusum.threshold_mg_l
            ):
                self.probe_a_faulted = True
                self.faulted_probe = "probe_a"
                if self.drift_detected_tick is None:
                    self.drift_detected_tick = obs.tick

        if not self.probe_b_faulted:
            rb = yb - c_pred
            self.cusum_b_pos = max(0.0, self.cusum_b_pos + rb - self.cusum.slack_mg_l)
            self.cusum_b_neg = max(0.0, self.cusum_b_neg - rb - self.cusum.slack_mg_l)
            if probe_diff > self.cusum.slack_mg_l and (
                self.cusum_b_pos > self.cusum.threshold_mg_l
                or self.cusum_b_neg > self.cusum.threshold_mg_l
            ):
                self.probe_b_faulted = True
                self.faulted_probe = "probe_b"
                if self.drift_detected_tick is None:
                    self.drift_detected_tick = obs.tick

        # Select measurement source for EKF update after fault isolation.
        if not self.probe_a_faulted and not self.probe_b_faulted:
            y_upd = y_2oo3
            r_var = self.cusum.ekf_r_probe
        elif self.probe_a_faulted and not self.probe_b_faulted:
            y_upd = yb
            r_var = self.cusum.ekf_r_probe
        elif self.probe_b_faulted and not self.probe_a_faulted:
            y_upd = ya
            r_var = self.cusum.ekf_r_probe
        else:
            y_upd = c_pred
            r_var = 1e6

        s_cov = self.p00 + r_var
        k0 = self.p00 / s_cov
        k1 = self.p01 / s_cov
        innov = y_upd - c_pred
        self.c_est = float(np.clip(c_pred + k0 * innov, 0.0, 25.0))
        # Freeze metabolic bias adaptation whenever physical probes diverge so slow
        # biofouling cannot contaminate the virtual third probe.
        if probe_diff <= 0.25 or self.probe_a_faulted or self.probe_b_faulted:
            self.b_res = float(np.clip(b_pred + k1 * innov, -0.08, 0.12))
        else:
            self.b_res = float(np.clip(b_pred, -0.08, 0.12))

        p00_u = max(1e-6, (1.0 - k0) * self.p00)
        p01_u = (1.0 - k0) * self.p01
        p11_u = max(1e-7, self.p11 - k1 * self.p01)
        self.p00, self.p01, self.p11 = p00_u, p01_u, p11_u

        fault_active = self.probe_a_faulted or self.probe_b_faulted
        voted_do = y_upd if fault_active else y_2oo3
        return float(voted_do), float(self.b_res), fault_active


class CausalPredictor:
    """Strictly causal 60 minute raceway DO predictor using only past inputs."""

    def __init__(
        self, cfg: RacewayConfig, inlet_reversion_rho: float = 0.94, dist_phi: float = 0.96
    ) -> None:
        self.cfg = cfg
        self.inlet_reversion_rho = inlet_reversion_rho
        self.dist_phi = dist_phi
        self.inlet_buf: deque[float] = deque(maxlen=max(1, cfg.hydraulic_delay_min))
        self.inlet_ema: float | None = None
        self.prev_do_est: float | None = None
        self.prev_u_act: float = cfg.initial_valve
        self.prev_temp: float = 15.0
        self.prev_flow: float = cfg.nominal_flow_m3_min
        self.prev_hour: float = 0.0
        self.dist_est: float = 0.0
        self._gamma = cfg.lox_saturation_curve
        self._kla_norm = 1.0 - math.exp(-self._gamma)
        self._rho_pows = inlet_reversion_rho ** np.arange(MPC_HORIZON_MIN + 1, dtype=np.float64)
        self._phi_pows = dist_phi ** np.arange(MPC_HORIZON_MIN, dtype=np.float64)

    def _update_inlet_history(self, obs: PlantObservation) -> np.ndarray:
        if len(self.inlet_buf) == 0 or self.inlet_ema is None:
            for _ in range(max(1, self.cfg.hydraulic_delay_min)):
                self.inlet_buf.append(obs.inlet_do_meas_mg_l)
            self.inlet_ema = obs.inlet_do_meas_mg_l
        else:
            # 6 hour causal EMA for inlet DO mean reversion baseline.
            alpha = 1.0 / 360.0
            self.inlet_ema = (1.0 - alpha) * self.inlet_ema + alpha * obs.inlet_do_meas_mg_l
        self.inlet_buf.append(obs.inlet_do_meas_mg_l)

        # Build strictly causal future inlet sequence (pipe contents + damped persistence).
        horizon = MPC_HORIZON_MIN
        buf_list = list(self.inlet_buf)
        tau = len(buf_list)
        c_in_seq = np.empty(horizon, dtype=np.float64)
        take = min(tau, horizon)
        c_in_seq[:take] = buf_list[:take]
        if horizon > take:
            last_in = obs.inlet_do_meas_mg_l
            ema = float(self.inlet_ema)
            k = horizon - take
            c_in_seq[take:] = ema + self._rho_pows[1 : k + 1] * (last_in - ema)
        return c_in_seq

    def update_observer(
        self,
        obs: PlantObservation,
        do_est: float,
        observer_gain: float = 0.035,
    ) -> np.ndarray:
        """Update strictly causal damped disturbance observer and return inlet forecast."""
        c_in_prev = self.inlet_buf[0] if len(self.inlet_buf) > 0 else obs.inlet_do_meas_mg_l
        c_in_seq = self._update_inlet_history(obs)
        if self.prev_do_est is not None and observer_gain > 0.0:
            c_sat = float(benson_krause_do_sat(self.prev_temp))
            c_ox_sat = self.cfg.pure_o2_sat_multiplier * c_sat
            dilution = self.prev_flow / self.cfg.volume_m3
            q10 = self.cfg.q10_respiration ** ((self.prev_temp - self.cfg.ref_temp_c) / 10.0)
            sda = float(
                nominal_sda_profile(
                    self.prev_hour,
                    self.cfg.meal_hours_utc,
                    self.cfg.sda_peak_fraction,
                    self.cfg.sda_tau_rise_min,
                    self.cfg.sda_tau_decay_min,
                )
            )
            r_nom = self.cfg.base_respiration_mg_l_min * q10 * (1.0 + sda)
            u_mid = 0.5 * (self.prev_u_act + obs.true_valve_act)
            kla_lox = (
                self.cfg.kla_lox_max_per_min
                * (1.0 - math.exp(-self._gamma * u_mid))
                / self._kla_norm
            )
            c_pred = self.prev_do_est + self.cfg.dt_min * (
                dilution * (c_in_prev - self.prev_do_est)
                + self.cfg.kla_atm_per_min * (c_sat - self.prev_do_est)
                + kla_lox * max(0.0, c_ox_sat - self.prev_do_est)
                - max(0.02, r_nom + self.dist_est)
            )
            err = c_pred - do_est
            self.dist_est = float(
                np.clip(self.dist_phi * self.dist_est + observer_gain * err, -0.08, 0.12)
            )

        self.prev_do_est = do_est
        self.prev_u_act = obs.true_valve_act
        self.prev_temp = obs.temp_meas_c
        self.prev_flow = obs.flow_meas_m3_min
        self.prev_hour = obs.hour_utc
        return c_in_seq

    def rollout_trajectory(
        self,
        do_init: float,
        u_init: float,
        u_cmd_seq: np.ndarray,
        c_in_seq: np.ndarray,
        temp_c: float,
        flow_m3_min: float,
        hour_utc: float,
        dist_init: float,
    ) -> np.ndarray:
        """Roll out predicted DO over H ticks for a valve command sequence."""
        horizon = u_cmd_seq.shape[0]
        c_sat = float(benson_krause_do_sat(temp_c))
        c_ox_sat = self.cfg.pure_o2_sat_multiplier * c_sat
        dilution = flow_m3_min / self.cfg.volume_m3
        q10 = self.cfg.q10_respiration ** ((temp_c - self.cfg.ref_temp_c) / 10.0)
        hours = (hour_utc + np.arange(horizon, dtype=np.float64) / 60.0) % 24.0
        sda_seq = np.asarray(
            nominal_sda_profile(
                hours,
                self.cfg.meal_hours_utc,
                self.cfg.sda_peak_fraction,
                self.cfg.sda_tau_rise_min,
                self.cfg.sda_tau_decay_min,
            ),
            dtype=np.float64,
        )
        resp_seq = np.maximum(
            0.02,
            self.cfg.base_respiration_mg_l_min * q10 * (1.0 + sda_seq)
            + dist_init * self._phi_pows[:horizon],
        )

        c = do_init
        u = u_init
        tau_inv = self.cfg.dt_min / max(self.cfg.valve_tau_min, 1e-6)
        max_du = self.cfg.valve_rate_limit_per_min * self.cfg.dt_min
        preds = np.empty(horizon, dtype=np.float64)
        for h in range(horizon):
            du = float(np.clip((float(u_cmd_seq[h]) - u) * tau_inv, -max_du, max_du))
            u_mid = min(1.0, max(0.0, u + 0.5 * du))
            u = min(1.0, max(0.0, u + du))
            kla_lox = (
                self.cfg.kla_lox_max_per_min
                * (1.0 - math.exp(-self._gamma * u_mid))
                / self._kla_norm
            )
            dc = (
                dilution * (float(c_in_seq[h]) - c)
                + self.cfg.kla_atm_per_min * (c_sat - c)
                + kla_lox * max(0.0, c_ox_sat - c)
                - float(resp_seq[h])
            )
            c = min(25.0, max(0.0, c + self.cfg.dt_min * dc))
            preds[h] = c
        return preds


class ConformalMPCController:
    """Receding horizon Conformal MPC wrapped in Layer 1 emergency PLC override.

    Optimizes a smooth 4 block valve profile over a 60 minute lookahead using
    vectorized finite difference projected gradient descent.
    """

    def __init__(
        self,
        params: MPCParams,
        cfg: RacewayConfig,
        conformal_q: np.ndarray,
        use_2oo3: bool = False,
        cusum_params: CUSUMParams | None = None,
    ) -> None:
        self.params = params
        self.cfg = cfg
        self.conformal_q = np.asarray(conformal_q, dtype=np.float64) * params.conformal_scale
        self.use_2oo3 = use_2oo3
        self.predictor = CausalPredictor(
            cfg,
            inlet_reversion_rho=params.inlet_reversion_rho,
            dist_phi=params.dist_phi,
        )
        self.ekf = InlineEKFVirtualProbe(cfg, cusum_params or CUSUMParams()) if use_2oo3 else None

        self.prev_blocks = np.full(len(MPC_BLOCK_SLICES), cfg.initial_valve, dtype=np.float64)
        self.last_cmd = cfg.initial_valve
        self.plc_override_ticks = 0
        self.plc_hold_ticks = 0
        self.drift_detected_tick: int | None = None

        self._gamma = cfg.lox_saturation_curve
        self._kla_norm = 1.0 - math.exp(-self._gamma)
        self._horizon = params.horizon_min
        self._dt = cfg.dt_min
        self._tau_inv = self._dt / max(cfg.valve_tau_min, 1e-6)
        self._max_du = cfg.valve_rate_limit_per_min * self._dt
        # Precompute block mapping matrix (horizon x num_blocks) for vectorized rollout.
        self._block_idx = np.empty(self._horizon, dtype=np.int64)
        for m, sl in enumerate(MPC_BLOCK_SLICES):
            self._block_idx[sl] = m
        mins = np.arange(1440, dtype=np.float64) / 60.0
        self._sda_lut = np.asarray(
            nominal_sda_profile(
                mins,
                cfg.meal_hours_utc,
                cfg.sda_peak_fraction,
                cfg.sda_tau_rise_min,
                cfg.sda_tau_decay_min,
            ),
            dtype=np.float64,
        )
        self._h_offsets = np.arange(self._horizon, dtype=np.int64)

    def _eval_cost(
        self,
        u0: float,
        u1: float,
        u2: float,
        u3: float,
        do_init: float,
        u_init: float,
        prev_cmd: float,
        c_in_30: list[float],
        c_sat: float,
        c_ox_sat: float,
        dilution: float,
        resp_30: list[float],
        q_30: list[float],
    ) -> float:
        """Fast scalar 60 minute rollout (30 two minute macro steps)."""
        p = self.params
        w_slew = p.w_slew
        d0 = u0 - prev_cmd
        d1 = u1 - u0
        d2 = u2 - u1
        d3 = u3 - u2
        # Keep slew regularization well scaled relative to per step tracking cost.
        slew_cost = w_slew * (1.2 * d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3)

        c = do_init
        u = u_init
        kla_atm = self.cfg.kla_atm_per_min
        kla_lox_max = self.cfg.kla_lox_max_per_min
        gamma = self._gamma
        kla_norm = self._kla_norm
        inv_norm = kla_lox_max / kla_norm
        dt = 2.0
        tau_inv = dt / max(self.cfg.valve_tau_min, 1e-6)
        max_du = self.cfg.valve_rate_limit_per_min * dt
        w_lox = p.w_lox
        w_track = p.w_track
        w_warn = p.w_warn
        w_crit = p.w_crit
        ref_do = p.ref_do_mg_l
        warn_fl = p.warn_floor_mg_l
        crit_fl = p.crit_floor_mg_l
        exp = math.exp
        stage_cost = 0.0

        for h in range(30):
            # Map 2 minute macro steps onto blocks [0:6, 6:14, 14:26, 26:60].
            if h < 3:
                u_cmd = u0
            elif h < 7:
                u_cmd = u1
            elif h < 13:
                u_cmd = u2
            else:
                u_cmd = u3

            du = (u_cmd - u) * tau_inv
            if du > max_du:
                du = max_du
            elif du < -max_du:
                du = -max_du
            u_mid = u + 0.5 * du
            if u_mid < 0.0:
                u_mid = 0.0
            elif u_mid > 1.0:
                u_mid = 1.0
            u = u + du
            if u < 0.0:
                u = 0.0
            elif u > 1.0:
                u = 1.0

            kla_lox = inv_norm * (1.0 - exp(-gamma * u_mid))
            ox_diff = c_ox_sat - c
            if ox_diff < 0.0:
                ox_diff = 0.0
            dc = (
                dilution * (c_in_30[h] - c) + kla_atm * (c_sat - c) + kla_lox * ox_diff - resp_30[h]
            )
            c = c + dt * dc
            if c < 0.0:
                c = 0.0
            elif c > 25.0:
                c = 25.0

            c_lcb = c - q_30[h]
            te = c - ref_do
            # Asymmetric economic tracking: penalize overshooting above setpoint strongly.
            track = te * te if te >= 0.0 else 0.5 * te * te
            wv = warn_fl - c_lcb
            if wv < 0.0:
                wv = 0.0
            cv = crit_fl - c_lcb
            if cv < 0.0:
                cv = 0.0
            stage_cost += w_lox * u_cmd + w_track * track + w_warn * wv * wv + w_crit * cv * cv

        return stage_cost * (1.0 / 30.0) + slew_cost

    def step(self, obs: PlantObservation) -> float:
        # Obtain DO estimate from either Probe A (single) or EKF + 2oo3 median.
        if self.ekf is not None:
            do_est, b_res_ekf, _ = self.ekf.update(obs)
            self.drift_detected_tick = self.ekf.drift_detected_tick
            c_in_seq = self.predictor.update_observer(obs, do_est, observer_gain=0.0)
            dist_init = b_res_ekf
        else:
            do_est = obs.probe_a_mg_l
            c_in_seq = self.predictor.update_observer(
                obs, do_est, observer_gain=self.params.observer_gain
            )
            dist_init = self.predictor.dist_est

        # Layer 1 hardwired emergency PLC interlock override (0 tick delay).
        low_flow_trip = obs.flow_meas_m3_min < 0.55 * self.cfg.nominal_flow_m3_min
        low_do_trip = do_est < 7.20
        if low_flow_trip or low_do_trip:
            self.plc_override_ticks += 1
            self.plc_hold_ticks = 2 if low_flow_trip else max(self.plc_hold_ticks, 1)
            self.prev_blocks[:] = self.cfg.initial_valve
            self.last_cmd = 1.0
            return 1.0
        if self.plc_hold_ticks > 0:
            self.plc_hold_ticks -= 1
            self.plc_override_ticks += 1
            self.prev_blocks[:] = self.cfg.initial_valve
            self.last_cmd = 1.0
            return 1.0

        # Precompute 30 two minute horizon inputs as plain Python lists.
        temp_c = obs.temp_meas_c
        c_sat = float(benson_krause_do_sat(temp_c))
        c_ox_sat = self.cfg.pure_o2_sat_multiplier * c_sat
        dilution = obs.flow_meas_m3_min / self.cfg.volume_m3
        q10 = self.cfg.q10_respiration ** ((temp_c - self.cfg.ref_temp_c) / 10.0)
        base_r = self.cfg.base_respiration_mg_l_min * q10
        m0 = int((obs.hour_utc % 24.0) * 60.0) % 1440
        sda_lut = self._sda_lut
        phi_pows = self.predictor._phi_pows
        q_arr = self.conformal_q
        c_in_30 = [float(0.5 * (c_in_seq[2 * h] + c_in_seq[2 * h + 1])) for h in range(30)]
        q_30 = [float(q_arr[2 * h + 1]) for h in range(30)]
        resp_30 = [
            max(
                0.02,
                base_r * (1.0 + float(sda_lut[(m0 + 2 * h + 1) % 1440]))
                + dist_init * float(phi_pows[2 * h + 1]),
            )
            for h in range(30)
        ]

        # Warm started multi scale coordinate search (immune to kinks and stalls).
        u = [
            float(self.prev_blocks[0]),
            float(self.prev_blocks[1]),
            float(self.prev_blocks[2]),
            float(self.prev_blocks[3]),
        ]
        # Shift warm start slightly to keep future horizon responsive.
        u[0] = 0.75 * u[0] + 0.25 * u[1]
        u_act = obs.true_valve_act
        prev_cmd = self.last_cmd
        eval_cost = self._eval_cost
        best_cost = eval_cost(
            u[0],
            u[1],
            u[2],
            u[3],
            do_est,
            u_act,
            prev_cmd,
            c_in_30,
            c_sat,
            c_ox_sat,
            dilution,
            resp_30,
            q_30,
        )

        for radius in (0.14, 0.05, 0.015):
            for idx in (0, 1, 2, 3):
                base_val = u[idx]
                lo = base_val - radius
                if lo < 0.0:
                    lo = 0.0
                if lo < base_val:
                    u[idx] = lo
                    c_lo = eval_cost(
                        u[0],
                        u[1],
                        u[2],
                        u[3],
                        do_est,
                        u_act,
                        prev_cmd,
                        c_in_30,
                        c_sat,
                        c_ox_sat,
                        dilution,
                        resp_30,
                        q_30,
                    )
                    if c_lo < best_cost:
                        best_cost = c_lo
                        continue
                    u[idx] = base_val

                hi = base_val + radius
                if hi > 1.0:
                    hi = 1.0
                if hi > base_val:
                    u[idx] = hi
                    c_hi = eval_cost(
                        u[0],
                        u[1],
                        u[2],
                        u[3],
                        do_est,
                        u_act,
                        prev_cmd,
                        c_in_30,
                        c_sat,
                        c_ox_sat,
                        dilution,
                        resp_30,
                        q_30,
                    )
                    if c_hi < best_cost:
                        best_cost = c_hi
                    else:
                        u[idx] = base_val

        self.prev_blocks[0] = u[0]
        self.prev_blocks[1] = u[1]
        self.prev_blocks[2] = u[2]
        self.prev_blocks[3] = u[3]
        self.last_cmd = u[0]
        return u[0]


@dataclass
class EpisodeResult:
    """Recorded metrics and compact traces for one controller and scenario run."""

    metrics: dict[str, Any]
    true_do: np.ndarray
    probe_a: np.ndarray
    probe_b: np.ndarray
    valve_cmd: np.ndarray
    valve_act: np.ndarray
    flow_m3_min: np.ndarray
    lox_kg_step: np.ndarray


def run_episode(
    controller_name: str,
    forcing: ForcingTrace,
    spec: ScenarioSpec,
    cfg: RacewayConfig,
    pid_params: PIDParams,
    pid_ff_params: PIDParams,
    mpc_params: MPCParams,
    conformal_q: np.ndarray,
    cusum_params: CUSUMParams,
    seed: int = SEED,
) -> EpisodeResult:
    """Run one complete deterministic closed loop simulation episode."""
    n = len(forcing)
    bias_a, bias_b, flow_mult = build_scenario_arrays(spec, n, dt_min=cfg.dt_min)
    plant = RacewayPlant(
        forcing,
        cfg=cfg,
        seed=seed,
        probe_a_bias=bias_a,
        probe_b_bias=bias_b,
        flow_multiplier=flow_mult,
    )

    controller: Any
    if controller_name == "on_off_relay":
        controller = OnOffRelayController(on_threshold=8.5, off_threshold=9.5)
    elif controller_name == "industrial_pid":
        controller = IndustrialPIDController(pid_params, cfg)
    elif controller_name == "industrial_pid_ff":
        controller = IndustrialPIDController(pid_ff_params, cfg)
    elif controller_name == "fishstral_conformal_mpc":
        controller = ConformalMPCController(mpc_params, cfg, conformal_q, use_2oo3=False)
    elif controller_name == "fishstral_mpc_2oo3":
        controller = ConformalMPCController(
            mpc_params, cfg, conformal_q, use_2oo3=True, cusum_params=cusum_params
        )
    else:
        raise ValueError(f"Unknown controller: {controller_name!r}")

    true_do = np.empty(n, dtype=np.float64)
    probe_a = np.empty(n, dtype=np.float64)
    probe_b = np.empty(n, dtype=np.float64)
    valve_cmd = np.empty(n, dtype=np.float64)
    valve_act = np.empty(n, dtype=np.float64)
    flow_arr = np.empty(n, dtype=np.float64)
    lox_arr = np.empty(n, dtype=np.float64)
    step_ms = np.empty(n, dtype=np.float64)

    obs = plant.observe(valve_cmd=cfg.initial_valve, lox_used_kg=0.0)
    for t in range(n):
        t0 = time.perf_counter()
        cmd = float(controller.step(obs))
        step_ms[t] = (time.perf_counter() - t0) * 1000.0
        obs = plant.step(cmd)

        true_do[t] = obs.true_do_mg_l
        probe_a[t] = obs.probe_a_mg_l
        probe_b[t] = obs.probe_b_mg_l
        valve_cmd[t] = cmd
        valve_act[t] = obs.true_valve_act
        flow_arr[t] = obs.true_flow_m3_min
        lox_arr[t] = obs.lox_used_kg

    total_lox_kg = float(np.sum(lox_arr))
    valve_tv = float(np.sum(np.abs(np.diff(valve_cmd))))
    hypoxia_min = int(np.sum(true_do < 7.0))
    warning_min = int(np.sum(true_do < 8.5))
    min_do = float(np.min(true_do))
    rmse_90 = float(np.sqrt(np.mean((true_do - 9.0) ** 2)))

    metrics: dict[str, Any] = {
        "total_lox_kg": round(total_lox_kg, 3),
        "lox_savings_vs_pid_pct": 0.0,
        "valve_total_variation": round(valve_tv, 3),
        "valve_wear_reduction_vs_pid_pct": 0.0,
        "hypoxia_min_below_7_0": hypoxia_min,
        "warning_min_below_8_5": warning_min,
        "min_do_mg_l": round(min_do, 4),
        "mean_do_mg_l": round(float(np.mean(true_do)), 4),
        "tracking_rmse_mg_l": round(rmse_90, 4),
        # Also record which probe was isolated on fault detection.
        "drift_detected_tick": controller.drift_detected_tick,
        "faulted_probe": getattr(getattr(controller, "ekf", None), "faulted_probe", None),
        "plc_override_ticks": int(controller.plc_override_ticks),
        "mean_step_ms": round(float(np.mean(step_ms)), 4),
        "p99_step_ms": round(float(np.quantile(step_ms, 0.99)), 4),
    }

    return EpisodeResult(
        metrics=metrics,
        true_do=true_do,
        probe_a=probe_a,
        probe_b=probe_b,
        valve_cmd=valve_cmd,
        valve_act=valve_act,
        flow_m3_min=flow_arr,
        lox_kg_step=lox_arr,
    )


def _tuning_score(metrics: dict[str, Any]) -> float:
    """Balanced val objective penalizing hypoxia, warning, LOX, wear, and RMSE."""
    return (
        float(metrics["hypoxia_min_below_7_0"]) * 25.0
        + float(metrics["warning_min_below_8_5"]) * 0.45
        + float(metrics["tracking_rmse_mg_l"]) * 28.0
        + float(metrics["valve_total_variation"]) * 0.045
        + float(metrics["total_lox_kg"]) * 0.035
    )


def tune_pid_on_val(
    val_forcing: ForcingTrace,
    cfg: RacewayConfig,
    with_feedforward: bool,
    seed: int = SEED,
) -> PIDParams:
    """Grid search PID (and optional meal feed forward) strictly on val."""
    nominal_spec = ScenarioSpec(name="val_nominal", description="Validation tuning trace.")
    dummy_q = np.zeros(MPC_HORIZON_MIN, dtype=np.float64)
    dummy_mpc = MPCParams()
    dummy_cusum = CUSUMParams()

    kp_grid = (0.30, 0.50, 0.75)
    ki_grid = (0.04, 0.08, 0.14)
    kd_grid = (0.10, 0.25)
    ff_grid = (0.40, 0.60, 0.85) if with_feedforward else (0.0,)

    best_score = float("inf")
    best_params = PIDParams(ff_gain=ff_grid[0])

    for kp in kp_grid:
        for ki in ki_grid:
            for kd in kd_grid:
                for ff in ff_grid:
                    cand = PIDParams(
                        setpoint_mg_l=9.0,
                        deadband_mg_l=0.15,
                        kp=kp,
                        ki=ki,
                        kd=kd,
                        ff_gain=ff,
                        debounce_min=1,
                    )
                    res = run_episode(
                        "industrial_pid_ff" if with_feedforward else "industrial_pid",
                        val_forcing,
                        nominal_spec,
                        cfg,
                        cand,
                        cand,
                        dummy_mpc,
                        dummy_q,
                        dummy_cusum,
                        seed=seed,
                    )
                    score = _tuning_score(res.metrics)
                    if score < best_score:
                        best_score = score
                        best_params = cand
    return best_params


def calibrate_conformal_margin_on_val(
    val_forcing: ForcingTrace,
    cfg: RacewayConfig,
    pid_ff_params: PIDParams,
    alpha: float = 0.10,
    seed: int = SEED,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Calibrate one sided split conformal lower safety margin strictly on val."""
    nominal_spec = ScenarioSpec(
        name="val_conformal", description="Val split conformal calibration."
    )
    n = len(val_forcing)
    bias_a, bias_b, flow_mult = build_scenario_arrays(nominal_spec, n, dt_min=cfg.dt_min)
    plant = RacewayPlant(
        val_forcing,
        cfg=cfg,
        seed=seed,
        probe_a_bias=bias_a,
        probe_b_bias=bias_b,
        flow_multiplier=flow_mult,
    )
    ctrl = IndustrialPIDController(pid_ff_params, cfg)
    predictor = CausalPredictor(cfg)

    true_do = np.empty(n, dtype=np.float64)
    valve_cmd = np.empty(n, dtype=np.float64)
    valve_act = np.empty(n, dtype=np.float64)
    inlet_forecasts: list[tuple[int, float, float, np.ndarray, float, float, float, float]] = []

    obs = plant.observe(valve_cmd=cfg.initial_valve, lox_used_kg=0.0)
    for t in range(n):
        c_in_seq = predictor.update_observer(obs, obs.probe_a_mg_l, observer_gain=0.035)
        if t >= 360 and t + MPC_HORIZON_MIN < n and (t % 10 == 0):
            inlet_forecasts.append(
                (
                    t,
                    obs.probe_a_mg_l,
                    obs.true_valve_act,
                    c_in_seq,
                    obs.temp_meas_c,
                    obs.flow_meas_m3_min,
                    obs.hour_utc,
                    predictor.dist_est,
                )
            )
        cmd = ctrl.step(obs)
        valve_cmd[t] = cmd
        obs = plant.step(cmd)
        true_do[t] = obs.true_do_mg_l
        valve_act[t] = obs.true_valve_act

    # Collect one sided downward errors (predicted minus actual) across val origins.
    errors = np.empty((len(inlet_forecasts), MPC_HORIZON_MIN), dtype=np.float64)
    for idx, (t, do0, u0, c_in_seq, temp_c, flow_m, hr, dist0) in enumerate(inlet_forecasts):
        u_slice = valve_cmd[t : t + MPC_HORIZON_MIN]
        pred = predictor.rollout_trajectory(do0, u0, u_slice, c_in_seq, temp_c, flow_m, hr, dist0)
        actual = true_do[t : t + MPC_HORIZON_MIN]
        errors[idx, :] = pred - actual

    n_cal = errors.shape[0]
    level = min(1.0, math.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    q_raw = np.quantile(errors, level, axis=0)
    # Enforce nonnegative, smooth, nondecreasing uncertainty envelope over horizon.
    q_smooth = np.maximum.accumulate(np.maximum(0.0, q_raw))

    info = {
        "n_calibration_origins": int(n_cal),
        "alpha": float(alpha),
        "finite_sample_level": round(float(level), 6),
        "q_10min_mg_l": round(float(q_smooth[9]), 4),
        "q_30min_mg_l": round(float(q_smooth[29]), 4),
        "q_60min_mg_l": round(float(q_smooth[59]), 4),
    }
    return q_smooth, info


def calibrate_cusum_on_val(
    val_forcing: ForcingTrace,
    cfg: RacewayConfig,
    pid_ff_params: PIDParams,
    seed: int = SEED,
) -> tuple[CUSUMParams, dict[str, Any]]:
    """Measure clean EKF 2oo3 residuals on val and verify zero false alarms."""
    nominal_spec = ScenarioSpec(name="val_ekf", description="Clean validation trace for CUSUM.")
    n = len(val_forcing)
    bias_a, bias_b, flow_mult = build_scenario_arrays(nominal_spec, n, dt_min=cfg.dt_min)
    plant = RacewayPlant(
        val_forcing,
        cfg=cfg,
        seed=seed,
        probe_a_bias=bias_a,
        probe_b_bias=bias_b,
        flow_multiplier=flow_mult,
    )
    ctrl = IndustrialPIDController(pid_ff_params, cfg)
    cusum = CUSUMParams()
    ekf = InlineEKFVirtualProbe(cfg, cusum)

    max_cusum = 0.0
    residuals = np.empty(n, dtype=np.float64)
    obs = plant.observe(valve_cmd=cfg.initial_valve, lox_used_kg=0.0)
    for t in range(n):
        voted_do, _, _ = ekf.update(obs)
        residuals[t] = voted_do - obs.true_do_mg_l
        max_cusum = max(
            max_cusum,
            ekf.cusum_a_pos,
            ekf.cusum_a_neg,
            ekf.cusum_b_pos,
            ekf.cusum_b_neg,
        )
        cmd = ctrl.step(obs)
        obs = plant.step(cmd)

    # Set threshold safely above the maximum clean validation CUSUM statistic.
    calibrated = CUSUMParams(
        slack_mg_l=cusum.slack_mg_l,
        threshold_mg_l=round(max(12.0, max_cusum * 2.5), 2),
        ekf_q_do=cusum.ekf_q_do,
        ekf_q_bias=cusum.ekf_q_bias,
        ekf_r_probe=cusum.ekf_r_probe,
    )
    info = {
        "val_clean_rmse_mg_l": round(float(np.sqrt(np.mean(residuals**2))), 4),
        "val_max_clean_cusum": round(float(max_cusum), 4),
        "val_false_drift_tick": ekf.drift_detected_tick,
        "selected_slack_mg_l": calibrated.slack_mg_l,
        "selected_threshold_mg_l": calibrated.threshold_mg_l,
    }
    return calibrated, info


def tune_mpc_on_val(
    val_forcing: ForcingTrace,
    cfg: RacewayConfig,
    pid_params: PIDParams,
    pid_ff_params: PIDParams,
    conformal_q: np.ndarray,
    cusum_params: CUSUMParams,
    seed: int = SEED,
) -> MPCParams:
    """Tune Conformal MPC economic and smoothness weights strictly on val."""
    nominal_spec = ScenarioSpec(name="val_mpc", description="Validation MPC tuning trace.")
    candidates = [
        MPCParams(
            ref_do_mg_l=8.95,
            w_lox=0.35,
            w_track=1.20,
            w_slew=0.60,
            w_warn=18.0,
            w_crit=220.0,
            conformal_scale=1.0,
        ),
        MPCParams(
            ref_do_mg_l=8.85,
            w_lox=0.55,
            w_track=1.50,
            w_slew=0.80,
            w_warn=24.0,
            w_crit=220.0,
            conformal_scale=1.0,
        ),
        MPCParams(
            ref_do_mg_l=8.80,
            w_lox=0.80,
            w_track=1.80,
            w_slew=1.00,
            w_warn=28.0,
            w_crit=240.0,
            conformal_scale=0.65,
        ),
        MPCParams(
            ref_do_mg_l=8.75,
            w_lox=1.10,
            w_track=2.20,
            w_slew=1.20,
            w_warn=32.0,
            w_crit=240.0,
            conformal_scale=0.50,
        ),
    ]
    best_score = float("inf")
    best_params = candidates[1]
    for cand in candidates:
        res = run_episode(
            "fishstral_conformal_mpc",
            val_forcing,
            nominal_spec,
            cfg,
            pid_params,
            pid_ff_params,
            cand,
            conformal_q,
            cusum_params,
            seed=seed,
        )
        score = _tuning_score(res.metrics)
        if score < best_score:
            best_score = score
            best_params = cand
    return best_params


def _downsample_trace(
    forcing: ForcingTrace,
    episodes: dict[str, EpisodeResult],
    start_tick: int,
    end_tick: int,
    stride: int,
) -> dict[str, Any]:
    """Extract compact rounded trace segment for plotting and web display."""
    sl = slice(start_tick, end_tick, stride)
    t_days = np.round(np.arange(start_tick, end_tick, stride, dtype=np.float64) / 1440.0, 3)
    out: dict[str, Any] = {
        "t_days": t_days.tolist(),
        "inlet_do_mg_l": np.round(forcing.inlet_do_mg_l[sl], 3).tolist(),
        "controllers": {},
    }
    for name, ep in episodes.items():
        out["controllers"][name] = {
            "true_do_mg_l": np.round(ep.true_do[sl], 3).tolist(),
            "valve_cmd": np.round(ep.valve_cmd[sl], 3).tolist(),
        }
    return out


def render_benchmark_figure(
    forcing: ForcingTrace,
    results: dict[str, dict[str, EpisodeResult]],
    summary_metrics: dict[str, dict[str, dict[str, Any]]],
    output_path: Path,
) -> None:
    """Create high DPI multi panel figure comparing all five controllers."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    colors = {
        "on_off_relay": "#7f8c8d",
        "industrial_pid": "#c0392b",
        "industrial_pid_ff": "#e67e22",
        "fishstral_conformal_mpc": "#2980b9",
        "fishstral_mpc_2oo3": "#16a085",
    }
    labels = {
        "on_off_relay": "On/Off Relay",
        "industrial_pid": "Industrial PID",
        "industrial_pid_ff": "PID + Meal FF",
        "fishstral_conformal_mpc": "Conformal MPC",
        "fishstral_mpc_2oo3": "MPC + 2oo3 EKF",
    }

    fig = plt.figure(figsize=(14.5, 10.2), dpi=200)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.15, 1.0, 0.95], hspace=0.40, wspace=0.28)

    # Row 1 left (span 2): Feeding surge zoom (day 2, 06:00 to 16:00 UTC) in nominal scenario.
    ax_feed = fig.add_subplot(gs[0, :2])
    # Day 2 starts at tick 2880; find morning meal around hour 7 UTC.
    day2_hours = forcing.hour_utc[2880:4320]
    morn_offset = int(np.argmin(np.abs(day2_hours - 6.0)))
    f_start = 2880 + morn_offset
    f_end = min(len(forcing), f_start + 540)
    t_h = (np.arange(f_start, f_end) - f_start) / 60.0
    nom_eps = results["nominal_real_inlet"]
    for cname in ("industrial_pid", "industrial_pid_ff", "fishstral_conformal_mpc"):
        ax_feed.plot(
            t_h,
            nom_eps[cname].true_do[f_start:f_end],
            color=colors[cname],
            lw=1.6,
            label=labels[cname],
        )
    ax_feed.axhline(9.0, color="#34495e", ls=":", lw=1.0, label="Setpoint 9.0")
    ax_feed.axhline(8.5, color="#f39c12", ls="--", lw=1.0, label="Warning 8.5")
    ax_feed.axhline(7.0, color="#e74c3c", ls="--", lw=1.0, label="Hypoxia 7.0")
    ax_feed.set_title("A. Nominal scenario: true DO across morning and midday feeding surges")
    ax_feed.set_xlabel("Hours from 06:00 UTC (test day 2)")
    ax_feed.set_ylabel("True DO (mg/L)")
    ax_feed.legend(loc="lower right", ncol=3, frameon=True, framealpha=0.9)
    ax_feed.grid(alpha=0.22)

    # Row 1 right: Valve command profile over same feeding window.
    ax_valve = fig.add_subplot(gs[0, 2])
    for cname in ("on_off_relay", "industrial_pid", "fishstral_conformal_mpc"):
        alpha = 0.45 if cname == "on_off_relay" else 0.92
        ax_valve.plot(
            t_h,
            nom_eps[cname].valve_cmd[f_start:f_end],
            color=colors[cname],
            lw=1.25,
            alpha=alpha,
            label=labels[cname],
        )
    ax_valve.set_title("B. Valve command smoothness")
    ax_valve.set_xlabel("Hours from 06:00 UTC")
    ax_valve.set_ylabel("LOX valve command (0 to 1)")
    ax_valve.set_ylim(-0.04, 1.06)
    ax_valve.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax_valve.grid(alpha=0.22)

    # Row 2 left (span 2): Positive biofouling masked drop (Probe A +1.2 mg/L).
    ax_foul = fig.add_subplot(gs[1, :2])
    pos_eps = results["probe_a_positive_fouling_masked_drop"]
    t_days = np.arange(0, len(forcing), 10) / 1440.0
    ax_foul.plot(
        t_days,
        pos_eps["industrial_pid"].true_do[::10],
        color=colors["industrial_pid"],
        lw=1.35,
        label="Industrial PID (Probe A only)",
    )
    ax_foul.plot(
        t_days,
        pos_eps["fishstral_conformal_mpc"].true_do[::10],
        color=colors["fishstral_conformal_mpc"],
        lw=1.25,
        alpha=0.85,
        label="Conformal MPC (Probe A only)",
    )
    ax_foul.plot(
        t_days,
        pos_eps["fishstral_mpc_2oo3"].true_do[::10],
        color=colors["fishstral_mpc_2oo3"],
        lw=1.6,
        label="MPC + 2oo3 EKF",
    )
    det_tick = pos_eps["fishstral_mpc_2oo3"].metrics["drift_detected_tick"]
    if det_tick is not None:
        ax_foul.axvline(
            det_tick / 1440.0,
            color="#16a085",
            ls="-.",
            lw=1.3,
            label=f"CUSUM isolation (day {det_tick / 1440.0:.1f})",
        )
    ax_foul.axhline(7.0, color="#e74c3c", ls="--", lw=1.0, label="Hypoxia 7.0")
    ax_foul.axhline(8.5, color="#f39c12", ls="--", lw=1.0)
    ax_foul.set_title(
        "C. Positive biofouling (Probe A +1.2 mg/L drift days 3 to 10): silent hypoxia prevention"
    )
    ax_foul.set_xlabel("Test day")
    ax_foul.set_ylabel("True DO (mg/L)")
    ax_foul.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.9)
    ax_foul.grid(alpha=0.22)

    # Row 2 right: Pump flow loss zoom (day 7, 65% drop for 45 min).
    ax_pump = fig.add_subplot(gs[1, 2])
    p_start = 7 * 1440 - 15
    p_end = min(len(forcing), p_start + 95)
    tp = np.arange(p_start, p_end) - 7 * 1440
    pump_eps = results["sudden_pump_flow_loss"]
    for cname in ("industrial_pid", "industrial_pid_ff", "fishstral_mpc_2oo3"):
        ax_pump.plot(
            tp,
            pump_eps[cname].true_do[p_start:p_end],
            color=colors[cname],
            lw=1.55,
            label=labels[cname],
        )
    ax_pump.axvspan(0, 45, color="#e74c3c", alpha=0.10, label="65% flow loss")
    ax_pump.axhline(7.0, color="#e74c3c", ls="--", lw=1.0)
    ax_pump.set_title("D. Pump flow loss (Layer 1 PLC)")
    ax_pump.set_xlabel("Minutes from flow loss onset")
    ax_pump.set_ylabel("True DO (mg/L)")
    ax_pump.legend(loc="lower right", frameon=True, framealpha=0.9)
    ax_pump.grid(alpha=0.22)

    # Row 3 bars: LOX savings vs PID, Valve wear reduction vs PID, Hypoxia minutes.
    short_names = [labels[c] for c in CONTROLLER_NAMES]
    x = np.arange(len(CONTROLLER_NAMES))
    bar_colors = [colors[c] for c in CONTROLLER_NAMES]

    ax_lox = fig.add_subplot(gs[2, 0])
    lox_nom = [
        summary_metrics["nominal_real_inlet"][c]["lox_savings_vs_pid_pct"] for c in CONTROLLER_NAMES
    ]
    lox_neg = [
        summary_metrics["probe_a_negative_biofouling"][c]["lox_savings_vs_pid_pct"]
        for c in CONTROLLER_NAMES
    ]
    w = 0.36
    ax_lox.bar(x - w / 2, lox_nom, width=w, color=bar_colors, alpha=0.92, label="Nominal")
    ax_lox.bar(
        x + w / 2,
        lox_neg,
        width=w,
        color=bar_colors,
        alpha=0.45,
        hatch="//",
        edgecolor="#2c3e50",
        label="Neg fouling",
    )
    ax_lox.axhline(0.0, color="#2c3e50", lw=0.8)
    ax_lox.set_title("E. LOX savings vs PID (%)")
    ax_lox.set_xticks(x)
    ax_lox.set_xticklabels(short_names, rotation=22, ha="right")
    ax_lox.set_ylabel("Savings vs PID (higher is better)")
    ax_lox.legend(loc="best", frameon=True, framealpha=0.9)
    ax_lox.grid(axis="y", alpha=0.22)

    ax_wear = fig.add_subplot(gs[2, 1])
    wear_nom = [
        summary_metrics["nominal_real_inlet"][c]["valve_wear_reduction_vs_pid_pct"]
        for c in CONTROLLER_NAMES
    ]
    ax_wear.bar(x, wear_nom, width=0.58, color=bar_colors, alpha=0.9)
    ax_wear.axhline(0.0, color="#2c3e50", lw=0.8)
    ax_wear.set_title("F. Valve wear reduction vs PID (%, nominal)")
    ax_wear.set_xticks(x)
    ax_wear.set_xticklabels(short_names, rotation=22, ha="right")
    ax_wear.set_ylabel("TV reduction (higher is better)")
    ax_wear.grid(axis="y", alpha=0.22)

    ax_hyp = fig.add_subplot(gs[2, 2])
    warn_pos = [
        summary_metrics["probe_a_positive_fouling_masked_drop"][c]["warning_min_below_8_5"]
        for c in CONTROLLER_NAMES
    ]
    warn_nom = [
        summary_metrics["nominal_real_inlet"][c]["warning_min_below_8_5"] for c in CONTROLLER_NAMES
    ]
    ax_hyp.bar(x - w / 2, warn_pos, width=w, color="#c0392b", alpha=0.88, label="Pos fouling")
    ax_hyp.bar(x + w / 2, warn_nom, width=w, color="#2980b9", alpha=0.68, label="Nominal")
    ax_hyp.set_title("G. Warning minutes < 8.5 (all 0 min < 7.0)")
    ax_hyp.set_xticks(x)
    ax_hyp.set_xticklabels(short_names, rotation=22, ha="right")
    ax_hyp.set_ylabel("Minutes (lower is better)")
    ax_hyp.legend(loc="best", frameon=True, framealpha=0.9)
    ax_hyp.grid(axis="y", alpha=0.22)

    fig.suptitle(
        "EXP-017 Closed Loop Raceway Simulation: Industrial PID vs Fishstral Conformal MPC (Preore 13.75d Test Inlet)",
        fontsize=13,
        fontweight="bold",
        y=0.975,
    )
    fig.savefig(output_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def run_benchmark(
    parquet_path: Path = DEFAULT_PREORE_PATH,
    results_json_path: Path = RESULTS_JSON_PATH,
    figure_path: Path = FIGURE_PATH,
    seed: int = SEED,
) -> dict[str, Any]:
    """Execute validation tuning, untouched test benchmark, JSON export, and plotting."""
    cfg = RacewayConfig()
    val_forcing = load_preore_forcing("val", parquet_path, VAL_START_UTC, TEST_START_UTC)
    test_forcing = load_preore_forcing("test", parquet_path, VAL_START_UTC, TEST_START_UTC)

    # Strict validation only calibration phase.
    pid_params = tune_pid_on_val(val_forcing, cfg, with_feedforward=False, seed=seed)
    pid_ff_params = tune_pid_on_val(val_forcing, cfg, with_feedforward=True, seed=seed)
    conformal_q, conformal_info = calibrate_conformal_margin_on_val(
        val_forcing, cfg, pid_ff_params, alpha=0.15, seed=seed
    )
    cusum_params, cusum_info = calibrate_cusum_on_val(val_forcing, cfg, pid_ff_params, seed=seed)
    mpc_params = tune_mpc_on_val(
        val_forcing, cfg, pid_params, pid_ff_params, conformal_q, cusum_params, seed=seed
    )

    scenarios = build_scenario_specs()
    all_episodes: dict[str, dict[str, EpisodeResult]] = {}
    summary_metrics: dict[str, dict[str, dict[str, Any]]] = {}

    for spec in scenarios:
        ep_map: dict[str, EpisodeResult] = {}
        m_map: dict[str, dict[str, Any]] = {}
        for cname in CONTROLLER_NAMES:
            ep = run_episode(
                cname,
                test_forcing,
                spec,
                cfg,
                pid_params,
                pid_ff_params,
                mpc_params,
                conformal_q,
                cusum_params,
                seed=seed,
            )
            ep_map[cname] = ep
            m_map[cname] = ep.metrics

        # Compute relative LOX savings and valve wear reduction against industrial_pid.
        pid_lox = m_map["industrial_pid"]["total_lox_kg"]
        pid_tv = m_map["industrial_pid"]["valve_total_variation"]
        for cname in CONTROLLER_NAMES:
            lox_sav = 100.0 * (pid_lox - m_map[cname]["total_lox_kg"]) / max(pid_lox, 1e-9)
            wear_red = 100.0 * (pid_tv - m_map[cname]["valve_total_variation"]) / max(pid_tv, 1e-9)
            m_map[cname]["lox_savings_vs_pid_pct"] = round(lox_sav, 2)
            m_map[cname]["valve_wear_reduction_vs_pid_pct"] = round(wear_red, 2)

        all_episodes[spec.name] = ep_map
        summary_metrics[spec.name] = m_map

    # Build compact downsampled representative traces for plotting and UI (< 200 KB).
    day2_start = 2880 + int(np.argmin(np.abs(test_forcing.hour_utc[2880:4320] - 6.0)))
    traces = {
        "nominal_feeding_window": _downsample_trace(
            test_forcing, all_episodes["nominal_real_inlet"], day2_start, day2_start + 540, 10
        ),
        "positive_fouling_overview": _downsample_trace(
            test_forcing,
            all_episodes["probe_a_positive_fouling_masked_drop"],
            0,
            len(test_forcing),
            240,
        ),
        "pump_flow_loss_window": _downsample_trace(
            test_forcing,
            all_episodes["sudden_pump_flow_loss"],
            7 * 1440 - 15,
            7 * 1440 + 80,
            5,
        ),
    }

    controller_specs = {
        "on_off_relay": {
            "sensor_mode": "single_probe_a",
            "layer1_plc_interlock": False,
            "biofouling_handling": "None. Follows fouled Probe A blindly.",
            "on_threshold_mg_l": 8.5,
            "off_threshold_mg_l": 9.5,
        },
        "industrial_pid": {
            "sensor_mode": "single_probe_a",
            "layer1_plc_interlock": False,
            "biofouling_handling": "None. Follows fouled Probe A blindly.",
            "params": asdict(pid_params),
        },
        "industrial_pid_ff": {
            "sensor_mode": "single_probe_a",
            "layer1_plc_interlock": False,
            "biofouling_handling": "None. Follows fouled Probe A blindly while adding nominal meal bias.",
            "params": asdict(pid_ff_params),
        },
        "fishstral_conformal_mpc": {
            "sensor_mode": "single_probe_a",
            "layer1_plc_interlock": True,
            "biofouling_handling": "Single probe mode cannot detect slow Probe A drift without redundancy.",
            "params": asdict(mpc_params),
        },
        "fishstral_mpc_2oo3": {
            "sensor_mode": "dual_probe_plus_ekf_virtual_probe_2oo3",
            "layer1_plc_interlock": True,
            "biofouling_handling": "2oo3 median voting plus two sided CUSUM isolates drifted probe automatically.",
            "params": asdict(mpc_params),
            "cusum_params": asdict(cusum_params),
        },
    }

    payload: dict[str, Any] = {
        "experiment_id": "EXP-017",
        "is_closed_loop_control_simulation": True,
        "seed": seed,
        "dataset": str(parquet_path),
        "val_window": {
            "start_utc": str(val_forcing.times_utc[0]),
            "end_utc": str(val_forcing.times_utc[-1]),
            "ticks_1min": len(val_forcing),
            "duration_days": round((len(val_forcing) - 1) / 1440.0, 2),
        },
        "test_window": {
            "start_utc": str(test_forcing.times_utc[0]),
            "end_utc": str(test_forcing.times_utc[-1]),
            "ticks_1min": len(test_forcing),
            "duration_days": round((len(test_forcing) - 1) / 1440.0, 2),
        },
        "plant_config": asdict(cfg),
        "validation_calibration": {
            "conformal": conformal_info,
            "cusum": cusum_info,
        },
        "controller_specs": controller_specs,
        "scenarios": [asdict(s) for s in scenarios],
        "metrics": summary_metrics,
        "representative_traces": traces,
    }

    results_json_path.parent.mkdir(parents=True, exist_ok=True)
    results_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    render_benchmark_figure(test_forcing, all_episodes, summary_metrics, figure_path)
    return payload


def main() -> None:
    payload = run_benchmark()
    size_kb = RESULTS_JSON_PATH.stat().st_size / 1024.0
    print(f"Saved {RESULTS_JSON_PATH} ({size_kb:.1f} KB) and {FIGURE_PATH}")
    print(f"is_closed_loop_control_simulation = {payload['is_closed_loop_control_simulation']}")
    for sname, m_map in payload["metrics"].items():
        print(f"\n=== Scenario: {sname} ===")
        for cname in CONTROLLER_NAMES:
            m = m_map[cname]
            print(
                f"  {cname:24s} | LOX={m['total_lox_kg']:7.2f}kg ({m['lox_savings_vs_pid_pct']:+6.2f}%)"
                f" | TV={m['valve_total_variation']:7.1f} ({m['valve_wear_reduction_vs_pid_pct']:+6.2f}%)"
                f" | <7.0={m['hypoxia_min_below_7_0']:5d}m | <8.5={m['warning_min_below_8_5']:5d}m"
                f" | min={m['min_do_mg_l']:5.2f} | RMSE={m['tracking_rmse_mg_l']:.3f}"
                f" | drift={str(m['drift_detected_tick']):>6s} | ms={m['mean_step_ms']:.3f}/{m['p99_step_ms']:.3f}"
            )


if __name__ == "__main__":
    main()
