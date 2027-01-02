"""Nonlinear freshwater rainbow trout raceway dissolved oxygen ODE plant.

Provides a physically grounded 1 minute simulation model calibrated to the
Preore and Royer commercial raceway scale and observed oxygen regime. The plant
is driven directly by real inlet dissolved oxygen and temperature traces from
data/preore_20min.parquet smoothly interpolated to 1 minute ticks via shape
preserving PCHIP interpolation.

Key physical mechanisms:
  * Benson and Krause (1984) freshwater oxygen saturation at standard pressure.
  * Advective transport Q / V * (C_in(t - tau) - C) with ring buffer delay tau.
  * Atmospheric surface gas exchange kLa_atm * (C_sat(T) - C).
  * First order LOX cone valve actuator lag with concave kLa saturation ceiling.
  * Temperature dependent trout respiration using Q10 metabolic scaling.
  * Three times daily post feeding Specific Dynamic Action (SDA) surges.
  * Correlated AR(1) unmodeled process disturbance and dual probe noise/drift.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

DEFAULT_PREORE_PATH = Path("data/preore_20min.parquet")
VAL_START_UTC = "2020-08-11T22:00:00Z"
TEST_START_UTC = "2020-08-25T16:20:00Z"

MIN_DO_MG_L = 0.0
MAX_DO_MG_L = 25.0


def benson_krause_do_sat(temp_c: float | np.ndarray) -> float | np.ndarray:
    """Compute freshwater dissolved oxygen saturation (mg/L) at 1 atm.

    Implements the Benson and Krause (1984) polynomial over Kelvin temperature,
    which matches standard freshwater saturation tables across 0 to 30 C.
    """
    t_c = np.clip(np.asarray(temp_c, dtype=np.float64), 0.0, 40.0)
    t_k = t_c + 273.15
    ln_c = (
        -139.34411
        + 1.575701e5 / t_k
        - 6.642308e7 / (t_k**2)
        + 1.243800e10 / (t_k**3)
        - 8.621949e11 / (t_k**4)
    )
    sat = np.exp(ln_c)
    if np.ndim(temp_c) == 0:
        return float(sat)
    return sat


def nominal_sda_profile(
    hour_utc: float | np.ndarray,
    meal_hours_utc: tuple[float, ...] = (7.0, 12.0, 17.0),
    peak_fraction: float = 0.50,
    tau_rise_min: float = 18.0,
    tau_decay_min: float = 55.0,
) -> float | np.ndarray:
    """Return dimensionless post feeding SDA metabolic surge factor.

    Uses a causal double exponential kernel after each scheduled meal so the
    surge rises rapidly within 30 to 40 minutes and decays over about 3 hours.
    """
    h = np.asarray(hour_utc, dtype=np.float64) % 24.0
    total = np.zeros_like(h, dtype=np.float64)

    # Normalize the single pulse peak to 1.0 before scaling by peak_fraction.
    t_peak = (tau_rise_min * tau_decay_min / (tau_decay_min - tau_rise_min)) * np.log(
        tau_decay_min / tau_rise_min
    )
    norm = np.exp(-t_peak / tau_decay_min) - np.exp(-t_peak / tau_rise_min)

    for meal_h in meal_hours_utc:
        dt_min = ((h - meal_h) % 24.0) * 60.0
        mask = dt_min > 0.0
        pulse = np.zeros_like(h, dtype=np.float64)
        pulse[mask] = (
            np.exp(-dt_min[mask] / tau_decay_min) - np.exp(-dt_min[mask] / tau_rise_min)
        ) / norm
        total += peak_fraction * pulse

    if np.ndim(hour_utc) == 0:
        return float(total)
    return total


@dataclass(frozen=True)
class RacewayConfig:
    """Physical parameters for a Preore/Royer scale rainbow trout raceway."""

    dt_min: float = 1.0
    substeps: int = 4
    volume_m3: float = 240.0
    nominal_flow_m3_min: float = 12.0
    hydraulic_delay_min: int = 6
    valve_tau_min: float = 3.0
    valve_rate_limit_per_min: float = 0.25
    kla_atm_per_min: float = 0.003
    kla_lox_max_per_min: float = 0.0102
    lox_saturation_curve: float = 2.2
    pure_o2_sat_multiplier: float = 4.76
    lox_transfer_efficiency: float = 0.85
    biomass_kg: float = 18000.0
    base_respiration_mg_l_min: float = 0.255
    q10_respiration: float = 2.1
    ref_temp_c: float = 15.0
    meal_hours_utc: tuple[float, ...] = (7.0, 12.0, 17.0)
    sda_peak_fraction: float = 0.50
    sda_tau_rise_min: float = 18.0
    sda_tau_decay_min: float = 55.0
    meal_amp_jitter_std: float = 0.12
    meal_time_jitter_min: float = 5.0
    ar1_phi: float = 0.96
    ar1_sigma_mg_l_min: float = 0.009
    probe_noise_std_mg_l: float = 0.045
    inlet_noise_std_mg_l: float = 0.035
    temp_noise_std_c: float = 0.05
    flow_noise_rel_std: float = 0.015
    initial_do_mg_l: float = 9.2
    initial_valve: float = 0.25


@dataclass(frozen=True)
class ForcingTrace:
    """Real 1 minute interpolated inlet forcing trace from Preore 20m data."""

    split_name: str
    times_utc: np.ndarray
    hour_utc: np.ndarray
    inlet_do_mg_l: np.ndarray
    inlet_temp_c: np.ndarray
    ref_exit_do_mg_l: np.ndarray

    def __len__(self) -> int:
        return int(self.inlet_do_mg_l.shape[0])


@dataclass(frozen=True)
class PlantObservation:
    """Sensor readings and ground truth diagnostics emitted at each 1 min tick."""

    tick: int
    time_utc: np.datetime64
    hour_utc: float
    true_do_mg_l: float
    probe_a_mg_l: float
    probe_b_mg_l: float
    inlet_do_meas_mg_l: float
    temp_meas_c: float
    flow_meas_m3_min: float
    true_flow_m3_min: float
    true_valve_act: float
    valve_cmd: float
    lox_used_kg: float
    respiration_mg_l_min: float
    probe_a_bias_mg_l: float
    probe_b_bias_mg_l: float
    c_sat_mg_l: float


def load_preore_forcing(
    split: str,
    parquet_path: Path = DEFAULT_PREORE_PATH,
    val_start_utc: str = VAL_START_UTC,
    test_start_utc: str = TEST_START_UTC,
) -> ForcingTrace:
    """Load real Preore 20 min inlet DO and temperature and interpolate to 1 min.

    Uses exact chronological boundaries from configs/preore_20min.yaml and shape
    preserving PCHIP interpolation with zero overshoot across sudden drops.
    """
    if split not in {"val", "test"}:
        raise ValueError(f"Expected split in {{'val', 'test'}}, got {split!r}")

    df = pd.read_parquet(parquet_path)
    times = pd.to_datetime(df["time_utc"], utc=True)
    val_start = pd.Timestamp(val_start_utc)
    test_start = pd.Timestamp(test_start_utc)

    if split == "val":
        part = df[(times >= val_start) & (times < test_start)].copy()
    else:
        part = df[times >= test_start].copy()

    if part.empty:
        raise ValueError(f"No rows found for split {split!r} in {parquet_path}")

    part = part.sort_values("time_utc").reset_index(drop=True)
    pt = pd.to_datetime(part["time_utc"], utc=True)
    x_20 = (pt - pt.iloc[0]).dt.total_seconds().to_numpy(dtype=np.float64) / 60.0
    total_min = int(round(x_20[-1]))
    x_1 = np.arange(total_min + 1, dtype=np.float64)

    inlet_do_20 = (
        part["inlet_oxygen_value"]
        .astype(np.float64)
        .interpolate(method="linear")
        .ffill()
        .bfill()
        .to_numpy()
    )
    inlet_t_20 = (
        part["inlet_temperature_c"]
        .astype(np.float64)
        .interpolate(method="linear")
        .ffill()
        .bfill()
        .to_numpy()
    )
    exit_do_20 = (
        part["oxygen_value"]
        .astype(np.float64)
        .interpolate(method="linear")
        .ffill()
        .bfill()
        .to_numpy()
    )

    inlet_do_1 = np.clip(PchipInterpolator(x_20, inlet_do_20)(x_1), 0.5, 22.0)
    inlet_t_1 = np.clip(PchipInterpolator(x_20, inlet_t_20)(x_1), 0.5, 35.0)
    exit_do_1 = np.clip(PchipInterpolator(x_20, exit_do_20)(x_1), 0.5, 22.0)

    t0_ns = pt.iloc[0].tz_convert("UTC").to_datetime64()
    times_1 = t0_ns + (x_1.astype(np.int64) * np.timedelta64(1, "m"))
    start_hour = pt.iloc[0].hour + pt.iloc[0].minute / 60.0 + pt.iloc[0].second / 3600.0
    hour_1 = (start_hour + x_1 / 60.0) % 24.0

    return ForcingTrace(
        split_name=split,
        times_utc=times_1,
        hour_utc=hour_1,
        inlet_do_mg_l=inlet_do_1,
        inlet_temp_c=inlet_t_1,
        ref_exit_do_mg_l=exit_do_1,
    )


def build_actual_sda_series(
    forcing: ForcingTrace,
    cfg: RacewayConfig,
    seed: int = 42,
) -> np.ndarray:
    """Generate actual daily SDA metabolic surge series with meal variability.

    Adds seeded meal to meal appetite jitter and small timing offsets so that
    feed forward controllers relying only on the nominal farm meal schedule face
    realistic biological mismatch rather than exact oracle knowledge.
    """
    rng = np.random.default_rng(seed + 101)
    n = len(forcing)
    t_min = np.arange(n, dtype=np.float64) * cfg.dt_min
    t0_hour = float(forcing.hour_utc[0])
    total_days = int(np.ceil((t0_hour + t_min[-1] / 60.0) / 24.0)) + 1

    norm_t_peak = (
        cfg.sda_tau_rise_min
        * cfg.sda_tau_decay_min
        / (cfg.sda_tau_decay_min - cfg.sda_tau_rise_min)
    ) * np.log(cfg.sda_tau_decay_min / cfg.sda_tau_rise_min)
    norm = np.exp(-norm_t_peak / cfg.sda_tau_decay_min) - np.exp(
        -norm_t_peak / cfg.sda_tau_rise_min
    )

    sda = np.zeros(n, dtype=np.float64)
    for day in range(total_days):
        for meal_h in cfg.meal_hours_utc:
            jitter_min = float(rng.normal(0.0, cfg.meal_time_jitter_min))
            meal_t_min = (day * 24.0 + meal_h - t0_hour) * 60.0 + jitter_min
            amp_mult = float(np.clip(rng.normal(1.0, cfg.meal_amp_jitter_std), 0.70, 1.35))
            dt_since = t_min - meal_t_min
            mask = (dt_since > 0.0) & (dt_since < 420.0)
            if not np.any(mask):
                continue
            pulse = (
                np.exp(-dt_since[mask] / cfg.sda_tau_decay_min)
                - np.exp(-dt_since[mask] / cfg.sda_tau_rise_min)
            ) / norm
            sda[mask] += cfg.sda_peak_fraction * amp_mult * pulse

    return sda


def lox_kla_from_valve(u_act: float, cfg: RacewayConfig) -> float:
    """Concave saturating LOX cone mass transfer coefficient kLa(u) [1/min]."""
    u = float(np.clip(u_act, 0.0, 1.0))
    gamma = cfg.lox_saturation_curve
    return cfg.kla_lox_max_per_min * (1.0 - np.exp(-gamma * u)) / (1.0 - np.exp(-gamma))


class RacewayPlant:
    """Stateful 1 minute RK4 simulator for a freshwater rainbow trout raceway."""

    def __init__(
        self,
        forcing: ForcingTrace,
        cfg: RacewayConfig | None = None,
        seed: int = 42,
        probe_a_bias: np.ndarray | None = None,
        probe_b_bias: np.ndarray | None = None,
        flow_multiplier: np.ndarray | None = None,
    ) -> None:
        self.forcing = forcing
        self.cfg = cfg if cfg is not None else RacewayConfig()
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.n_steps = len(forcing)

        self.probe_a_bias = (
            np.zeros(self.n_steps, dtype=np.float64)
            if probe_a_bias is None
            else np.asarray(probe_a_bias, dtype=np.float64)
        )
        self.probe_b_bias = (
            np.zeros(self.n_steps, dtype=np.float64)
            if probe_b_bias is None
            else np.asarray(probe_b_bias, dtype=np.float64)
        )
        self.flow_multiplier = (
            np.ones(self.n_steps, dtype=np.float64)
            if flow_multiplier is None
            else np.asarray(flow_multiplier, dtype=np.float64)
        )

        self.sda_series = build_actual_sda_series(forcing, self.cfg, seed=seed)
        self._c_sat_series = np.asarray(
            benson_krause_do_sat(forcing.inlet_temp_c), dtype=np.float64
        )
        self._q10_series = self.cfg.q10_respiration ** (
            (forcing.inlet_temp_c - self.cfg.ref_temp_c) / 10.0
        )
        self._gamma = self.cfg.lox_saturation_curve
        self._kla_norm = 1.0 - np.exp(-self._gamma)
        self.do_mg_l = float(np.clip(self.cfg.initial_do_mg_l, MIN_DO_MG_L, MAX_DO_MG_L))
        self.u_act = float(np.clip(self.cfg.initial_valve, 0.0, 1.0))
        self.ar1_disturbance = 0.0
        self.tick = 0

        # Pre seed hydraulic pipe delay buffer with initial inlet concentration.
        init_inlet = float(forcing.inlet_do_mg_l[0])
        self._inlet_buffer: deque[float] = deque(
            [init_inlet] * max(1, self.cfg.hydraulic_delay_min),
            maxlen=max(1, self.cfg.hydraulic_delay_min),
        )

        # Pre draw noise arrays so controller branching never shifts RNG streams.
        self._ar1_eps = self.rng.standard_normal(self.n_steps)
        self._noise_a = self.rng.normal(0.0, self.cfg.probe_noise_std_mg_l, self.n_steps)
        self._noise_b = self.rng.normal(0.0, self.cfg.probe_noise_std_mg_l, self.n_steps)
        self._noise_in = self.rng.normal(0.0, self.cfg.inlet_noise_std_mg_l, self.n_steps)
        self._noise_t = self.rng.normal(0.0, self.cfg.temp_noise_std_c, self.n_steps)
        self._noise_q = self.rng.normal(0.0, self.cfg.flow_noise_rel_std, self.n_steps)

    def _d_do_dt(
        self,
        c_do: float,
        u_act: float,
        c_in_delayed: float,
        c_sat: float,
        c_ox_sat: float,
        flow_m3_min: float,
        respiration: float,
    ) -> float:
        dilution = flow_m3_min / self.cfg.volume_m3
        advection = dilution * (c_in_delayed - c_do)
        surface = self.cfg.kla_atm_per_min * (c_sat - c_do)
        lox_rate = lox_kla_from_valve(u_act, self.cfg) * max(0.0, c_ox_sat - c_do)
        return advection + surface + lox_rate - respiration

    def observe(self, valve_cmd: float = 0.0, lox_used_kg: float = 0.0) -> PlantObservation:
        """Emit current sensor observation without advancing simulation time."""
        idx = min(self.tick, self.n_steps - 1)
        temp_c = float(self.forcing.inlet_temp_c[idx])
        c_sat = float(self._c_sat_series[idx])
        true_flow = float(self.cfg.nominal_flow_m3_min * self.flow_multiplier[idx])
        bias_a = float(self.probe_a_bias[idx])
        bias_b = float(self.probe_b_bias[idx])

        probe_a = float(
            np.clip(self.do_mg_l + bias_a + self._noise_a[idx], MIN_DO_MG_L, MAX_DO_MG_L)
        )
        probe_b = float(
            np.clip(self.do_mg_l + bias_b + self._noise_b[idx], MIN_DO_MG_L, MAX_DO_MG_L)
        )
        inlet_meas = float(
            np.clip(self.forcing.inlet_do_mg_l[idx] + self._noise_in[idx], MIN_DO_MG_L, MAX_DO_MG_L)
        )
        temp_meas = float(np.clip(temp_c + self._noise_t[idx], 0.0, 40.0))
        flow_meas = float(max(0.0, true_flow * (1.0 + self._noise_q[idx])))

        q10_factor = float(self._q10_series[idx])
        respiration = max(
            0.02,
            self.cfg.base_respiration_mg_l_min * q10_factor * (1.0 + float(self.sda_series[idx]))
            + self.ar1_disturbance,
        )

        return PlantObservation(
            tick=self.tick,
            time_utc=self.forcing.times_utc[idx],
            hour_utc=float(self.forcing.hour_utc[idx]),
            true_do_mg_l=float(self.do_mg_l),
            probe_a_mg_l=probe_a,
            probe_b_mg_l=probe_b,
            inlet_do_meas_mg_l=inlet_meas,
            temp_meas_c=temp_meas,
            flow_meas_m3_min=flow_meas,
            true_flow_m3_min=true_flow,
            true_valve_act=float(self.u_act),
            valve_cmd=float(valve_cmd),
            lox_used_kg=float(lox_used_kg),
            respiration_mg_l_min=float(respiration),
            probe_a_bias_mg_l=bias_a,
            probe_b_bias_mg_l=bias_b,
            c_sat_mg_l=c_sat,
        )

    def step(self, valve_cmd: float) -> PlantObservation:
        """Advance the raceway ODE by one 1 minute tick using 4 substep RK4."""
        idx = min(self.tick, self.n_steps - 1)
        cmd = float(np.clip(valve_cmd, 0.0, 1.0))

        # Update AR(1) unmodeled metabolic disturbance.
        self.ar1_disturbance = (
            self.cfg.ar1_phi * self.ar1_disturbance
            + self.cfg.ar1_sigma_mg_l_min * float(self._ar1_eps[idx])
        )
        self.ar1_disturbance = float(np.clip(self.ar1_disturbance, -0.09, 0.14))

        c_sat = float(self._c_sat_series[idx])
        c_ox_sat = self.cfg.pure_o2_sat_multiplier * c_sat
        true_flow = float(self.cfg.nominal_flow_m3_min * self.flow_multiplier[idx])
        dilution = true_flow / self.cfg.volume_m3

        c_in_delayed = self._inlet_buffer[0]
        self._inlet_buffer.append(float(self.forcing.inlet_do_mg_l[idx]))

        q10_factor = float(self._q10_series[idx])
        respiration = max(
            0.02,
            self.cfg.base_respiration_mg_l_min * q10_factor * (1.0 + float(self.sda_series[idx]))
            + self.ar1_disturbance,
        )

        # Integrate valve actuator lag and dissolved oxygen concentration via RK4.
        h = self.cfg.dt_min / self.cfg.substeps
        half_h = 0.5 * h
        c = self.do_mg_l
        u = self.u_act
        lox_mass_mg_total = 0.0
        vol_liters = self.cfg.volume_m3 * 1000.0
        max_du_step = self.cfg.valve_rate_limit_per_min * h
        inv_tau = h / max(self.cfg.valve_tau_min, 1e-6)
        kla_atm = self.cfg.kla_atm_per_min
        kla_lox_max = self.cfg.kla_lox_max_per_min
        gamma = self._gamma
        kla_norm = self._kla_norm
        eff = self.cfg.lox_transfer_efficiency
        exp = math.exp

        for _ in range(self.cfg.substeps):
            du_target = (cmd - u) * inv_tau
            if du_target > max_du_step:
                du = max_du_step
            elif du_target < -max_du_step:
                du = -max_du_step
            else:
                du = du_target
            u_mid = u + 0.5 * du
            if u_mid < 0.0:
                u_mid = 0.0
            elif u_mid > 1.0:
                u_mid = 1.0
            u_next = u + du
            if u_next < 0.0:
                u_next = 0.0
            elif u_next > 1.0:
                u_next = 1.0

            kla_u = kla_lox_max * (1.0 - float(exp(-gamma * u))) / kla_norm
            kla_m = kla_lox_max * (1.0 - float(exp(-gamma * u_mid))) / kla_norm
            kla_n = kla_lox_max * (1.0 - float(exp(-gamma * u_next))) / kla_norm

            k1 = (
                dilution * (c_in_delayed - c)
                + kla_atm * (c_sat - c)
                + kla_u * (c_ox_sat - c if c_ox_sat > c else 0.0)
                - respiration
            )
            c2 = c + half_h * k1
            k2 = (
                dilution * (c_in_delayed - c2)
                + kla_atm * (c_sat - c2)
                + kla_m * (c_ox_sat - c2 if c_ox_sat > c2 else 0.0)
                - respiration
            )
            c3 = c + half_h * k2
            k3 = (
                dilution * (c_in_delayed - c3)
                + kla_atm * (c_sat - c3)
                + kla_m * (c_ox_sat - c3 if c_ox_sat > c3 else 0.0)
                - respiration
            )
            c4 = c + h * k3
            k4 = (
                dilution * (c_in_delayed - c4)
                + kla_atm * (c_sat - c4)
                + kla_n * (c_ox_sat - c4 if c_ox_sat > c4 else 0.0)
                - respiration
            )

            c_next = c + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if c_next < MIN_DO_MG_L:
                c = MIN_DO_MG_L
            elif c_next > MAX_DO_MG_L:
                c = MAX_DO_MG_L
            else:
                c = c_next

            # Integrate delivered pure oxygen mass accounting for transfer efficiency.
            lox_rate = kla_m * (c_ox_sat - c if c_ox_sat > c else 0.0)
            lox_mass_mg_total += (lox_rate * h * vol_liters) / eff
            u = u_next

        self.do_mg_l = c
        self.u_act = u
        self.tick += 1
        lox_used_kg = lox_mass_mg_total * 1e-6
        return self.observe(valve_cmd=cmd, lox_used_kg=lox_used_kg)
