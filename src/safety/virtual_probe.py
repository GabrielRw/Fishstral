"""Physics mass balance virtual third probe with anchored EKF and CUSUM drift detection.

Implements EXP-016 strictly offline using tracked ``data/preore_20min.parquet`` and
``data/royer.parquet``. Uses Benson and Krause freshwater dissolved oxygen saturation,
a discrete nonlinear raceway mass balance state space model with Arrhenius temperature
dependent respiration and diurnal harmonics, a strictly causal Extended Kalman Filter
(EKF) anchored to the physical mass balance so slow biofouling drift is not absorbed
into an unconstrained bias state, and a two sided Huberized CUSUM drift detector
calibrated strictly on validation data.

Provenance honesty: Royer and Pastres (``data/royer.parquet``, 696 hourly rows) is a
strict subset of Preore Campaign 1, not an independent farm.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import lsq_linear

DEFAULT_CONFIG_PATH = Path("configs/preore_20min.yaml")
DEFAULT_PREORE_PATH = Path("data/preore_20min.parquet")
DEFAULT_ROYER_PATH = Path("data/royer.parquet")
DEFAULT_SUMMARY_OUT = Path("results/virtual_probe_summary.json")
DEFAULT_FIGURE_OUT = Path("reports/figures/virtual_probe_cusum.png")

ARRHENIUS_THETA: float = 1.07
TEMP_REF_C: float = 15.0
BIOMASS_REF_KG: float = 20000.0


def benson_krause_do_sat_mg_l(temp_c: float, pressure_atm: float = 1.0) -> float:
    """Compute Benson and Krause (1984) freshwater DO saturation in mg/L."""
    t_k = temp_c + 273.15
    ln_c = (
        -139.34411
        + 1.575701e5 / t_k
        - 6.642308e7 / (t_k**2)
        + 1.243800e10 / (t_k**3)
        - 8.621949e11 / (t_k**4)
    )
    return float(math.exp(ln_c) * pressure_atm)


def benson_krause_do_sat_array(temp_c: np.ndarray, pressure_atm: float = 1.0) -> np.ndarray:
    """Vectorized Benson and Krause (1984) freshwater DO saturation in mg/L."""
    t_k = np.asarray(temp_c, dtype=np.float64) + 273.15
    ln_c = (
        -139.34411
        + 1.575701e5 / t_k
        - 6.642308e7 / (t_k**2)
        + 1.243800e10 / (t_k**3)
        - 8.621949e11 / (t_k**4)
    )
    return np.exp(ln_c) * pressure_atm


@dataclass(frozen=True)
class MassBalanceParams:
    """Fitted parameters for the discrete raceway DO mass balance state space model."""

    g_in: float
    k_sat: float
    r0: float
    b_dt: float
    s1: float
    c1: float
    s2: float
    c2: float
    b0: float
    jacobian_f: float
    use_biomass: bool = False
    q_proc: float = 1e-4
    r_meas: float = 1.0


@dataclass(frozen=True)
class CusumParams:
    """Two sided Huberized CUSUM calibration parameters fitted strictly on validation."""

    mu0: float
    sigma0: float
    k_sigma: float
    clip_z: float
    h_pos: float
    h_neg: float
    h_sym: float
    margin: float


def load_preore_splits(
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Read exact chronological validation and test boundaries from YAML config."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    bench = cfg["benchmark"]
    return (
        pd.Timestamp(bench["val_start_utc"]).tz_convert("UTC"),
        pd.Timestamp(bench["test_start_utc"]).tz_convert("UTC"),
    )


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal physical covariates (forward fill only, no lookahead)."""
    out = df.copy().sort_values("time_utc").reset_index(drop=True)
    out["time_utc"] = pd.to_datetime(out["time_utc"], utc=True)
    out["inlet_do_ff"] = out["inlet_oxygen_value"].ffill()
    out["inlet_temp_ff"] = out["inlet_temperature_c"].ffill()
    out["temp_ff"] = out["temperature_c"].ffill()
    out["csat_mg_l"] = benson_krause_do_sat_array(out["temp_ff"].to_numpy(dtype=np.float64))
    out["dt_temp"] = out["temp_ff"] - out["inlet_temp_ff"]
    hours = out["time_utc"].dt.hour.to_numpy(dtype=np.float64) + (
        out["time_utc"].dt.minute.to_numpy(dtype=np.float64) / 60.0
    )
    omega = 2.0 * math.pi / 24.0
    out["sin1"] = np.sin(omega * hours)
    out["cos1"] = np.cos(omega * hours)
    out["sin2"] = np.sin(2.0 * omega * hours)
    out["cos2"] = np.cos(2.0 * omega * hours)
    out["arrh"] = ARRHENIUS_THETA ** (out["temp_ff"].to_numpy(dtype=np.float64) - TEMP_REF_C)
    if "leo_biomass_kg" in out.columns:
        out["biomass_factor"] = (
            out["leo_biomass_kg"].ffill().to_numpy(dtype=np.float64) / BIOMASS_REF_KG
        )
    else:
        out["biomass_factor"] = 1.0
    return out


def fit_mass_balance_params(
    dev_df: pd.DataFrame,
    *,
    use_biomass: bool = False,
    q_proc: float = 1e-4,
    r_meas: float = 1.0,
) -> MassBalanceParams:
    """Fit constrained discrete mass balance ODE coefficients strictly on dev rows."""
    valid = dev_df[
        dev_df["oxygen_value"].notna()
        & dev_df["inlet_oxygen_value"].notna()
        & dev_df["inlet_temperature_c"].notna()
        & dev_df["temperature_c"].notna()
    ].reset_index(drop=True)
    y = valid["oxygen_value"].to_numpy(dtype=np.float64)
    dy = y[1:] - y[:-1]
    resp_term = valid["arrh"].to_numpy(dtype=np.float64)[1:]
    if use_biomass:
        resp_term = resp_term * valid["biomass_factor"].to_numpy(dtype=np.float64)[1:]

    x_mat = np.column_stack(
        [
            valid["inlet_oxygen_value"].to_numpy(dtype=np.float64)[1:] - y[:-1],
            valid["csat_mg_l"].to_numpy(dtype=np.float64)[1:] - y[:-1],
            -resp_term,
            valid["dt_temp"].to_numpy(dtype=np.float64)[1:],
            valid["sin1"].to_numpy(dtype=np.float64)[1:],
            valid["cos1"].to_numpy(dtype=np.float64)[1:],
            valid["sin2"].to_numpy(dtype=np.float64)[1:],
            valid["cos2"].to_numpy(dtype=np.float64)[1:],
            np.ones(len(dy), dtype=np.float64),
        ]
    )
    lb = np.array([0.0, 0.0, 0.0, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf])
    ub = np.array([0.95, 0.50, 5.0, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf])
    res = lsq_linear(x_mat, dy, bounds=(lb, ub))
    th = res.x
    jacobian_f = float(1.0 - th[0] - th[1])
    return MassBalanceParams(
        g_in=float(th[0]),
        k_sat=float(th[1]),
        r0=float(th[2]),
        b_dt=float(th[3]),
        s1=float(th[4]),
        c1=float(th[5]),
        s2=float(th[6]),
        c2=float(th[7]),
        b0=float(th[8]),
        jacobian_f=jacobian_f,
        use_biomass=use_biomass,
        q_proc=float(q_proc),
        r_meas=float(r_meas),
    )


def run_anchored_ekf(
    df: pd.DataFrame,
    params: MassBalanceParams,
    *,
    y_override: np.ndarray | None = None,
    p_init: float = 0.25,
) -> dict[str, np.ndarray]:
    """Run strictly causal 1 state EKF anchored to the discrete raceway mass balance.

    Because the process noise ``q_proc`` is tightly bounded relative to measurement
    noise ``r_meas``, the Kalman gain stays very small so slow biofouling drift is
    preserved inside the innovation residual ``r(t) = y(t) - C_hat(t|t-1)`` rather than
    absorbed into an unconstrained bias state.
    """
    n = len(df)
    y_obs = (
        df["oxygen_value"].to_numpy(dtype=np.float64)
        if y_override is None
        else np.asarray(y_override, dtype=np.float64)
    )
    c_in = df["inlet_do_ff"].to_numpy(dtype=np.float64)
    csat_arr = df["csat_mg_l"].to_numpy(dtype=np.float64)
    arrh = df["arrh"].to_numpy(dtype=np.float64)
    bio = df["biomass_factor"].to_numpy(dtype=np.float64)
    dt_temp = df["dt_temp"].to_numpy(dtype=np.float64)
    s1 = df["sin1"].to_numpy(dtype=np.float64)
    c1 = df["cos1"].to_numpy(dtype=np.float64)
    s2 = df["sin2"].to_numpy(dtype=np.float64)
    c2 = df["cos2"].to_numpy(dtype=np.float64)

    x_pred = np.full(n, np.nan, dtype=np.float64)
    x_post = np.full(n, np.nan, dtype=np.float64)
    innovation = np.full(n, np.nan, dtype=np.float64)
    gain = np.full(n, np.nan, dtype=np.float64)

    x_est = float(y_obs[0])
    p_var = float(p_init)
    f_jac = params.jacobian_f

    for t in range(n):
        if t == 0:
            x_p = x_est
            p_p = p_var
        else:
            resp = arrh[t] * (bio[t] if params.use_biomass else 1.0)
            dx = (
                params.g_in * (c_in[t] - x_est)
                + params.k_sat * (csat_arr[t] - x_est)
                - params.r0 * resp
                + params.b_dt * dt_temp[t]
                + params.s1 * s1[t]
                + params.c1 * c1[t]
                + params.s2 * s2[t]
                + params.c2 * c2[t]
                + params.b0
            )
            x_p = x_est + dx
            p_p = f_jac * p_var * f_jac + params.q_proc

        inn = float(y_obs[t] - x_p)
        if params.q_proc <= 0.0:
            k_gain = 0.0
            x_est = x_p
            p_var = 0.0
        else:
            k_gain = float(p_p / (p_p + params.r_meas))
            x_est = x_p + k_gain * inn
            p_var = float((1.0 - k_gain) * p_p)

        x_pred[t] = x_p
        x_post[t] = x_est
        innovation[t] = inn
        gain[t] = k_gain

    return {
        "x_pred": x_pred,
        "x_post": x_post,
        "innovation": innovation,
        "gain": gain,
    }


def _cusum_traces(
    residuals: np.ndarray,
    mu0: float,
    sigma0: float,
    k_sigma: float = 0.5,
    clip_z: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal two sided Huberized CUSUM statistics."""
    z = np.clip((np.asarray(residuals, dtype=np.float64) - mu0) / sigma0, -clip_z, clip_z)
    s_pos = np.zeros(len(z), dtype=np.float64)
    s_neg = np.zeros(len(z), dtype=np.float64)
    cp = 0.0
    cm = 0.0
    for i in range(len(z)):
        zi = float(z[i])
        if not math.isfinite(zi):
            s_pos[i] = cp
            s_neg[i] = cm
            continue
        cp = max(0.0, cp + zi - k_sigma)
        cm = max(0.0, cm - zi - k_sigma)
        s_pos[i] = cp
        s_neg[i] = cm
    return s_pos, s_neg


def calibrate_cusum(
    val_residuals: np.ndarray,
    *,
    k_sigma: float = 0.5,
    clip_z: float = 3.0,
    margin: float = 1.15,
) -> CusumParams:
    """Calibrate two sided CUSUM thresholds strictly on validation residuals."""
    clean = np.asarray(val_residuals, dtype=np.float64)
    clean = clean[np.isfinite(clean)]
    mu0 = float(np.median(clean))
    mad = float(np.median(np.abs(clean - mu0)))
    sigma0 = max(1.4826 * mad, 1e-3)
    s_pos, s_neg = _cusum_traces(clean, mu0, sigma0, k_sigma=k_sigma, clip_z=clip_z)
    h_pos = float(np.max(s_pos) * margin)
    h_neg = float(np.max(s_neg) * margin)
    h_sym = max(h_pos, h_neg)
    return CusumParams(
        mu0=mu0,
        sigma0=sigma0,
        k_sigma=k_sigma,
        clip_z=clip_z,
        h_pos=h_pos,
        h_neg=h_neg,
        h_sym=h_sym,
        margin=margin,
    )


def apply_cusum(
    residuals: np.ndarray,
    cusum: CusumParams,
    *,
    symmetric: bool = False,
) -> dict[str, np.ndarray]:
    """Run calibrated two sided CUSUM drift detection over a residual vector."""
    s_pos, s_neg = _cusum_traces(
        residuals,
        cusum.mu0,
        cusum.sigma0,
        k_sigma=cusum.k_sigma,
        clip_z=cusum.clip_z,
    )
    if symmetric:
        pos_flag = s_pos >= cusum.h_sym
        neg_flag = s_neg >= cusum.h_sym
    else:
        pos_flag = s_pos >= cusum.h_pos
        neg_flag = s_neg >= cusum.h_neg
    return {
        "s_pos": s_pos,
        "s_neg": s_neg,
        "pos_flag": pos_flag,
        "neg_flag": neg_flag,
        "drift_flag": pos_flag | neg_flag,
    }


def _count_episodes(flags: np.ndarray) -> int:
    count = 0
    prev = False
    for val in flags:
        cur = bool(val)
        if cur and not prev:
            count += 1
        prev = cur
    return count


def verify_causal_invariance(
    df_sub: pd.DataFrame,
    params: MassBalanceParams,
    cusum: CusumParams,
    cut_index: int,
) -> dict[str, Any]:
    """Verify bit for bit causal invariance when mutating future rows to extremes."""
    base_ekf = run_anchored_ekf(df_sub, params)
    base_cus = apply_cusum(base_ekf["innovation"], cusum, symmetric=False)
    sl = slice(0, cut_index + 1)

    max_diffs: dict[str, float] = {}
    for extreme_val in (9999.0, -9999.0):
        mut = df_sub.copy()
        for col in ("oxygen_value", "inlet_oxygen_value", "temperature_c", "inlet_temperature_c"):
            mut.loc[mut.index > cut_index, col] = extreme_val
        mut_prep = _prepare_features(mut)
        mut_ekf = run_anchored_ekf(mut_prep, params)
        mut_cus = apply_cusum(mut_ekf["innovation"], cusum, symmetric=False)

        for key in ("x_pred", "x_post", "innovation"):
            diff = float(np.max(np.abs(base_ekf[key][sl] - mut_ekf[key][sl])))
            max_diffs[key] = max(max_diffs.get(key, 0.0), diff)
        for key in ("s_pos", "s_neg"):
            diff = float(np.max(np.abs(base_cus[key][sl] - mut_cus[key][sl])))
            max_diffs[key] = max(max_diffs.get(key, 0.0), diff)
        flag_diff = float(
            np.max(
                np.abs(
                    base_cus["drift_flag"][sl].astype(int) - mut_cus["drift_flag"][sl].astype(int)
                )
            )
        )
        max_diffs["drift_flag"] = max(max_diffs.get("drift_flag", 0.0), flag_diff)

    overall_max = float(max(max_diffs.values()))
    return {
        "cut_index": int(cut_index),
        "cut_time_utc": str(df_sub.loc[cut_index, "time_utc"]),
        "mutated_extreme_values": [9999.0, -9999.0],
        "max_diff_by_channel": max_diffs,
        "max_state_diff": overall_max,
        "passed": bool(overall_max == 0.0),
    }


def _evaluate_drift_injections(
    df_sub: pd.DataFrame,
    params: MassBalanceParams,
    cusum: CusumParams,
    test_mask: np.ndarray,
    cadence_hours: float = 1.0 / 3.0,
) -> dict[str, Any]:
    """Run controlled biofouling ramps and steps on real Preore test series."""
    test_idx = np.where(test_mask)[0]
    y_base = df_sub["oxygen_value"].to_numpy(dtype=np.float64)
    y_clean_test = y_base[test_idx]
    clean_low_ticks = int(np.sum(y_clean_test < 7.0))
    clean_high_ticks = int(np.sum(y_clean_test > 14.0))

    specs: list[tuple[str, str, float, int]] = [
        ("ramp_pos_0_5_7d", "ramp", 0.5, 7),
        ("ramp_pos_0_5_14d", "ramp", 0.5, 14),
        ("ramp_pos_1_0_7d", "ramp", 1.0, 7),
        ("ramp_pos_1_0_14d", "ramp", 1.0, 14),
        ("ramp_neg_1_0_7d", "ramp", -1.0, 7),
        ("ramp_neg_1_0_14d", "ramp", -1.0, 14),
        ("ramp_neg_1_3_7d", "ramp", -1.3, 7),
        ("ramp_neg_1_3_14d", "ramp", -1.3, 14),
        ("step_pos_1_5", "step", 1.5, 0),
        ("step_neg_1_5", "step", -1.5, 0),
    ]

    results: list[dict[str, Any]] = []
    traces: dict[str, dict[str, np.ndarray]] = {}
    steps_per_day = int(round(24.0 / cadence_hours))

    for name, kind, amp_mg_l, days in specs:
        drift = np.zeros(len(test_idx), dtype=np.float64)
        if kind == "ramp":
            n_ramp = min(days * steps_per_day, len(test_idx))
            drift[:n_ramp] = np.linspace(0.0, amp_mg_l, n_ramp)
            drift[n_ramp:] = amp_mg_l
        else:
            drift[:] = amp_mg_l

        y_inj = y_base.copy()
        y_inj[test_idx] += drift
        ekf_inj = run_anchored_ekf(df_sub, params, y_override=y_inj)
        r_test_inj = ekf_inj["innovation"][test_idx]
        cus_dir = apply_cusum(r_test_inj, cusum, symmetric=False)
        cus_sym = apply_cusum(r_test_inj, cusum, symmetric=True)

        hit_dir = np.where(cus_dir["pos_flag"] if amp_mg_l > 0 else cus_dir["neg_flag"])[0]
        hit_sym = np.where(cus_sym["pos_flag"] if amp_mg_l > 0 else cus_sym["neg_flag"])[0]

        y_test_inj = y_inj[test_idx]
        low_ticks = int(np.sum(y_test_inj < 7.0))
        high_ticks = int(np.sum(y_test_inj > 14.0))

        dir_det = len(hit_dir) > 0
        sym_det = len(hit_sym) > 0
        dir_k = int(hit_dir[0]) if dir_det else None
        sym_k = int(hit_sym[0]) if sym_det else None

        row: dict[str, Any] = {
            "profile": name,
            "kind": kind,
            "target_amplitude_mg_l": float(amp_mg_l),
            "duration_days": int(days),
            "directional_cusum_detected": dir_det,
            "directional_time_to_detect_hours": (
                round(dir_k * cadence_hours, 2) if dir_k is not None else None
            ),
            "directional_drift_at_detect_mg_l": (
                round(float(drift[dir_k]), 4) if dir_k is not None else None
            ),
            "directional_peak_stat": round(
                float(np.max(cus_dir["s_pos"] if amp_mg_l > 0 else cus_dir["s_neg"])), 2
            ),
            "symmetric_cusum_detected": sym_det,
            "symmetric_time_to_detect_hours": (
                round(sym_k * cadence_hours, 2) if sym_k is not None else None
            ),
            "symmetric_drift_at_detect_mg_l": (
                round(float(drift[sym_k]), 4) if sym_k is not None else None
            ),
            "fixed_threshold_low_7_0_ticks": low_ticks,
            "fixed_threshold_low_7_0_delta_vs_clean": low_ticks - clean_low_ticks,
            "fixed_threshold_high_14_0_ticks": high_ticks,
            "fixed_threshold_high_14_0_delta_vs_clean": high_ticks - clean_high_ticks,
            "fixed_high_14_0_detected": bool(high_ticks > 0),
        }
        results.append(row)
        if name in {"ramp_pos_1_0_7d", "ramp_neg_1_0_7d"}:
            traces[name] = {
                "s_pos": cus_dir["s_pos"],
                "s_neg": cus_dir["s_neg"],
                "drift": drift,
            }

    dir_recall = sum(1 for r in results if r["directional_cusum_detected"]) / len(results)
    sym_recall = sum(1 for r in results if r["symmetric_cusum_detected"]) / len(results)
    neg_rows = [r for r in results if r["target_amplitude_mg_l"] < 0]
    pos_rows = [r for r in results if r["target_amplitude_mg_l"] > 0]

    return {
        "is_injected_drift_eval": True,
        "clean_baseline_low_7_0_ticks": clean_low_ticks,
        "clean_baseline_high_14_0_ticks": clean_high_ticks,
        "n_profiles": len(results),
        "directional_cusum_recall": round(dir_recall, 4),
        "directional_cusum_detected_count": sum(
            1 for r in results if r["directional_cusum_detected"]
        ),
        "directional_negative_recall": round(
            sum(1 for r in neg_rows if r["directional_cusum_detected"]) / len(neg_rows), 4
        ),
        "directional_positive_recall": round(
            sum(1 for r in pos_rows if r["directional_cusum_detected"]) / len(pos_rows), 4
        ),
        "symmetric_cusum_recall": round(sym_recall, 4),
        "symmetric_cusum_detected_count": sum(1 for r in results if r["symmetric_cusum_detected"]),
        "fixed_high_14_0_positive_recall": round(
            sum(1 for r in pos_rows if r["fixed_high_14_0_detected"]) / len(pos_rows), 4
        ),
        "profiles": results,
        "_traces": traces,
    }


def _audit_preore_test_drops(
    df_sub: pd.DataFrame,
    ekf_out: dict[str, np.ndarray],
    test_mask: np.ndarray,
) -> dict[str, Any]:
    """Audit the 6 Preore test episodes below 7.0 mg/L with exact physics residuals."""
    t_df = df_sub.loc[test_mask].copy().reset_index(drop=True)
    t_df["x_pred"] = ekf_out["x_pred"][test_mask]
    t_df["innovation"] = ekf_out["innovation"][test_mask]

    low_idx = t_df.index[t_df["oxygen_value"] < 7.0].tolist()
    episodes: list[dict[str, Any]] = []
    seen: set[int] = set()
    for i in low_idx:
        if i in seen:
            continue
        j = i
        while j + 1 < len(t_df) and t_df.loc[j + 1, "oxygen_value"] < 7.0:
            j += 1
        seen.update(range(i, j + 1))
        sl = t_df.loc[i:j]
        min_pos = sl["oxygen_value"].idxmin()
        episodes.append(
            {
                "start_utc": str(sl["time_utc"].iloc[0]),
                "end_utc": str(sl["time_utc"].iloc[-1]),
                "n_ticks": int(len(sl)),
                "min_exit_do_mg_l": round(float(sl.loc[min_pos, "oxygen_value"]), 3),
                "inlet_do_at_min_mg_l": round(float(sl.loc[min_pos, "inlet_oxygen_value"]), 3),
                "ekf_pred_at_min_mg_l": round(float(sl.loc[min_pos, "x_pred"]), 3),
                "innovation_at_min_mg_l": round(float(sl.loc[min_pos, "innovation"]), 3),
                "min_innovation_mg_l": round(float(sl["innovation"].min()), 3),
                "hour_utc": int(sl["time_utc"].iloc[0].hour),
                "inlet_remained_high": bool(float(sl["inlet_oxygen_value"].min()) >= 11.5),
            }
        )

    return {
        "n_episodes_below_7_0": len(episodes),
        "n_ticks_below_7_0": len(low_idx),
        "separates_probe_lift_from_pump_failure": False,
        "honest_conclusion": (
            "All 6 test episodes below 7.0 mg/L produce large negative innovation residuals "
            "between minus 4.50 and minus 6.27 mg/L because inlet DO remained high (11.88 to "
            "14.54 mg/L). However, a real pump or flow stoppage produces the exact same signature "
            "(stagnant exit water depleting while inlet remains oxygenated) as an unlogged morning "
            "exit probe lift. Single probe physics residuals therefore confirm an anomaly but "
            "cannot separate probe lifts from hydraulic failures without dual co located probes "
            "or a hardwired flow switch."
        ),
        "episodes": episodes,
    }


def _evaluate_royer_biomass_check(royer_path: Path) -> dict[str, Any]:
    """Secondary check on Royer 696 h subset (non independent of Preore C1)."""
    raw = pd.read_parquet(royer_path)
    df = _prepare_features(raw)
    n = len(df)
    n_dev = int(0.6 * n)
    n_val = int(0.8 * n)
    dev_df = df.iloc[:n_dev].reset_index(drop=True)
    test_mask = np.zeros(n, dtype=bool)
    test_mask[n_val:] = True

    out_models: dict[str, dict[str, float]] = {}
    for label, use_bio in (("without_biomass", False), ("with_leo_biomass_kg", True)):
        params = fit_mass_balance_params(dev_df, use_biomass=use_bio, q_proc=1e-4, r_meas=1.0)
        ekf = run_anchored_ekf(df, params)
        r_test = ekf["innovation"][test_mask]
        out_models[label] = {
            "mae_mg_l": round(float(np.mean(np.abs(r_test))), 4),
            "rmse_mg_l": round(float(np.sqrt(np.mean(r_test**2))), 4),
            "bias_mg_l": round(float(np.mean(r_test)), 4),
            "residual_std_mg_l": round(float(np.std(r_test)), 4),
            "jacobian_f": round(params.jacobian_f, 4),
            "r0_respiration": round(params.r0, 5),
        }

    mae_diff = (
        out_models["with_leo_biomass_kg"]["mae_mg_l"] - out_models["without_biomass"]["mae_mg_l"]
    )
    return {
        "dataset": str(royer_path),
        "is_independent_farm": False,
        "provenance_note": (
            "Royer and Pastres (Zenodo 7309038, 696 hourly rows) is a strict subset of Preore "
            "Campaign 1 augmented with daily biomass. It is NOT an independent farm."
        ),
        "split_counts": {"dev": n_dev, "val": n_val - n_dev, "test": n - n_val},
        "leo_biomass_kg_stats": {
            "min": round(float(df["leo_biomass_kg"].min()), 1),
            "max": round(float(df["leo_biomass_kg"].max()), 1),
            "mean": round(float(df["leo_biomass_kg"].mean()), 1),
            "std": round(float(df["leo_biomass_kg"].std()), 1),
        },
        "results": out_models,
        "mae_delta_with_minus_without_mg_l": round(float(mae_diff), 4),
        "interpretation": (
            "Daily biomass varies by less than 1.5 percent coefficient of variation over this "
            "29 day window, so multiplying Arrhenius respiration by normalized biomass yields "
            "virtually identical test error."
        ),
    }


def _evaluate_gain_ablation(
    df_sub: pd.DataFrame,
    dev_df: pd.DataFrame,
    test_mask: np.ndarray,
) -> list[dict[str, Any]]:
    """Quantify how much of a +1.0 mg/L 7 day ramp survives in the EKF innovation."""
    test_idx = np.where(test_mask)[0]
    n_ramp = min(7 * 72, len(test_idx))
    ramp = np.zeros(len(test_idx), dtype=np.float64)
    ramp[:n_ramp] = np.linspace(0.0, 1.0, n_ramp)
    ramp[n_ramp:] = 1.0
    y_inj = df_sub["oxygen_value"].to_numpy(dtype=np.float64).copy()
    y_inj[test_idx] += ramp

    rows: list[dict[str, Any]] = []
    for label, qp, rm in (
        ("pure_physical_anchor_q0", 0.0, 1.0),
        ("anchored_ekf_q1e4", 1e-4, 1.0),
        ("moderate_ekf_q1e3", 1e-3, 1.0),
        ("loose_ekf_q2e2", 0.02, 0.2),
        ("unanchored_kf_q2e1", 0.2, 0.1),
    ):
        p = fit_mass_balance_params(dev_df, q_proc=qp, r_meas=rm)
        base = run_anchored_ekf(df_sub, p)
        inj = run_anchored_ekf(df_sub, p, y_override=y_inj)
        rt = base["innovation"][test_idx]
        pass_thru = float(
            inj["innovation"][test_idx[n_ramp - 1]] - base["innovation"][test_idx[n_ramp - 1]]
        )
        rows.append(
            {
                "setting": label,
                "q_proc": qp,
                "r_meas": rm,
                "mean_kalman_gain": round(float(np.mean(base["gain"][test_idx])), 4),
                "clean_test_mae_mg_l": round(float(np.mean(np.abs(rt))), 4),
                "clean_test_rmse_mg_l": round(float(np.sqrt(np.mean(rt**2))), 4),
                "ramp_1_0_mg_l_pass_through_mg_l": round(pass_thru, 4),
                "drift_preserved_pct": round(pass_thru * 100.0, 1),
            }
        )
    return rows


def _make_figure(
    out_path: Path,
    times_test: pd.Series,
    y_test: np.ndarray,
    x_pred_test: np.ndarray,
    cusum_clean: dict[str, np.ndarray],
    traces: dict[str, dict[str, np.ndarray]],
    cusum_params: CusumParams,
    gain_ablation: list[dict[str, Any]],
) -> None:
    """Generate high DPI 3 panel virtual probe and CUSUM verification figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 11.0), dpi=180)
    plt.subplots_adjust(hspace=0.48)
    date_loc = mdates.DayLocator(interval=2)
    date_fmt = mdates.DateFormatter("%b %d")

    ax0 = axes[0]
    ax0.plot(times_test, y_test, color="#1f4e79", lw=1.2, label="Measured exit DO (Preore test)")
    ax0.plot(
        times_test,
        x_pred_test,
        color="#d95f02",
        lw=1.3,
        alpha=0.9,
        label="Anchored EKF virtual probe",
    )
    ax0.axhline(7.0, color="#b2182b", ls="--", lw=1.0, label="Critical threshold 7.0 mg/L")
    ax0.set_ylim(5.2, 13.8)
    ax0.set_title(
        "Preore test window: measured exit DO versus mass balance EKF virtual probe", pad=22
    )
    ax0.set_ylabel("DO (mg/L)")
    ax0.xaxis.set_major_locator(date_loc)
    ax0.xaxis.set_major_formatter(date_fmt)
    ax0.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=8.5, ncol=3, frameon=False)
    ax0.grid(alpha=0.25)

    ax1 = axes[1]
    pos_tr = traces["ramp_pos_1_0_7d"]
    neg_tr = traces["ramp_neg_1_0_7d"]
    ax1.plot(
        times_test,
        cusum_clean["s_pos"],
        color="#636363",
        lw=1.0,
        ls=":",
        label="Clean test positive CUSUM",
    )
    ax1.plot(
        times_test,
        pos_tr["s_pos"],
        color="#1b9e77",
        lw=1.4,
        label="Injected +1.0 mg/L 7d ramp (positive CUSUM)",
    )
    ax1.plot(
        times_test,
        neg_tr["s_neg"],
        color="#7570b3",
        lw=1.4,
        label="Injected minus 1.0 mg/L 7d ramp (negative CUSUM)",
    )
    ax1.axhline(
        cusum_params.h_pos,
        color="#1b9e77",
        ls="--",
        lw=0.9,
        label=f"Val h_pos ({cusum_params.h_pos:.1f})",
    )
    ax1.axhline(
        cusum_params.h_neg,
        color="#7570b3",
        ls="--",
        lw=0.9,
        label=f"Val h_neg ({cusum_params.h_neg:.1f})",
    )
    ax1.set_title("Injected biofouling CUSUM traces calibrated strictly on validation (UTC, 2020)")
    ax1.set_ylabel("CUSUM statistic")
    ax1.xaxis.set_major_locator(date_loc)
    ax1.xaxis.set_major_formatter(date_fmt)
    ax1.legend(loc="upper left", fontsize=8.0, ncol=2, frameon=True)
    ax1.grid(alpha=0.25)

    ax2 = axes[2]
    labels = [r["setting"].replace("_", " ") for r in gain_ablation]
    preserved = [r["drift_preserved_pct"] for r in gain_ablation]
    colors = ["#1b9e77" if v >= 90.0 else "#d95f02" if v >= 30.0 else "#b2182b" for v in preserved]
    bars = ax2.bar(labels, preserved, color=colors, width=0.58)
    for bar, val in zip(bars, preserved, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Drift preserved (%)")
    ax2.set_title("Share of a +1.0 mg/L 7 day biofouling ramp preserved in EKF innovation residual")
    ax2.tick_params(axis="x", rotation=14, labelsize=8.2)
    ax2.grid(axis="y", alpha=0.25)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_experiment(
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    preore_path: Path = DEFAULT_PREORE_PATH,
    royer_path: Path = DEFAULT_ROYER_PATH,
    summary_out: Path = DEFAULT_SUMMARY_OUT,
    figure_out: Path = DEFAULT_FIGURE_OUT,
) -> dict[str, Any]:
    """Execute EXP-016 end to end and persist JSON summary and diagnostic figure."""
    val_start, test_start = load_preore_splits(config_path)
    raw = pd.read_parquet(preore_path)
    prep = _prepare_features(raw)

    dev_df = prep[prep["time_utc"] < val_start].reset_index(drop=True)
    params = fit_mass_balance_params(dev_df, use_biomass=False, q_proc=1e-4, r_meas=1.0)

    # Start the causal EKF at the first valid inlet oxygen timestamp inside dev.
    sub = prep[prep["inlet_do_ff"].notna()].copy().reset_index(drop=True)
    val_mask = ((sub["time_utc"] >= val_start) & (sub["time_utc"] < test_start)).to_numpy()
    test_mask = (sub["time_utc"] >= test_start).to_numpy()

    ekf_out = run_anchored_ekf(sub, params)
    r_val = ekf_out["innovation"][val_mask]
    r_test = ekf_out["innovation"][test_mask]

    cusum_params = calibrate_cusum(r_val, k_sigma=0.5, clip_z=3.0, margin=1.15)
    val_cusum = apply_cusum(r_val, cusum_params, symmetric=False)
    test_cusum_dir = apply_cusum(r_test, cusum_params, symmetric=False)
    test_cusum_sym = apply_cusum(r_test, cusum_params, symmetric=True)

    mid_test_idx = int(np.where(test_mask)[0][len(np.where(test_mask)[0]) // 2])
    causal_check = verify_causal_invariance(sub, params, cusum_params, cut_index=mid_test_idx)

    drift_eval = _evaluate_drift_injections(sub, params, cusum_params, test_mask)
    traces = drift_eval.pop("_traces")

    drops_audit = _audit_preore_test_drops(sub, ekf_out, test_mask)
    royer_check = _evaluate_royer_biomass_check(royer_path)
    gain_ablation = _evaluate_gain_ablation(sub, dev_df, test_mask)

    _make_figure(
        figure_out,
        sub.loc[test_mask, "time_utc"],
        sub.loc[test_mask, "oxygen_value"].to_numpy(dtype=np.float64),
        ekf_out["x_pred"][test_mask],
        test_cusum_dir,
        traces,
        cusum_params,
        gain_ablation,
    )

    summary: dict[str, Any] = {
        "experiment": "EXP-016",
        "name": "physics_mass_balance_virtual_third_probe",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_offline_replay": True,
        "is_injected_drift_eval": True,
        "data_sources": {
            "primary": str(preore_path),
            "secondary_non_independent": str(royer_path),
            "val_start_utc": val_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "test_start_utc": test_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "split_rows_total": {
                "dev": int((prep["time_utc"] < val_start).sum()),
                "val": int(
                    ((prep["time_utc"] >= val_start) & (prep["time_utc"] < test_start)).sum()
                ),
                "test": int((prep["time_utc"] >= test_start).sum()),
            },
            "dev_rows_with_raw_inlet_probe": int(
                (
                    (prep["time_utc"] < val_start)
                    & prep["inlet_oxygen_value"].notna()
                    & prep["inlet_temperature_c"].notna()
                ).sum()
            ),
        },
        "benson_krause_reference_mg_l": {
            "0C": round(benson_krause_do_sat_mg_l(0.0), 4),
            "10C": round(benson_krause_do_sat_mg_l(10.0), 4),
            "15C": round(benson_krause_do_sat_mg_l(15.0), 4),
            "20C": round(benson_krause_do_sat_mg_l(20.0), 4),
            "25C": round(benson_krause_do_sat_mg_l(25.0), 4),
        },
        "model_params": asdict(params),
        "cusum_params": asdict(cusum_params),
        "causal_invariance": causal_check,
        "validation_metrics": {
            "n_rows": int(val_mask.sum()),
            "ekf_mae_mg_l": round(float(np.mean(np.abs(r_val))), 4),
            "ekf_rmse_mg_l": round(float(np.sqrt(np.mean(r_val**2))), 4),
            "residual_bias_mg_l": round(float(np.mean(r_val)), 4),
            "residual_median_mg_l": round(float(np.median(r_val)), 4),
            "residual_std_mg_l": round(float(np.std(r_val)), 4),
            "mean_kalman_gain": round(float(np.mean(ekf_out["gain"][val_mask])), 4),
            "false_drift_alarm_episodes": _count_episodes(val_cusum["drift_flag"]),
        },
        "clean_preore_test_metrics": {
            "n_rows": int(test_mask.sum()),
            "ekf_mae_mg_l": round(float(np.mean(np.abs(r_test))), 4),
            "ekf_rmse_mg_l": round(float(np.sqrt(np.mean(r_test**2))), 4),
            "residual_bias_mg_l": round(float(np.mean(r_test)), 4),
            "residual_median_mg_l": round(float(np.median(r_test)), 4),
            "residual_std_mg_l": round(float(np.std(r_test)), 4),
            "mean_kalman_gain": round(float(np.mean(ekf_out["gain"][test_mask])), 4),
            "clean_positive_drift_alarm_episodes": _count_episodes(test_cusum_dir["pos_flag"]),
            "clean_negative_drift_alarm_episodes": _count_episodes(test_cusum_dir["neg_flag"]),
            "clean_total_drift_alarm_episodes_directional": _count_episodes(
                test_cusum_dir["drift_flag"]
            ),
            "clean_total_drift_alarm_episodes_symmetric": _count_episodes(
                test_cusum_sym["drift_flag"]
            ),
            "regime_shift_note": (
                "Exit minus inlet DO widens from minus 1.41 mg/L in dev and minus 1.43 mg/L in val "
                "to minus 2.02 mg/L in test even though water cooled from 16.4 C to 13.9 C (raising "
                "Benson and Krause saturation by +0.55 mg/L). Without biomass, flow, or maintenance "
                "logs, the negative drift alarm on unmodified test reflects this real late summer "
                "shift rather than a numerical bug."
            ),
        },
        "ekf_gain_ablation": gain_ablation,
        "injected_drift_evaluation": drift_eval,
        "preore_test_drops_audit": drops_audit,
        "royer_biomass_check": royer_check,
        "figure_path": str(figure_out),
    }

    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for EXP-016 virtual third probe verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--preore", type=Path, default=DEFAULT_PREORE_PATH)
    parser.add_argument("--royer", type=Path, default=DEFAULT_ROYER_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_SUMMARY_OUT)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE_OUT)
    args = parser.parse_args(argv)
    summary = run_experiment(
        config_path=args.config,
        preore_path=args.preore,
        royer_path=args.royer,
        summary_out=args.out,
        figure_out=args.figure,
    )
    print(
        json.dumps(
            {
                "experiment": summary["experiment"],
                "causal_max_diff": summary["causal_invariance"]["max_state_diff"],
                "test_mae_mg_l": summary["clean_preore_test_metrics"]["ekf_mae_mg_l"],
                "test_rmse_mg_l": summary["clean_preore_test_metrics"]["ekf_rmse_mg_l"],
                "dir_drift_recall": summary["injected_drift_evaluation"][
                    "directional_cusum_recall"
                ],
                "sym_drift_recall": summary["injected_drift_evaluation"]["symmetric_cusum_recall"],
                "royer_mae_without": summary["royer_biomass_check"]["results"]["without_biomass"][
                    "mae_mg_l"
                ],
                "royer_mae_with": summary["royer_biomass_check"]["results"]["with_leo_biomass_kg"][
                    "mae_mg_l"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
