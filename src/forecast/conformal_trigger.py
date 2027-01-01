"""Split conformal prediction, validation calibrated blending, and trigger Pareto analysis.

Operates strictly on real Preore 20 minute raceway exit dissolved oxygen predictions.
Every CQR offset, conformal residual quantile, Timestral plus AquaPatch blend weight,
and false alert budget threshold is calibrated strictly on the chronological validation
split with embargo (target_utc < 2020-08-25T16:20:00Z). The untouched test split is
evaluated once.

Trigger replay metrics in this module are strictly OFFLINE HISTORICAL REPLAY
(`is_offline_replay: true`), NOT closed loop physical validation.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src.eval.metrics import moving_block_bootstrap_ci
from src.forecast.aeration_replay import (
    CADENCE_MIN,
    LOOKAHEAD_MINUTES,
    LOOKAHEAD_STEPS,
    PREEMPTION_WINDOW_MIN,
    VALVE_RAMP_MIN,
    _clean_json,
    _derive_threshold_strict_dev_val,
    _detect_episodes,
    _evaluate_policy,
)

VAL_START_UTC = pd.Timestamp("2020-08-11T22:00:00Z")
TEST_START_UTC = pd.Timestamp("2020-08-25T16:20:00Z")
HORIZONS_MIN: tuple[int, ...] = (20, 40, 60, 120, 180)
NOMINAL_ALPHAS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
BUDGET_FA_PER_DAY: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0)
SWEET_SPOT_BUDGETS: tuple[float, ...] = (1.0, 1.5)
FINE_ALPHA_GRID: tuple[float, ...] = tuple(round(float(a), 4) for a in np.linspace(0.01, 0.90, 179))
QUANTILE_GRID: tuple[tuple[float, str], ...] = (
    (0.05, "q05"),
    (0.10, "q10"),
    (0.25, "q25"),
    (0.50, "q50"),
    (0.75, "q75"),
    (0.90, "q90"),
    (0.95, "q95"),
)
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 42


def conformal_quantile(scores: Sequence[float] | np.ndarray, alpha: float) -> float:
    """Compute the finite sample split conformal quantile ceil((n+1)*(1-alpha))/n."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")
    arr = np.asarray(scores, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        raise ValueError("Cannot compute conformal quantile on empty score array")
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float(np.max(arr))
    if k < 1:
        return float(np.min(arr))
    return float(np.sort(arr)[k - 1])


def _prepare_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize timestamps and integer horizon minutes."""
    out = df.copy()
    out["origin_utc"] = pd.to_datetime(out["origin_utc"], utc=True)
    out["target_utc"] = pd.to_datetime(out["target_utc"], utc=True)
    out["horizon_min"] = (
        (pd.to_numeric(out["horizon_h"], errors="coerce") * 60.0).round().astype(int)
    )
    out["observed_oxygen"] = pd.to_numeric(out["observed_oxygen"], errors="coerce")
    for col in ("point_estimate", "q05", "q10", "q25", "q50", "q75", "q90", "q95"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _enforce_val_test_embargo(
    val_preds: pd.DataFrame,
    test_preds: pd.DataFrame,
    val_start_utc: pd.Timestamp,
    test_start_utc: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Enforce strict chronological embargo on validation rows and verify zero overlap."""
    val_split = val_preds.loc[val_preds["split"].astype(str) == "val"].copy()
    test_split = test_preds.loc[test_preds["split"].astype(str) == "test"].copy()

    raw_val_rows = int(len(val_split))
    val_in_window = val_split.loc[
        (val_split["origin_utc"] >= val_start_utc) & (val_split["origin_utc"] < test_start_utc)
    ].copy()
    embargo_dropped_rows = int((val_in_window["target_utc"] >= test_start_utc).sum())
    val_embargoed = val_in_window.loc[val_in_window["target_utc"] < test_start_utc].copy()

    if len(val_embargoed) == 0:
        raise ValueError("No validation rows remain after applying embargo")
    if (val_embargoed["target_utc"] >= test_start_utc).any():
        raise ValueError("Validation embargo violation: target_utc >= test_start_utc")
    if (test_split["origin_utc"] < test_start_utc).any():
        raise ValueError("Test split violation: origin_utc < test_start_utc")

    val_origins = set(val_embargoed["origin_utc"].unique())
    test_origins = set(test_split["origin_utc"].unique())
    overlap_origins = len(val_origins & test_origins)
    if overlap_origins > 0:
        raise ValueError(f"Detected {overlap_origins} overlapping origins between val and test")

    audit = {
        "val_start_utc": val_start_utc,
        "test_start_utc": test_start_utc,
        "raw_val_rows": raw_val_rows,
        "val_embargoed_rows": int(len(val_embargoed)),
        "embargo_dropped_rows": embargo_dropped_rows,
        "val_unique_origins_raw": int(val_in_window["origin_utc"].nunique()),
        "val_unique_origins_embargoed": int(len(val_origins)),
        "val_max_target_utc": val_embargoed["target_utc"].max(),
        "test_rows": int(len(test_split)),
        "test_unique_origins": int(len(test_origins)),
        "test_min_origin_utc": test_split["origin_utc"].min(),
        "test_max_origin_utc": test_split["origin_utc"].max(),
        "origin_overlap_count": int(overlap_origins),
        "val_observed_finite_rows": int(val_embargoed["observed_oxygen"].notna().sum()),
        "test_observed_finite_rows": int(test_split["observed_oxygen"].notna().sum()),
    }
    return val_embargoed, test_split, audit


def _interpolate_quantile(df: pd.DataFrame, alpha: float) -> np.ndarray:
    """Linearly interpolate a model quantile level in [0.05, 0.95] from stored quantiles."""
    levels = np.array([lvl for lvl, _ in QUANTILE_GRID], dtype=float)
    cols = [col for _, col in QUANTILE_GRID]
    mat = df[cols].to_numpy(dtype=float)

    if alpha <= levels[0]:
        return mat[:, 0].copy()
    if alpha >= levels[-1]:
        return mat[:, -1].copy()

    idx = int(np.searchsorted(levels, alpha, side="right")) - 1
    idx = max(0, min(len(levels) - 2, idx))
    lo_lvl, hi_lvl = levels[idx], levels[idx + 1]
    frac = (alpha - lo_lvl) / (hi_lvl - lo_lvl)
    if abs(frac) < 1e-12:
        return mat[:, idx].copy()
    if abs(1.0 - frac) < 1e-12:
        return mat[:, idx + 1].copy()
    return (1.0 - frac) * mat[:, idx] + frac * mat[:, idx + 1]


def _fit_convex_blend_weight(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> float:
    """Fit w in [0, 1] minimizing MAE(y_true, w * pred_a + (1 - w) * pred_b)."""
    valid = np.isfinite(y_true) & np.isfinite(pred_a) & np.isfinite(pred_b)
    y = y_true[valid]
    a = pred_a[valid]
    b = pred_b[valid]
    if len(y) == 0:
        raise ValueError("No valid paired samples to fit blend weight")

    def obj(w: float) -> float:
        return float(np.mean(np.abs(y - (w * a + (1.0 - w) * b))))

    grid = np.linspace(0.0, 1.0, 1001)
    best_w = float(grid[int(np.argmin([obj(float(w)) for w in grid]))])
    opt = minimize_scalar(
        obj,
        bounds=(max(0.0, best_w - 0.01), min(1.0, best_w + 0.01)),
        method="bounded",
        options={"xatol": 1e-6},
    )
    if opt.success and obj(float(opt.x)) <= obj(best_w):
        return float(np.clip(opt.x, 0.0, 1.0))
    return float(np.clip(best_w, 0.0, 1.0))


def _build_blend_predictions(
    val_preds: pd.DataFrame,
    test_preds: pd.DataFrame,
    timestral_model: str,
    secondary_model: str,
    blend_id: str,
    horizons_min: Sequence[int],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, float]]:
    """Fit per horizon blend weights strictly on embargoed val and materialize val/test frames."""
    weights: dict[int, float] = {}
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for h in horizons_min:
        va_a = (
            val_preds.loc[
                (val_preds["model_id"] == timestral_model) & (val_preds["horizon_min"] == h)
            ][["origin_utc", "target_utc", "observed_oxygen", "point_estimate"]]
            .rename(columns={"point_estimate": "pred_a"})
            .sort_values("origin_utc")
        )
        va_b = (
            val_preds.loc[
                (val_preds["model_id"] == secondary_model) & (val_preds["horizon_min"] == h)
            ][["origin_utc", "point_estimate"]]
            .rename(columns={"point_estimate": "pred_b"})
            .sort_values("origin_utc")
        )
        va_m = va_a.merge(va_b, on="origin_utc", how="inner")
        w_h = _fit_convex_blend_weight(
            va_m["observed_oxygen"].to_numpy(dtype=float),
            va_m["pred_a"].to_numpy(dtype=float),
            va_m["pred_b"].to_numpy(dtype=float),
        )
        weights[int(h)] = w_h
        va_m["point_estimate"] = w_h * va_m["pred_a"] + (1.0 - w_h) * va_m["pred_b"]
        va_m["horizon_min"] = int(h)
        va_m["horizon_h"] = float(h) / 60.0
        va_m["model_id"] = blend_id
        va_m["split"] = "val"
        val_parts.append(
            va_m[
                [
                    "origin_utc",
                    "target_utc",
                    "horizon_h",
                    "horizon_min",
                    "model_id",
                    "observed_oxygen",
                    "point_estimate",
                    "split",
                ]
            ]
        )

        te_a = (
            test_preds.loc[
                (test_preds["model_id"] == timestral_model) & (test_preds["horizon_min"] == h)
            ][["origin_utc", "target_utc", "observed_oxygen", "point_estimate"]]
            .rename(columns={"point_estimate": "pred_a"})
            .sort_values("origin_utc")
        )
        te_b = (
            test_preds.loc[
                (test_preds["model_id"] == secondary_model) & (test_preds["horizon_min"] == h)
            ][["origin_utc", "point_estimate"]]
            .rename(columns={"point_estimate": "pred_b"})
            .sort_values("origin_utc")
        )
        te_m = te_a.merge(te_b, on="origin_utc", how="inner")
        te_m["point_estimate"] = w_h * te_m["pred_a"] + (1.0 - w_h) * te_m["pred_b"]
        te_m["horizon_min"] = int(h)
        te_m["horizon_h"] = float(h) / 60.0
        te_m["model_id"] = blend_id
        te_m["split"] = "test"
        test_parts.append(
            te_m[
                [
                    "origin_utc",
                    "target_utc",
                    "horizon_h",
                    "horizon_min",
                    "model_id",
                    "observed_oxygen",
                    "point_estimate",
                    "split",
                ]
            ]
        )

    return (
        pd.concat(val_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
        weights,
    )


def _evaluate_blends(
    all_val: pd.DataFrame,
    all_test: pd.DataFrame,
    blend_specs: Sequence[tuple[str, str, str]],
    horizons_min: Sequence[int],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build blends, fit val weights, and evaluate test MAE with block bootstrap CIs."""
    val_frames = [all_val]
    test_frames = [all_test]
    blend_summary: dict[str, Any] = {}

    for blend_id, primary, secondary in blend_specs:
        b_val, b_test, weights = _build_blend_predictions(
            val_preds=all_val,
            test_preds=all_test,
            timestral_model=primary,
            secondary_model=secondary,
            blend_id=blend_id,
            horizons_min=horizons_min,
        )
        val_frames.append(b_val)
        test_frames.append(b_test)

        per_horizon: dict[str, Any] = {}
        ref_models = [primary, secondary]
        if primary != "T1_28M":
            ref_models.append("T1_28M")

        blend_maes: list[float] = []
        ref_maes_acc: dict[str, list[float]] = {m: [] for m in ref_models}

        for h in horizons_min:
            hb = b_test.loc[b_test["horizon_min"] == h].sort_values("origin_utc")
            hv = b_val.loc[b_val["horizon_min"] == h].sort_values("origin_utc")
            y_te = hb["observed_oxygen"].to_numpy(dtype=float)
            p_te = hb["point_estimate"].to_numpy(dtype=float)
            valid_te = np.isfinite(y_te) & np.isfinite(p_te)
            err_b = np.abs(y_te[valid_te] - p_te[valid_te])
            mae_b = float(np.mean(err_b))
            rmse_b = float(np.sqrt(np.mean((y_te[valid_te] - p_te[valid_te]) ** 2)))
            blend_maes.append(mae_b)

            y_va = hv["observed_oxygen"].to_numpy(dtype=float)
            p_va = hv["point_estimate"].to_numpy(dtype=float)
            valid_va = np.isfinite(y_va) & np.isfinite(p_va)
            mae_b_val = float(np.mean(np.abs(y_va[valid_va] - p_va[valid_va])))

            comparisons: dict[str, Any] = {}
            for ref in ref_models:
                hr = all_test.loc[(all_test["model_id"] == ref) & (all_test["horizon_min"] == h)][
                    ["origin_utc", "point_estimate"]
                ].rename(columns={"point_estimate": "ref_pred"})
                merged = hb.merge(hr, on="origin_utc", how="inner")
                ym = merged["observed_oxygen"].to_numpy(dtype=float)
                pm = merged["point_estimate"].to_numpy(dtype=float)
                rm = merged["ref_pred"].to_numpy(dtype=float)
                ok = np.isfinite(ym) & np.isfinite(pm) & np.isfinite(rm)
                err_ref = np.abs(ym[ok] - rm[ok])
                err_bl = np.abs(ym[ok] - pm[ok])
                mae_ref = float(np.mean(err_ref))
                ref_maes_acc[ref].append(mae_ref)
                # Positive boot diff favors blend (err_ref - err_blend).
                boot = moving_block_bootstrap_ci(
                    diffs=err_ref - err_bl,
                    timestamps=merged.loc[ok, "origin_utc"],
                    n_resamples=BOOTSTRAP_RESAMPLES,
                    seed=BOOTSTRAP_SEED,
                    ci_level=0.95,
                )
                comparisons[ref] = {
                    "ref_mae": mae_ref,
                    "blend_minus_ref_mae": float(mae_b - mae_ref),
                    "ref_minus_blend_mae": float(mae_ref - mae_b),
                    "pct_mae_change": float(100.0 * (mae_b - mae_ref) / mae_ref)
                    if mae_ref > 0
                    else None,
                    "ci_95_ref_minus_blend_low": boot["ci_low"],
                    "ci_95_ref_minus_blend_high": boot["ci_high"],
                    "ci_95_blend_minus_ref_low": (
                        float(-boot["ci_high"]) if boot["ci_high"] is not None else None
                    ),
                    "ci_95_blend_minus_ref_high": (
                        float(-boot["ci_low"]) if boot["ci_low"] is not None else None
                    ),
                    "block_length": boot["block_length"],
                    "n_independent_blocks": boot["n_independent_blocks"],
                    "verdict": boot["verdict"],
                }

            per_horizon[str(h)] = {
                "horizon_min": int(h),
                "weight_primary": float(weights[h]),
                "weight_secondary": float(1.0 - weights[h]),
                "n_val": int(valid_va.sum()),
                "n_test": int(valid_te.sum()),
                "val_mae": mae_b_val,
                "test_mae": mae_b,
                "test_rmse": rmse_b,
                "vs_models": comparisons,
            }

        blend_summary[blend_id] = {
            "primary_model": primary,
            "secondary_model": secondary,
            "weights_primary_by_horizon_min": {str(h): float(w) for h, w in weights.items()},
            "mean_test_mae_across_horizons": float(np.mean(blend_maes)),
            "mean_ref_test_mae_across_horizons": {
                ref: float(np.mean(vals)) for ref, vals in ref_maes_acc.items()
            },
            "per_horizon": per_horizon,
        }

    merged_val = pd.concat(val_frames, ignore_index=True, sort=False)
    merged_test = pd.concat(test_frames, ignore_index=True, sort=False)
    return merged_val, merged_test, blend_summary


def _run_cqr_analysis(
    val_preds: pd.DataFrame,
    test_preds: pd.DataFrame,
    quantile_models: Sequence[str],
    point_models: Sequence[str],
    horizons_min: Sequence[int],
) -> dict[str, Any]:
    """Run two sided CQR (80% and 90%) plus one sided lower bound conformal offsets."""
    two_sided_specs = (
        ("80", 0.20, "q10", "q90"),
        ("90", 0.10, "q05", "q95"),
    )
    two_sided_out: dict[str, Any] = {}
    one_sided_cqr_out: dict[str, Any] = {}

    for model_id in quantile_models:
        model_two: dict[str, Any] = {}
        for level_key, alpha, lo_col, hi_col in two_sided_specs:
            per_h: dict[str, Any] = {}
            raw_covs: list[float] = []
            cal_covs: list[float] = []
            raw_widths: list[float] = []
            cal_widths: list[float] = []

            for h in horizons_min:
                va = val_preds.loc[
                    (val_preds["model_id"] == model_id) & (val_preds["horizon_min"] == h)
                ]
                te = test_preds.loc[
                    (test_preds["model_id"] == model_id) & (test_preds["horizon_min"] == h)
                ]
                y_va = va["observed_oxygen"].to_numpy(dtype=float)
                lo_va = va[lo_col].to_numpy(dtype=float)
                hi_va = va[hi_col].to_numpy(dtype=float)
                ok_va = np.isfinite(y_va) & np.isfinite(lo_va) & np.isfinite(hi_va)
                scores = np.maximum(lo_va[ok_va] - y_va[ok_va], y_va[ok_va] - hi_va[ok_va])
                q_hat = conformal_quantile(scores, alpha=alpha)

                y_te = te["observed_oxygen"].to_numpy(dtype=float)
                lo_te = te[lo_col].to_numpy(dtype=float)
                hi_te = te[hi_col].to_numpy(dtype=float)
                ok_te = np.isfinite(y_te) & np.isfinite(lo_te) & np.isfinite(hi_te)

                yt = y_te[ok_te]
                raw_lo = np.maximum(0.0, lo_te[ok_te])
                raw_hi = hi_te[ok_te]
                cal_lo = np.maximum(0.0, lo_te[ok_te] - q_hat)
                cal_hi = hi_te[ok_te] + q_hat

                raw_cov = float(np.mean((yt >= raw_lo) & (yt <= raw_hi)))
                cal_cov = float(np.mean((yt >= cal_lo) & (yt <= cal_hi)))
                raw_w = float(np.mean(raw_hi - raw_lo))
                cal_w = float(np.mean(cal_hi - cal_lo))

                raw_covs.append(raw_cov)
                cal_covs.append(cal_cov)
                raw_widths.append(raw_w)
                cal_widths.append(cal_w)

                per_h[str(h)] = {
                    "horizon_min": int(h),
                    "n_val": int(ok_va.sum()),
                    "n_test": int(ok_te.sum()),
                    "q_hat": q_hat,
                    "target_coverage": float(1.0 - alpha),
                    "raw_coverage": raw_cov,
                    "cqr_coverage": cal_cov,
                    "raw_miscoverage_gap": float(raw_cov - (1.0 - alpha)),
                    "cqr_miscoverage_gap": float(cal_cov - (1.0 - alpha)),
                    "raw_mean_width": raw_w,
                    "cqr_mean_width": cal_w,
                    "width_delta": float(cal_w - raw_w),
                    "width_pct_change": float(100.0 * (cal_w - raw_w) / raw_w)
                    if raw_w > 0
                    else None,
                }

            model_two[level_key] = {
                "nominal_level": float(1.0 - alpha),
                "alpha": float(alpha),
                "low_col": lo_col,
                "high_col": hi_col,
                "mean_raw_coverage": float(np.mean(raw_covs)),
                "mean_cqr_coverage": float(np.mean(cal_covs)),
                "mean_raw_width": float(np.mean(raw_widths)),
                "mean_cqr_width": float(np.mean(cal_widths)),
                "per_horizon": per_h,
            }
        two_sided_out[model_id] = model_two

        # One sided lower bound CQR offsets s_i = q_low_i - y_i for q05, q10, q25, q50.
        model_one: dict[str, Any] = {}
        for q_col, q_alpha in (("q05", 0.05), ("q10", 0.10), ("q25", 0.25), ("q50", 0.50)):
            per_hq: dict[str, Any] = {}
            for h in horizons_min:
                va = val_preds.loc[
                    (val_preds["model_id"] == model_id) & (val_preds["horizon_min"] == h)
                ]
                te = test_preds.loc[
                    (test_preds["model_id"] == model_id) & (test_preds["horizon_min"] == h)
                ]
                y_va = va["observed_oxygen"].to_numpy(dtype=float)
                q_va = va[q_col].to_numpy(dtype=float)
                ok_va = np.isfinite(y_va) & np.isfinite(q_va)
                s_hat = conformal_quantile(q_va[ok_va] - y_va[ok_va], alpha=q_alpha)

                y_te = te["observed_oxygen"].to_numpy(dtype=float)
                q_te = te[q_col].to_numpy(dtype=float)
                ok_te = np.isfinite(y_te) & np.isfinite(q_te)
                raw_cov = float(np.mean(y_te[ok_te] >= np.maximum(0.0, q_te[ok_te])))
                cal_cov = float(np.mean(y_te[ok_te] >= np.maximum(0.0, q_te[ok_te] - s_hat)))

                per_hq[str(h)] = {
                    "horizon_min": int(h),
                    "alpha": float(q_alpha),
                    "target_lower_coverage": float(1.0 - q_alpha),
                    "n_val": int(ok_va.sum()),
                    "n_test": int(ok_te.sum()),
                    "s_hat": s_hat,
                    "raw_lower_coverage": raw_cov,
                    "cqr_lower_coverage": cal_cov,
                }
            model_one[q_col] = per_hq
        one_sided_cqr_out[model_id] = model_one

    # One sided residual conformal offsets r_i = y_hat_i - y_i for point and blend models.
    one_sided_residual_out: dict[str, Any] = {}
    for model_id in point_models:
        model_res: dict[str, Any] = {}
        for alpha in (0.05, 0.10, 0.25, 0.50):
            key = f"alpha_{alpha:.2f}"
            per_hr: dict[str, Any] = {}
            for h in horizons_min:
                va = val_preds.loc[
                    (val_preds["model_id"] == model_id) & (val_preds["horizon_min"] == h)
                ]
                te = test_preds.loc[
                    (test_preds["model_id"] == model_id) & (test_preds["horizon_min"] == h)
                ]
                y_va = va["observed_oxygen"].to_numpy(dtype=float)
                p_va = va["point_estimate"].to_numpy(dtype=float)
                ok_va = np.isfinite(y_va) & np.isfinite(p_va)
                r_hat = conformal_quantile(p_va[ok_va] - y_va[ok_va], alpha=alpha)

                y_te = te["observed_oxygen"].to_numpy(dtype=float)
                p_te = te["point_estimate"].to_numpy(dtype=float)
                ok_te = np.isfinite(y_te) & np.isfinite(p_te)
                raw_cov = float(np.mean(y_te[ok_te] >= p_te[ok_te]))
                cal_cov = float(np.mean(y_te[ok_te] >= np.maximum(0.0, p_te[ok_te] - r_hat)))
                per_hr[str(h)] = {
                    "horizon_min": int(h),
                    "alpha": float(alpha),
                    "target_lower_coverage": float(1.0 - alpha),
                    "n_val": int(ok_va.sum()),
                    "n_test": int(ok_te.sum()),
                    "r_hat": r_hat,
                    "raw_lower_coverage": raw_cov,
                    "conformal_lower_coverage": cal_cov,
                }
            model_res[key] = per_hr
        one_sided_residual_out[model_id] = model_res

    return {
        "two_sided_cqr": two_sided_out,
        "one_sided_lower_cqr": one_sided_cqr_out,
        "one_sided_lower_residual": one_sided_residual_out,
    }


def _extract_horizon_matrices(
    df: pd.DataFrame,
    timeline: pd.DatetimeIndex,
    model_id: str,
    lookahead_minutes: Sequence[int],
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Align model point_estimate and observed_oxygen arrays per lookahead horizon."""
    sub = df.loc[df["model_id"] == model_id]
    preds_map: dict[int, np.ndarray] = {}
    obs_map: dict[int, np.ndarray] = {}
    for h in lookahead_minutes:
        hs = sub.loc[sub["horizon_min"] == h].set_index("origin_utc")
        preds_map[int(h)] = (
            pd.to_numeric(hs["point_estimate"], errors="coerce")
            .reindex(timeline)
            .to_numpy(dtype=float)
        )
        obs_map[int(h)] = (
            pd.to_numeric(hs["observed_oxygen"], errors="coerce")
            .reindex(timeline)
            .to_numpy(dtype=float)
        )
    return preds_map, obs_map


def _build_conformal_scores_for_family(
    val_preds: pd.DataFrame,
    test_preds: pd.DataFrame,
    val_timeline: pd.DatetimeIndex,
    test_timeline: pd.DatetimeIndex,
    model_id: str,
    kind: str,
    alpha: float,
    lookahead_minutes: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, dict[int, float]]:
    """Return (val_min_lower_bound, test_min_lower_bound, offsets_by_h) for one alpha."""
    val_sub = val_preds.loc[val_preds["model_id"] == model_id]
    test_sub = test_preds.loc[test_preds["model_id"] == model_id]

    val_lows: list[np.ndarray] = []
    test_lows: list[np.ndarray] = []
    offsets: dict[int, float] = {}

    for h in lookahead_minutes:
        vh = val_sub.loc[val_sub["horizon_min"] == h].sort_values("origin_utc")
        th = test_sub.loc[test_sub["horizon_min"] == h].sort_values("origin_utc")

        y_va = vh["observed_oxygen"].to_numpy(dtype=float)
        if kind == "cqr_quantile":
            raw_va = _interpolate_quantile(vh, alpha)
            raw_te = _interpolate_quantile(th, alpha)
        else:
            raw_va = vh["point_estimate"].to_numpy(dtype=float)
            raw_te = th["point_estimate"].to_numpy(dtype=float)

        ok_va = np.isfinite(y_va) & np.isfinite(raw_va)
        offset_h = conformal_quantile(raw_va[ok_va] - y_va[ok_va], alpha=alpha)
        offsets[int(h)] = offset_h

        val_ser = pd.Series(np.maximum(0.0, raw_va - offset_h), index=vh["origin_utc"])
        test_ser = pd.Series(np.maximum(0.0, raw_te - offset_h), index=th["origin_utc"])

        val_lows.append(val_ser.reindex(val_timeline).to_numpy(dtype=float))
        test_lows.append(test_ser.reindex(test_timeline).to_numpy(dtype=float))

    val_stack = np.vstack(val_lows)
    test_stack = np.vstack(test_lows)
    val_min = np.full(val_stack.shape[1], np.nan, dtype=float)
    val_any = np.isfinite(val_stack).any(axis=0)
    if val_any.any():
        val_min[val_any] = np.nanmin(val_stack[:, val_any], axis=0)
    test_min = np.full(test_stack.shape[1], np.nan, dtype=float)
    test_any = np.isfinite(test_stack).any(axis=0)
    if test_any.any():
        test_min[test_any] = np.nanmin(test_stack[:, test_any], axis=0)
    return val_min, test_min, offsets


def _build_raw_anchor_trigger(
    test_preds: pd.DataFrame,
    test_timeline: pd.DatetimeIndex,
    test_obs: np.ndarray,
    model_id: str | None,
    field: str | None,
    threshold: float,
    lookahead_minutes: Sequence[int],
) -> np.ndarray:
    """Build uncalibrated baseline trigger mask aligned to test_timeline."""
    if model_id is None or field is None:
        return np.isfinite(test_obs) & (test_obs < threshold)
    sub = test_preds.loc[
        (test_preds["model_id"] == model_id) & (test_preds["horizon_min"].isin(lookahead_minutes))
    ]
    grouped = sub.groupby("origin_utc")[field].agg(
        lambda s: (
            float(np.nanmin(s.to_numpy(dtype=float)))
            if np.isfinite(s.to_numpy(dtype=float)).any()
            else np.nan
        )
    )
    arr = grouped.reindex(test_timeline).to_numpy(dtype=float)
    return np.isfinite(arr) & (arr < threshold)


def _select_budget_point(
    candidates: Sequence[dict[str, Any]],
    budget_fa_per_day: float,
) -> dict[str, Any]:
    """Select optimal alpha strictly on validation metrics subject to FA/day budget."""
    feasible = [c for c in candidates if c["val_false_alerts_per_day"] <= budget_fa_per_day + 1e-12]
    if feasible:
        chosen = max(
            feasible,
            key=lambda c: (
                c["val_preemption_rate"] if c["val_preemption_rate"] is not None else -1.0,
                c["val_avoided_exposure_min"],
                -c["val_false_alerts_per_day"],
                c["alpha"],
            ),
        )
        return {"budget_feasible_on_val": True, "selected": chosen}
    # If even the strictest candidate exceeds budget on val, pick lowest val FA/day.
    fallback = min(
        candidates,
        key=lambda c: (
            c["val_false_alerts_per_day"],
            -(c["val_preemption_rate"] if c["val_preemption_rate"] is not None else -1.0),
            -c["alpha"],
        ),
    )
    return {"budget_feasible_on_val": False, "selected": fallback}


def _run_pareto_analysis(
    df_full: pd.DataFrame,
    val_preds: pd.DataFrame,
    test_preds: pd.DataFrame,
    val_start_utc: pd.Timestamp,
    test_start_utc: pd.Timestamp,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run validation calibrated CQR/conformal trigger Pareto analysis (offline replay)."""
    p10_thr = _derive_threshold_strict_dev_val(df_full, val_start_utc, test_start_utc, 0.10)
    val_df = (
        df_full.loc[(df_full["time_utc"] >= val_start_utc) & (df_full["time_utc"] < test_start_utc)]
        .sort_values("time_utc")
        .reset_index(drop=True)
    )
    test_df = (
        df_full.loc[df_full["time_utc"] >= test_start_utc]
        .sort_values("time_utc")
        .reset_index(drop=True)
    )

    val_timeline = pd.DatetimeIndex(val_df["time_utc"])
    val_obs = pd.to_numeric(val_df["oxygen_value"], errors="coerce").to_numpy(dtype=float)
    test_timeline = pd.DatetimeIndex(test_df["time_utc"])
    test_obs = pd.to_numeric(test_df["oxygen_value"], errors="coerce").to_numpy(dtype=float)

    threshold_defs = (
        ("dev_val_p10", "Dev plus val p10 (9.63 mg/L)", p10_thr),
        ("operational_8_5", "Operational buffer (8.50 mg/L)", 8.5),
    )

    family_defs = (
        ("T1_28M_CQR", "T1_28M", "cqr_quantile", "Timestral 28M CQR"),
        ("T1_5M_CQR", "T1", "cqr_quantile", "Timestral 5M CQR"),
        (
            "Blend_T1_28M_AquaPatch_Conformal",
            "Blend_T1_28M_AquaPatch",
            "residual_conformal",
            "Blend T1 28M AquaPatch conformal",
        ),
        (
            "Blend_T1_5M_AquaPatch_Conformal",
            "Blend_T1_5M_AquaPatch",
            "residual_conformal",
            "Blend T1 5M AquaPatch conformal",
        ),
        ("AquaPatch_Conformal", "AquaPatch", "residual_conformal", "AquaPatch conformal"),
        ("X_res_Conformal", "X_res", "residual_conformal", "XGBoost residual conformal"),
    )

    anchor_defs = (
        ("reactive_probe", None, None, "Reactive probe"),
        ("T1_28M_median_raw", "T1_28M", "point_estimate", "T1 28M median uncalibrated"),
        ("T1_28M_q10_raw", "T1_28M", "q10", "T1 28M q10 uncalibrated"),
        ("T1_5M_median_raw", "T1", "point_estimate", "T1 5M median uncalibrated"),
        ("AquaPatch_point_raw", "AquaPatch", "point_estimate", "AquaPatch uncalibrated"),
        ("X_res_point_raw", "X_res", "point_estimate", "XGBoost residual uncalibrated"),
    )

    # Precompute fine alpha lower bounds once (independent of threshold).
    fine_cache: dict[str, dict[float, tuple[np.ndarray, np.ndarray, dict[int, float]]]] = {}
    for fam_id, model_id, kind, _ in family_defs:
        alpha_map: dict[float, tuple[np.ndarray, np.ndarray, dict[int, float]]] = {}
        for alpha in FINE_ALPHA_GRID:
            alpha_map[alpha] = _build_conformal_scores_for_family(
                val_preds=val_preds,
                test_preds=test_preds,
                val_timeline=val_timeline,
                test_timeline=test_timeline,
                model_id=model_id,
                kind=kind,
                alpha=alpha,
                lookahead_minutes=LOOKAHEAD_MINUTES,
            )
        fine_cache[fam_id] = alpha_map

    csv_rows: list[dict[str, Any]] = []
    thresholds_summary: dict[str, Any] = {}

    for thr_id, thr_label, thr_val in threshold_defs:
        val_eps = _detect_episodes(val_timeline, val_obs, thr_val, CADENCE_MIN)
        test_eps = _detect_episodes(test_timeline, test_obs, thr_val, CADENCE_MIN)
        val_react = np.isfinite(val_obs) & (val_obs < thr_val)
        test_react = np.isfinite(test_obs) & (test_obs < thr_val)

        # Uncalibrated anchors on test.
        anchors_out: dict[str, Any] = {}
        for anc_id, m_id, field, anc_label in anchor_defs:
            te_trig = _build_raw_anchor_trigger(
                test_preds=test_preds,
                test_timeline=test_timeline,
                test_obs=test_obs,
                model_id=m_id,
                field=field,
                threshold=thr_val,
                lookahead_minutes=LOOKAHEAD_MINUTES,
            )
            te_res = _evaluate_policy(
                timeline_times=test_timeline,
                obs_values=test_obs,
                episodes=test_eps,
                trigger=te_trig,
                reactive_trigger=test_react,
                threshold=thr_val,
                cadence_min=CADENCE_MIN,
                valve_ramp_min=VALVE_RAMP_MIN,
                preemption_window_min=PREEMPTION_WINDOW_MIN,
                lookahead_steps=LOOKAHEAD_STEPS,
            )
            te_res["label"] = anc_label
            te_res["policy_id"] = anc_id
            anchors_out[anc_id] = te_res
            csv_rows.append(
                {
                    "is_offline_replay": True,
                    "threshold_id": thr_id,
                    "threshold_mg_l": float(thr_val),
                    "policy_family": anc_id,
                    "policy_kind": "uncalibrated_anchor",
                    "label": anc_label,
                    "alpha": np.nan,
                    "target_budget_fa_per_day": np.nan,
                    "budget_feasible_on_val": np.nan,
                    "val_preemption_rate": np.nan,
                    "val_false_alerts_per_day": np.nan,
                    "val_avoided_exposure_min": np.nan,
                    "test_episodes_total": te_res["episodes_total"],
                    "test_episodes_preempted": te_res["episodes_preempted"],
                    "test_preemption_rate": te_res["preemption_rate"],
                    "test_mean_lead_min": te_res["mean_lead_min"],
                    "test_avoided_exposure_min": te_res["avoided_exposure_min"],
                    "test_duty_overhead_hours_per_day": te_res["duty_overhead_hours_per_day"],
                    "test_false_alerts_per_day": te_res["false_alerts_per_day"],
                    "offset_20m": np.nan,
                    "offset_40m": np.nan,
                    "offset_60m": np.nan,
                }
            )

        families_out: dict[str, Any] = {}
        for fam_id, _model_id, kind, fam_label in family_defs:
            alpha_map = fine_cache[fam_id]
            fine_evals: list[dict[str, Any]] = []
            nominal_curve: list[dict[str, Any]] = []

            for alpha in FINE_ALPHA_GRID:
                val_min, test_min, offsets = alpha_map[alpha]
                val_trig = np.isfinite(val_min) & (val_min < thr_val)
                test_trig = np.isfinite(test_min) & (test_min < thr_val)
                v_res = _evaluate_policy(
                    timeline_times=val_timeline,
                    obs_values=val_obs,
                    episodes=val_eps,
                    trigger=val_trig,
                    reactive_trigger=val_react,
                    threshold=thr_val,
                    cadence_min=CADENCE_MIN,
                    valve_ramp_min=VALVE_RAMP_MIN,
                    preemption_window_min=PREEMPTION_WINDOW_MIN,
                    lookahead_steps=LOOKAHEAD_STEPS,
                )
                t_res = _evaluate_policy(
                    timeline_times=test_timeline,
                    obs_values=test_obs,
                    episodes=test_eps,
                    trigger=test_trig,
                    reactive_trigger=test_react,
                    threshold=thr_val,
                    cadence_min=CADENCE_MIN,
                    valve_ramp_min=VALVE_RAMP_MIN,
                    preemption_window_min=PREEMPTION_WINDOW_MIN,
                    lookahead_steps=LOOKAHEAD_STEPS,
                )
                rec = {
                    "alpha": float(alpha),
                    "offsets_by_horizon_min": {str(h): float(v) for h, v in offsets.items()},
                    "val_episodes_total": v_res["episodes_total"],
                    "val_episodes_preempted": v_res["episodes_preempted"],
                    "val_preemption_rate": v_res["preemption_rate"],
                    "val_false_alerts_per_day": v_res["false_alerts_per_day"],
                    "val_avoided_exposure_min": v_res["avoided_exposure_min"],
                    "val_mean_lead_min": v_res["mean_lead_min"],
                    "val_duty_overhead_hours_per_day": v_res["duty_overhead_hours_per_day"],
                    "test_episodes_total": t_res["episodes_total"],
                    "test_episodes_preempted": t_res["episodes_preempted"],
                    "test_preemption_rate": t_res["preemption_rate"],
                    "test_false_alerts_per_day": t_res["false_alerts_per_day"],
                    "test_avoided_exposure_min": t_res["avoided_exposure_min"],
                    "test_mean_lead_min": t_res["mean_lead_min"],
                    "test_median_lead_min": t_res["median_lead_min"],
                    "test_duty_overhead_hours_per_day": t_res["duty_overhead_hours_per_day"],
                    "test_n_triggers": t_res["n_triggers"],
                    "test_n_false_alerts": t_res["n_false_alerts"],
                }
                fine_evals.append(rec)

                if any(abs(alpha - na) < 1e-6 for na in NOMINAL_ALPHAS):
                    nominal_curve.append(rec)
                    csv_rows.append(
                        {
                            "is_offline_replay": True,
                            "threshold_id": thr_id,
                            "threshold_mg_l": float(thr_val),
                            "policy_family": fam_id,
                            "policy_kind": "nominal_conformal_alpha",
                            "label": fam_label,
                            "alpha": float(alpha),
                            "target_budget_fa_per_day": np.nan,
                            "budget_feasible_on_val": np.nan,
                            "val_preemption_rate": rec["val_preemption_rate"],
                            "val_false_alerts_per_day": rec["val_false_alerts_per_day"],
                            "val_avoided_exposure_min": rec["val_avoided_exposure_min"],
                            "test_episodes_total": rec["test_episodes_total"],
                            "test_episodes_preempted": rec["test_episodes_preempted"],
                            "test_preemption_rate": rec["test_preemption_rate"],
                            "test_mean_lead_min": rec["test_mean_lead_min"],
                            "test_avoided_exposure_min": rec["test_avoided_exposure_min"],
                            "test_duty_overhead_hours_per_day": rec[
                                "test_duty_overhead_hours_per_day"
                            ],
                            "test_false_alerts_per_day": rec["test_false_alerts_per_day"],
                            "offset_20m": offsets[20],
                            "offset_40m": offsets[40],
                            "offset_60m": offsets[60],
                        }
                    )

            budget_points: dict[str, Any] = {}
            for budget in BUDGET_FA_PER_DAY:
                choice = _select_budget_point(fine_evals, budget_fa_per_day=budget)
                sel = choice["selected"]
                bkey = f"{budget:.1f}"
                budget_points[bkey] = {
                    "target_budget_fa_per_day": float(budget),
                    "budget_feasible_on_val": bool(choice["budget_feasible_on_val"]),
                    **sel,
                }
                csv_rows.append(
                    {
                        "is_offline_replay": True,
                        "threshold_id": thr_id,
                        "threshold_mg_l": float(thr_val),
                        "policy_family": fam_id,
                        "policy_kind": "val_budget_calibrated",
                        "label": fam_label,
                        "alpha": sel["alpha"],
                        "target_budget_fa_per_day": float(budget),
                        "budget_feasible_on_val": bool(choice["budget_feasible_on_val"]),
                        "val_preemption_rate": sel["val_preemption_rate"],
                        "val_false_alerts_per_day": sel["val_false_alerts_per_day"],
                        "val_avoided_exposure_min": sel["val_avoided_exposure_min"],
                        "test_episodes_total": sel["test_episodes_total"],
                        "test_episodes_preempted": sel["test_episodes_preempted"],
                        "test_preemption_rate": sel["test_preemption_rate"],
                        "test_mean_lead_min": sel["test_mean_lead_min"],
                        "test_avoided_exposure_min": sel["test_avoided_exposure_min"],
                        "test_duty_overhead_hours_per_day": sel["test_duty_overhead_hours_per_day"],
                        "test_false_alerts_per_day": sel["test_false_alerts_per_day"],
                        "offset_20m": sel["offsets_by_horizon_min"]["20"],
                        "offset_40m": sel["offsets_by_horizon_min"]["40"],
                        "offset_60m": sel["offsets_by_horizon_min"]["60"],
                    }
                )

            families_out[fam_id] = {
                "label": fam_label,
                "kind": kind,
                "nominal_curve": nominal_curve,
                "val_budget_points": budget_points,
                "fine_curve_compact": [
                    {
                        "alpha": r["alpha"],
                        "val_fa": r["val_false_alerts_per_day"],
                        "val_pre": r["val_preemption_rate"],
                        "test_fa": r["test_false_alerts_per_day"],
                        "test_pre": r["test_preemption_rate"],
                    }
                    for r in fine_evals
                ],
            }

        # Identify best val selected sweet spot for <=1.0 and <=1.5 FA/day across families.
        sweet_spots: dict[str, Any] = {}
        for budget in SWEET_SPOT_BUDGETS:
            bkey = f"{budget:.1f}"
            best_fam_id = max(
                families_out.keys(),
                key=lambda fid: (
                    1
                    if families_out[fid]["val_budget_points"][bkey]["budget_feasible_on_val"]
                    else 0,
                    families_out[fid]["val_budget_points"][bkey]["val_preemption_rate"] or -1.0,
                    families_out[fid]["val_budget_points"][bkey]["val_avoided_exposure_min"],
                    -families_out[fid]["val_budget_points"][bkey]["val_false_alerts_per_day"],
                ),
            )
            sweet_spots[bkey] = {
                "budget_fa_per_day": float(budget),
                "selected_on_val_family": best_fam_id,
                **families_out[best_fam_id]["val_budget_points"][bkey],
            }

        thresholds_summary[thr_id] = {
            "label": thr_label,
            "threshold_mg_l": float(thr_val),
            "val_episodes_total": int(len(val_eps)),
            "test_episodes_total": int(len(test_eps)),
            "uncalibrated_anchors": anchors_out,
            "conformal_families": families_out,
            "val_selected_sweet_spots": sweet_spots,
        }

    summary = {
        "is_offline_replay": True,
        "val_days": float((len(val_timeline) * CADENCE_MIN) / 1440.0),
        "test_days": float((len(test_timeline) * CADENCE_MIN) / 1440.0),
        "nominal_alphas": list(NOMINAL_ALPHAS),
        "budget_fa_per_day": list(BUDGET_FA_PER_DAY),
        "thresholds": thresholds_summary,
    }
    return pd.DataFrame(csv_rows), summary


def _render_pareto_figure(pareto_summary: dict[str, Any], out_path: Path) -> None:
    """Render two panel preemption vs false alerts per day Pareto figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8), sharey=True)

    family_styles = (
        ("T1_28M_CQR", "Timestral 28M CQR", "#1d4ed8", "-", 2.3),
        ("T1_5M_CQR", "Timestral 5M CQR", "#0ea5e9", "--", 1.9),
        (
            "Blend_T1_28M_AquaPatch_Conformal",
            "Blend T1 28M AquaPatch",
            "#059669",
            "-.",
            2.1,
        ),
        ("AquaPatch_Conformal", "AquaPatch conformal", "#d97706", ":", 1.9),
    )

    panel_order = (
        ("dev_val_p10", "Dev plus val p10 (9.63 mg/L, 26 test episodes)"),
        ("operational_8_5", "Operational buffer (8.50 mg/L, 18 test episodes)"),
    )

    for ax, (thr_id, title) in zip(axes, panel_order, strict=True):
        tinfo = pareto_summary["thresholds"][thr_id]
        fams = tinfo["conformal_families"]
        anchors = tinfo["uncalibrated_anchors"]

        # Subtle vertical reference lines for false alert budgets.
        ax.axvline(1.0, color="#6b7280", linestyle=":", linewidth=1.0, alpha=0.65)
        ax.axvline(1.5, color="#9ca3af", linestyle=":", linewidth=1.0, alpha=0.55)
        label_y = 95.0 if thr_id == "operational_8_5" else 2.0
        label_va = "top" if thr_id == "operational_8_5" else "bottom"
        ax.text(
            1.02,
            label_y,
            "1.0 FA/d",
            fontsize=7.3,
            color="#4b5563",
            rotation=90,
            va=label_va,
        )
        ax.text(
            1.52,
            label_y,
            "1.5 FA/d",
            fontsize=7.3,
            color="#6b7280",
            rotation=90,
            va=label_va,
        )

        # Plot nominal conformal risk curves on untouched test.
        for fam_id, label, color, ls, lw in family_styles:
            pts = sorted(
                fams[fam_id]["nominal_curve"], key=lambda r: r["test_false_alerts_per_day"]
            )
            xs = [float(r["test_false_alerts_per_day"]) for r in pts]
            ys = [100.0 * float(r["test_preemption_rate"] or 0.0) for r in pts]
            ax.plot(
                xs,
                ys,
                linestyle=ls,
                linewidth=lw,
                color=color,
                marker="o",
                markersize=4.5,
                alpha=0.92,
                label=label,
            )

        # Plot uncalibrated anchors.
        med = anchors["T1_28M_median_raw"]
        q10 = anchors["T1_28M_q10_raw"]
        ax.scatter(
            [med["false_alerts_per_day"]],
            [100.0 * (med["preemption_rate"] or 0.0)],
            marker="s",
            s=90,
            color="#111827",
            zorder=6,
            label="T1 28M median (uncalibrated)",
        )
        ax.scatter(
            [q10["false_alerts_per_day"]],
            [100.0 * (q10["preemption_rate"] or 0.0)],
            marker="D",
            s=82,
            color="#dc2626",
            zorder=6,
            label="T1 28M q10 (uncalibrated)",
        )

        # Highlight T1_28M_CQR budget calibrated points (<=1.0 and <=1.5 FA/d on val).
        cqr1 = fams["T1_28M_CQR"]["val_budget_points"]["1.0"]
        cqr15 = fams["T1_28M_CQR"]["val_budget_points"]["1.5"]
        ax.scatter(
            [cqr1["test_false_alerts_per_day"]],
            [100.0 * (cqr1["test_preemption_rate"] or 0.0)],
            marker="*",
            s=290,
            color="#f59e0b",
            edgecolors="#111827",
            linewidths=0.9,
            zorder=8,
            label="T1 28M CQR (val budget 1.0 FA/d)",
        )
        ax.scatter(
            [cqr15["test_false_alerts_per_day"]],
            [100.0 * (cqr15["test_preemption_rate"] or 0.0)],
            marker="P",
            s=155,
            color="#7c3aed",
            edgecolors="#111827",
            linewidths=0.8,
            zorder=8,
            label="T1 28M CQR (val budget 1.5 FA/d)",
        )

        # Clean annotations positioned in open whitespace.
        if thr_id == "dev_val_p10":
            ax.annotate(
                f"T1 28M CQR (1.5 FA/d val):\n{100.0 * (cqr15['test_preemption_rate'] or 0.0):.1f}% at "
                f"{cqr15['test_false_alerts_per_day']:.2f} FA/d",
                xy=(
                    cqr15["test_false_alerts_per_day"],
                    100.0 * (cqr15["test_preemption_rate"] or 0.0),
                ),
                xytext=(2.6, 22.0),
                fontsize=7.6,
                fontweight="bold",
                color="#4c1d95",
                bbox={
                    "boxstyle": "round,pad=0.28",
                    "fc": "#f5f3ff",
                    "ec": "#7c3aed",
                    "alpha": 0.94,
                },
                arrowprops={"arrowstyle": "->", "color": "#6d28d9", "lw": 0.95},
            )
            ax.annotate(
                f"T1 28M q10\n{100.0 * (q10['preemption_rate'] or 0.0):.1f}%, "
                f"{q10['false_alerts_per_day']:.2f} FA/d",
                xy=(q10["false_alerts_per_day"], 100.0 * (q10["preemption_rate"] or 0.0)),
                xytext=(5.15, 76.0),
                fontsize=7.4,
                color="#991b1b",
                arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 0.85},
            )
        else:
            ax.annotate(
                f"T1 28M CQR (val <=1.0 FA/d):\n{100.0 * (cqr1['test_preemption_rate'] or 0.0):.1f}% at "
                f"{cqr1['test_false_alerts_per_day']:.2f} FA/d",
                xy=(
                    cqr1["test_false_alerts_per_day"],
                    100.0 * (cqr1["test_preemption_rate"] or 0.0),
                ),
                xytext=(2.2, 10.0),
                fontsize=7.6,
                fontweight="bold",
                color="#92400e",
                bbox={
                    "boxstyle": "round,pad=0.28",
                    "fc": "#fef3c7",
                    "ec": "#f59e0b",
                    "alpha": 0.94,
                },
                arrowprops={"arrowstyle": "->", "color": "#b45309", "lw": 0.95},
            )
            ax.annotate(
                f"T1 28M q10\n{100.0 * (q10['preemption_rate'] or 0.0):.1f}%, "
                f"{q10['false_alerts_per_day']:.2f} FA/d",
                xy=(q10["false_alerts_per_day"], 100.0 * (q10["preemption_rate"] or 0.0)),
                xytext=(5.15, 70.0),
                fontsize=7.4,
                color="#991b1b",
                arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 0.85},
            )

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Test false alerts per day", fontsize=10)
        ax.set_xlim(left=-0.15, right=max(8.3, float(q10["false_alerts_per_day"]) + 0.5))
        ax.set_ylim(-3, 107)
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Episode preemption rate (%, 20 min valve ramp)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize=8.3,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "Preore 20 min offline proactive trigger Pareto frontier (validation calibrated, test evaluated once)",
        fontsize=12.2,
        fontweight="bold",
        y=0.97,
    )
    fig.tight_layout(rect=(0.0, 0.11, 1.0, 0.93))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _render_coverage_figure(cqr_summary: dict[str, Any], out_path: Path) -> None:
    """Render two sided 80% and 90% CQR empirical coverage and width across horizons."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2), sharex=True)

    horizons = list(HORIZONS_MIN)
    x = np.arange(len(horizons))
    w = 0.19

    model_defs = (
        ("T1_28M", "T1 28M raw", "T1 28M CQR", "#93c5fd", "#1d4ed8"),
        ("T1", "T1 5M raw", "T1 5M CQR", "#6ee7b7", "#047857"),
    )

    for col_idx, (lvl_key, target_pct) in enumerate((("80", 80.0), ("90", 90.0))):
        ax_cov = axes[0, col_idx]
        ax_wid = axes[1, col_idx]

        offsets = (-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w)
        bars_cov: list[tuple[str, list[float], str]] = []
        bars_wid: list[tuple[str, list[float], str]] = []

        for m_id, raw_lbl, cqr_lbl, raw_col, cqr_col in model_defs:
            per_h = cqr_summary["two_sided_cqr"][m_id][lvl_key]["per_horizon"]
            bars_cov.append(
                (raw_lbl, [100.0 * per_h[str(h)]["raw_coverage"] for h in horizons], raw_col)
            )
            bars_cov.append(
                (cqr_lbl, [100.0 * per_h[str(h)]["cqr_coverage"] for h in horizons], cqr_col)
            )
            bars_wid.append((raw_lbl, [per_h[str(h)]["raw_mean_width"] for h in horizons], raw_col))
            bars_wid.append((cqr_lbl, [per_h[str(h)]["cqr_mean_width"] for h in horizons], cqr_col))

        for off, (lbl, vals, color) in zip(offsets, bars_cov, strict=True):
            b = ax_cov.bar(
                x + off,
                vals,
                w,
                label=lbl,
                color=color,
                alpha=0.92,
                edgecolor="#1f2937",
                linewidth=0.4,
            )
            for bar in b:
                h_val = bar.get_height()
                ax_cov.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h_val + 0.45,
                    f"{h_val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    rotation=90,
                )

        ax_cov.axhline(
            target_pct,
            color="#dc2626",
            linestyle="--",
            linewidth=1.25,
            label="Nominal target (80% / 90%)",
        )
        ax_cov.set_ylim(70, 99)
        ax_cov.set_title(
            f"Two sided {lvl_key}% empirical coverage (test)", fontsize=11, fontweight="bold"
        )
        ax_cov.grid(True, axis="y", alpha=0.25)

        for off, (lbl, vals, color) in zip(offsets, bars_wid, strict=True):
            b = ax_wid.bar(
                x + off,
                vals,
                w,
                label=lbl,
                color=color,
                alpha=0.92,
                edgecolor="#1f2937",
                linewidth=0.4,
            )
            for bar in b:
                h_val = bar.get_height()
                ax_wid.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h_val + 0.03,
                    f"{h_val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    rotation=90,
                )

        ax_wid.set_ylim(
            0, max(3.2 if lvl_key == "90" else 2.4, max(max(v) for _, v, _ in bars_wid) * 1.24)
        )
        ax_wid.set_title(
            f"Two sided {lvl_key}% mean interval width (test)", fontsize=11, fontweight="bold"
        )
        ax_wid.set_xticks(x)
        ax_wid.set_xticklabels([f"{h} min" for h in horizons], fontsize=9.5)
        ax_wid.set_xlabel("Forecast horizon", fontsize=10)
        ax_wid.grid(True, axis="y", alpha=0.25)

    axes[0, 0].set_ylabel("Empirical coverage (%)", fontsize=10)
    axes[1, 0].set_ylabel("Mean interval width (mg/L)", fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        fontsize=8.8,
        frameon=True,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.suptitle(
        "Split CQR calibration on Preore 20 min (offsets fitted on embargoed validation split)",
        fontsize=12.4,
        fontweight="bold",
        y=0.975,
    )
    fig.tight_layout(rect=(0.0, 0.07, 1.0, 0.94))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_pipeline(
    data_path: Path,
    val_preds_path: Path,
    test_preds_path: Path,
    out_json: Path,
    out_csv: Path,
    out_pareto_fig: Path,
    out_coverage_fig: Path,
    val_start_utc: str = "2020-08-11T22:00:00Z",
    test_start_utc: str = "2020-08-25T16:20:00Z",
) -> dict[str, Any]:
    """Execute full split CQR, blend, and offline Pareto trigger pipeline."""
    t0 = time.perf_counter()
    df_full = pd.read_parquet(data_path)
    if (
        "is_synthetic" in df_full.columns
        and df_full["is_synthetic"].fillna(False).astype(bool).any()
    ):
        raise ValueError("Refusing to run conformal trigger pipeline on synthetic data")
    df_full["time_utc"] = pd.to_datetime(df_full["time_utc"], utc=True)
    df_full = df_full.sort_values("time_utc").reset_index(drop=True)

    val_raw = _prepare_predictions(pd.read_parquet(val_preds_path))
    test_raw = _prepare_predictions(pd.read_parquet(test_preds_path))
    val_ts = pd.Timestamp(val_start_utc)
    test_ts = pd.Timestamp(test_start_utc)

    val_preds, test_preds, embargo_audit = _enforce_val_test_embargo(
        val_preds=val_raw,
        test_preds=test_raw,
        val_start_utc=val_ts,
        test_start_utc=test_ts,
    )

    blend_specs = (
        ("Blend_T1_28M_AquaPatch", "T1_28M", "AquaPatch"),
        ("Blend_T1_5M_AquaPatch", "T1", "AquaPatch"),
    )
    all_val, all_test, blend_summary = _evaluate_blends(
        all_val=val_preds,
        all_test=test_preds,
        blend_specs=blend_specs,
        horizons_min=HORIZONS_MIN,
    )

    cqr_summary = _run_cqr_analysis(
        val_preds=all_val,
        test_preds=all_test,
        quantile_models=("T1_28M", "T1"),
        point_models=(
            "AquaPatch",
            "X_res",
            "Blend_T1_28M_AquaPatch",
            "Blend_T1_5M_AquaPatch",
        ),
        horizons_min=HORIZONS_MIN,
    )

    pareto_df, pareto_summary = _run_pareto_analysis(
        df_full=df_full,
        val_preds=all_val,
        test_preds=all_test,
        val_start_utc=val_ts,
        test_start_utc=test_ts,
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pareto_df.to_csv(out_csv, index=False)

    _render_pareto_figure(pareto_summary=pareto_summary, out_path=out_pareto_fig)
    _render_coverage_figure(cqr_summary=cqr_summary, out_path=out_coverage_fig)

    elapsed_s = float(time.perf_counter() - t0)
    payload: dict[str, Any] = {
        "is_offline_replay": True,
        "dataset_id": "preore_20min",
        "site_id": "PREORE_20M",
        "oxygen_unit": "mg/L",
        "cadence_min": CADENCE_MIN,
        "valve_ramp_min": VALVE_RAMP_MIN,
        "lookahead_minutes": list(LOOKAHEAD_MINUTES),
        "preemption_window_min": PREEMPTION_WINDOW_MIN,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "runtime_seconds": elapsed_s,
        "disclaimer": (
            "Offline historical replay on real Preore 20 minute raceway exit dissolved oxygen data. "
            "NOT closed loop physical validation. Every CQR offset, conformal residual quantile, "
            "blend weight, and false alert budget threshold was fitted strictly on embargoed val "
            "and evaluated once on untouched test."
        ),
        "embargo_audit": embargo_audit,
        "cqr": cqr_summary,
        "blends": blend_summary,
        "pareto": pareto_summary,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(_clean_json(payload), fh, indent=2)

    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run split CQR, blend calibration, and offline trigger Pareto analysis."
    )
    parser.add_argument("--data", default="data/preore_20min.parquet")
    parser.add_argument("--val-preds", default="results/preore_20min_val_predictions.parquet")
    parser.add_argument("--test-preds", default="results/preore_20min_predictions.parquet")
    parser.add_argument("--out-json", default="results/conformal_trigger_summary.json")
    parser.add_argument("--out-csv", default="results/conformal_pareto.csv")
    parser.add_argument("--out-pareto-fig", default="reports/figures/conformal_pareto.png")
    parser.add_argument("--out-coverage-fig", default="reports/figures/conformal_coverage.png")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    payload = run_pipeline(
        data_path=Path(args.data),
        val_preds_path=Path(args.val_preds),
        test_preds_path=Path(args.test_preds),
        out_json=Path(args.out_json),
        out_csv=Path(args.out_csv),
        out_pareto_fig=Path(args.out_pareto_fig),
        out_coverage_fig=Path(args.out_coverage_fig),
    )
    ea = payload["embargo_audit"]
    print(
        f"[conformal] runtime={payload['runtime_seconds']:.2f}s "
        f"val_rows={ea['val_embargoed_rows']} (dropped={ea['embargo_dropped_rows']}) "
        f"test_rows={ea['test_rows']} overlap={ea['origin_overlap_count']}"
    )
    for m_id in ("T1_28M", "T1"):
        for lvl in ("80", "90"):
            d = payload["cqr"]["two_sided_cqr"][m_id][lvl]
            print(
                f"  CQR {m_id:6s} {lvl}%: cov {100 * d['mean_raw_coverage']:.2f}% -> "
                f"{100 * d['mean_cqr_coverage']:.2f}% | width {d['mean_raw_width']:.3f} -> "
                f"{d['mean_cqr_width']:.3f} mg/L"
            )
    for b_id, binfo in payload["blends"].items():
        print(
            f"  Blend {b_id}: mean_mae={binfo['mean_test_mae_across_horizons']:.4f} "
            f"refs={ {k: round(v, 4) for k, v in binfo['mean_ref_test_mae_across_horizons'].items()} } "
            f"weights={ {k: round(v, 3) for k, v in binfo['weights_primary_by_horizon_min'].items()} }"
        )
    for thr_id, tinfo in payload["pareto"]["thresholds"].items():
        print(f"  Threshold {thr_id} ({tinfo['threshold_mg_l']:.2f} mg/L):")
        for bkey, sw in tinfo["val_selected_sweet_spots"].items():
            pre = sw["test_preemption_rate"]
            pre_s = f"{100 * pre:.1f}%" if pre is not None else "n/a"
            lead = sw["test_mean_lead_min"]
            lead_s = f"{lead:.1f}m" if lead is not None else "n/a"
            print(
                f"    budget<={bkey} FA/d: fam={sw['selected_on_val_family']} alpha={sw['alpha']:.3f} "
                f"feasible={sw['budget_feasible_on_val']} test_pre={pre_s} "
                f"test_fa={sw['test_false_alerts_per_day']:.2f}/d lead={lead_s} "
                f"overhead={sw['test_duty_overhead_hours_per_day']:.2f}h/d"
            )


if __name__ == "__main__":
    main()
