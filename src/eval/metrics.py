"""Scoring rules, block bootstrap decision statistics, and diagnostics."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

CANONICAL_MODELS: tuple[str, ...] = (
    "P",
    "S",
    "X",
    "X+",
    "X+_lag1",
    "T0",
    "T1",
    "T2",
    "T2_lag1",
)
BASELINE_MODELS: tuple[str, ...] = ("P", "S", "X", "X+", "X+_lag1")
SENSOR_ONLY_MODELS: tuple[str, ...] = ("P", "S", "X", "T0", "T1")
BEHAVIOR_MODELS: tuple[str, ...] = ("X+", "X+_lag1", "T2", "T2_lag1")

SUBSET_PAIRED = "paired_sonar"
SUBSET_SENSOR_ALL = "sensor_all_hours"

ORIGIN_KEY_COLS: tuple[str, ...] = (
    "site_id",
    "cage_id",
    "probe_id",
    "origin_utc",
    "target_utc",
)

DEFAULT_NIGHT_HOURS_UTC: tuple[int, ...] = (20, 21, 22, 23, 0, 1, 2, 3, 4, 5)
DEFAULT_BOOTSTRAP_RESAMPLES = 2000
DEFAULT_BOOTSTRAP_SEED = 42
MIN_INDEPENDENT_BLOCKS = 8
MIN_EPISODES_NON_SCARCE = 5


def _ensure_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="raise")


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    val = float(value)
    if not np.isfinite(val):
        return None
    return val


def filter_valid_observations(df: pd.DataFrame) -> pd.DataFrame:
    """Keep rows with finite, observed, non reconstructed oxygen truth."""
    if df.empty:
        return df.copy()
    work = df.copy()
    obs_col = "observed_oxygen" if "observed_oxygen" in work.columns else "oxygen_value"
    obs_vals = pd.to_numeric(work[obs_col], errors="coerce")
    mask = np.isfinite(obs_vals.to_numpy(dtype=float))
    if "oxygen_observed" in work.columns:
        mask &= work["oxygen_observed"].fillna(False).astype(bool).to_numpy()
    if "oxygen_reconstructed" in work.columns:
        mask &= ~work["oxygen_reconstructed"].fillna(False).astype(bool).to_numpy()
    return work.loc[mask].copy()


def compute_point_metrics(
    observed: Sequence[float] | np.ndarray,
    predicted: Sequence[float] | np.ndarray,
    q05: Sequence[float] | np.ndarray | None = None,
    q10: Sequence[float] | np.ndarray | None = None,
    q90: Sequence[float] | np.ndarray | None = None,
    q95: Sequence[float] | np.ndarray | None = None,
) -> dict[str, float | int | None]:
    """Compute MAE, RMSE, bias, and empirical 80% and 90% interval coverage."""
    obs = np.asarray(observed, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    valid = np.isfinite(obs) & np.isfinite(pred)
    obs = obs[valid]
    pred = pred[valid]
    n = int(len(obs))
    if n == 0:
        return {
            "n_origins": 0,
            "mae": None,
            "rmse": None,
            "bias": None,
            "coverage_80": None,
            "coverage_90": None,
        }

    errors = pred - obs
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    bias = float(np.mean(errors))

    cov_80: float | None = None
    if q10 is not None and q90 is not None:
        lo80 = np.asarray(q10, dtype=float)[valid]
        hi80 = np.asarray(q90, dtype=float)[valid]
        ok80 = np.isfinite(lo80) & np.isfinite(hi80)
        if ok80.any():
            cov_80 = float(
                np.mean((obs[ok80] >= lo80[ok80]) & (obs[ok80] <= hi80[ok80]))
            )

    cov_90: float | None = None
    if q05 is not None and q95 is not None:
        lo90 = np.asarray(q05, dtype=float)[valid]
        hi90 = np.asarray(q95, dtype=float)[valid]
        ok90 = np.isfinite(lo90) & np.isfinite(hi90)
        if ok90.any():
            cov_90 = float(
                np.mean((obs[ok90] >= lo90[ok90]) & (obs[ok90] <= hi90[ok90]))
            )

    return {
        "n_origins": n,
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "coverage_80": cov_80,
        "coverage_90": cov_90,
    }


def _sample_autocorr(x: np.ndarray, lag: int) -> float:
    n = len(x)
    if lag <= 0 or lag >= n:
        return 0.0
    centered = x - np.mean(x)
    denom = float(np.dot(centered, centered))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(centered[:-lag], centered[lag:]) / denom)


def estimate_block_length(
    diffs: np.ndarray,
    min_block: int = 4,
    max_lag: int | None = None,
) -> dict[str, Any]:
    """Select moving block bootstrap length from lag autocorrelation.

    Uses the initial positive sequence of statistically significant
    autocorrelations to estimate integrated autocorrelation time, producing
    larger blocks when paired error differences exhibit temporal persistence.
    """
    arr = np.asarray(diffs, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return {
            "n_obs": int(n),
            "lag1_autocorr": None,
            "integrated_autocorr_time": None,
            "block_length": int(max(1, n)),
            "n_independent_blocks": int(1 if n > 0 else 0),
        }

    rho1 = _sample_autocorr(arr, 1)
    if max_lag is None:
        max_lag = max(1, min(72, n // 4))
    else:
        max_lag = max(1, min(max_lag, n - 1))

    sig_threshold = 1.96 / np.sqrt(n)
    pos_sum = 0.0
    for lag in range(1, max_lag + 1):
        r_k = _sample_autocorr(arr, lag)
        if r_k <= 0.0 or r_k < sig_threshold:
            break
        pos_sum += r_k

    int_time = 1.0 + 2.0 * pos_sum
    raw_block = int(np.ceil(max(min_block, 2.0 * int_time)))
    max_block = max(min_block, n // 2)
    block_length = int(np.clip(raw_block, min_block, max_block))
    if block_length > n:
        block_length = n

    n_indep = int(np.floor(n / block_length)) if block_length > 0 else 0
    return {
        "n_obs": int(n),
        "lag1_autocorr": float(rho1),
        "integrated_autocorr_time": float(int_time),
        "block_length": int(block_length),
        "n_independent_blocks": int(n_indep),
    }


def moving_block_bootstrap_ci(
    diffs: Sequence[float] | np.ndarray,
    timestamps: Sequence[Any] | pd.Series | None = None,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    ci_level: float = 0.95,
    block_length: int | None = None,
    min_independent_blocks: int = MIN_INDEPENDENT_BLOCKS,
) -> dict[str, Any]:
    """Compute a moving block bootstrap CI for mean paired error differences.

    Expects diffs = abs(error_A) - abs(error_B), so positive mean favors model B.
    """
    arr = np.asarray(diffs, dtype=float)
    if timestamps is not None:
        ts = _ensure_utc(pd.Series(timestamps)).to_numpy()
        if len(ts) != len(arr):
            raise ValueError("timestamps and diffs must have the same length")
        order = np.argsort(ts, kind="mergesort")
        arr = arr[order]

    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {
            "mean_diff": None,
            "ci_low": None,
            "ci_high": None,
            "ci_level": float(ci_level),
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "n_obs": 0,
            "lag1_autocorr": None,
            "integrated_autocorr_time": None,
            "block_length": 0,
            "n_independent_blocks": 0,
            "verdict": "inconclusive",
            "verdict_reason": "insufficient_data",
        }

    block_info = estimate_block_length(arr)
    if block_length is not None:
        if block_length < 1:
            raise ValueError("block_length must be >= 1")
        b = int(min(block_length, n))
        block_info["block_length"] = b
        block_info["n_independent_blocks"] = int(np.floor(n / b))
    else:
        b = int(block_info["block_length"])

    mean_diff = float(np.mean(arr))
    n_indep = int(block_info["n_independent_blocks"])

    if n < 2 or b < 1:
        return {
            "mean_diff": mean_diff,
            "ci_low": None,
            "ci_high": None,
            "ci_level": float(ci_level),
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "verdict": "inconclusive",
            "verdict_reason": "insufficient_data",
            **block_info,
        }

    n_starts = n - b + 1
    k_blocks = int(np.ceil(n / b))
    rng = np.random.default_rng(seed)

    # Precompute all contiguous block sums for fast exact vectorized resampling.
    cumsum = np.concatenate(([0.0], np.cumsum(arr)))
    block_sums = cumsum[b:] - cumsum[:-b]
    offsets = np.arange(b)

    boot_means = np.empty(n_resamples, dtype=float)
    chunk_size = 500
    for start_idx in range(0, n_resamples, chunk_size):
        end_idx = min(n_resamples, start_idx + chunk_size)
        m = end_idx - start_idx
        picks = rng.integers(0, n_starts, size=(m, k_blocks))
        if k_blocks * b == n:
            boot_means[start_idx:end_idx] = block_sums[picks].sum(axis=1) / n
        else:
            # Sum all full blocks, then slice the trailing block accurately.
            full_sum = block_sums[picks[:, :-1]].sum(axis=1) if k_blocks > 1 else 0.0
            rem = n - (k_blocks - 1) * b
            last_starts = picks[:, -1]
            tail_idx = last_starts[:, None] + offsets[:rem][None, :]
            tail_sum = arr[tail_idx].sum(axis=1)
            boot_means[start_idx:end_idx] = (full_sum + tail_sum) / n

    alpha = 1.0 - ci_level
    ci_low = float(np.percentile(boot_means, 100.0 * alpha / 2.0))
    ci_high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))

    if n_indep < min_independent_blocks:
        verdict = "inconclusive"
        reason = "fewer_than_8_independent_blocks"
    elif ci_low > 0.0:
        verdict = "positive"
        reason = "ci_strictly_above_zero"
    elif ci_high < 0.0:
        verdict = "negative"
        reason = "ci_strictly_below_zero"
    else:
        verdict = "inconclusive"
        reason = "ci_spans_zero"

    return {
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_level": float(ci_level),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "verdict": verdict,
        "verdict_reason": reason,
        **block_info,
    }


def horizon_min(horizon_h: float) -> int:
    """Convert a forecast horizon in hours into an integer number of minutes."""
    return int(round(float(horizon_h) * 60.0))


def _normalize_horizon_value(value: Any) -> int | float:
    val = float(value)
    if abs(val - round(val)) < 1e-6:
        return int(round(val))
    return round(val, 6)


def _normalize_predictions_frame(preds_df: pd.DataFrame) -> pd.DataFrame:
    work = preds_df.copy()
    work["origin_utc"] = _ensure_utc(work["origin_utc"])
    work["target_utc"] = _ensure_utc(work["target_utc"])
    raw_h = pd.to_numeric(work["horizon_h"], errors="raise")
    norm_h = raw_h.map(_normalize_horizon_value)
    if all(isinstance(v, int) for v in norm_h):
        work["horizon_h"] = norm_h.astype(int)
    else:
        work["horizon_h"] = norm_h.astype(float)
    work["observed_oxygen"] = pd.to_numeric(work["observed_oxygen"], errors="coerce")
    work["point_estimate"] = pd.to_numeric(work["point_estimate"], errors="coerce")
    if "has_paired_sonar" in work.columns:
        work["has_paired_sonar"] = work["has_paired_sonar"].fillna(False).astype(bool)
    else:
        work["has_paired_sonar"] = False
    work["_origin_key"] = (
        work["site_id"].astype(str)
        + "|"
        + work["cage_id"].astype(str)
        + "|"
        + work["probe_id"].astype(str)
        + "|"
        + work["origin_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        + "|"
        + work["target_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    return work


def _model_sort_key(model_id: str) -> tuple[int, str]:
    if model_id in CANONICAL_MODELS:
        return (CANONICAL_MODELS.index(model_id), model_id)
    return (len(CANONICAL_MODELS), model_id)


def _select_models_for_subset(
    available_models: Iterable[str],
    subset_name: str,
) -> list[str]:
    avail = sorted(set(available_models), key=_model_sort_key)
    if subset_name == SUBSET_SENSOR_ALL:
        sensor_avail = [m for m in avail if m in SENSOR_ONLY_MODELS]
        if sensor_avail:
            return sensor_avail
    return avail


def evaluate_predictions(
    preds_df: pd.DataFrame,
    split: str = "test",
    horizons: Sequence[int] | None = None,
    subsets: Sequence[str] = (SUBSET_PAIRED, SUBSET_SENSOR_ALL),
    models: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Evaluate models on identical eligible origins per subset and horizon.

    For paired_sonar, all evaluated models share the exact intersection of
    eligible origins where has_paired_sonar is True. For sensor_all_hours,
    sensor only models share the exact intersection across all observed oxygen
    hours regardless of sonar availability.
    """
    columns = [
        "split",
        "subset_name",
        "horizon_h",
        "model_id",
        "oxygen_unit",
        "n_origins",
        "n_total_eligible",
        "n_missing_preds",
        "mae",
        "rmse",
        "bias",
        "coverage_80",
        "coverage_90",
    ]
    if preds_df.empty:
        return pd.DataFrame(columns=columns)

    work = _normalize_predictions_frame(preds_df)
    if "split" in work.columns and split is not None:
        work = work.loc[work["split"].astype(str) == str(split)].copy()
    work = filter_valid_observations(work)
    if work.empty:
        return pd.DataFrame(columns=columns)

    unit_values = work["oxygen_unit"].dropna().astype(str).unique().tolist()
    oxygen_unit = unit_values[0] if unit_values else ""

    eval_horizons = (
        [_normalize_horizon_value(h) for h in horizons]
        if horizons is not None
        else sorted(work["horizon_h"].unique().tolist())
    )

    rows: list[dict[str, Any]] = []
    for subset_name in subsets:
        if subset_name == SUBSET_PAIRED:
            sub_df = work.loc[work["has_paired_sonar"]].copy()
        elif subset_name == SUBSET_SENSOR_ALL:
            sub_df = work.copy()
        else:
            raise ValueError(f"Unknown subset_name: {subset_name}")

        if sub_df.empty:
            continue

        for h in eval_horizons:
            h_df = sub_df.loc[sub_df["horizon_h"] == h].copy()
            if h_df.empty:
                continue

            if models is not None:
                selected_models = [
                    m for m in models if m in set(h_df["model_id"].unique())
                ]
            else:
                selected_models = _select_models_for_subset(
                    h_df["model_id"].unique(), subset_name
                )
            if not selected_models:
                continue

            # Deduplicate per (model_id, origin_key) keeping the latest entry.
            h_df = h_df.loc[h_df["model_id"].isin(selected_models)].drop_duplicates(
                subset=["model_id", "_origin_key"], keep="last"
            )
            all_eligible_keys = set(h_df["_origin_key"].unique())
            n_total_eligible = len(all_eligible_keys)

            valid_keys_by_model: dict[str, set[str]] = {}
            for m in selected_models:
                m_df = h_df.loc[h_df["model_id"] == m]
                finite_mask = np.isfinite(m_df["point_estimate"].to_numpy(dtype=float))
                valid_keys_by_model[m] = set(m_df.loc[finite_mask, "_origin_key"])

            active_models = [m for m in selected_models if valid_keys_by_model[m]]
            if active_models:
                common_keys = set.intersection(
                    *(valid_keys_by_model[m] for m in active_models)
                )
            else:
                common_keys = set()

            for m in selected_models:
                n_missing = n_total_eligible - len(valid_keys_by_model[m])
                if not common_keys:
                    rows.append(
                        {
                            "split": split,
                            "subset_name": subset_name,
                            "horizon_h": h,
                            "model_id": m,
                            "oxygen_unit": oxygen_unit,
                            "n_origins": 0,
                            "n_total_eligible": int(n_total_eligible),
                            "n_missing_preds": int(n_missing),
                            "mae": None,
                            "rmse": None,
                            "bias": None,
                            "coverage_80": None,
                            "coverage_90": None,
                        }
                    )
                    continue

                m_eval = h_df.loc[
                    (h_df["model_id"] == m) & (h_df["_origin_key"].isin(common_keys))
                ].sort_values(["origin_utc", "_origin_key"])

                metrics = compute_point_metrics(
                    observed=m_eval["observed_oxygen"].to_numpy(dtype=float),
                    predicted=m_eval["point_estimate"].to_numpy(dtype=float),
                    q05=m_eval["q05"].to_numpy(dtype=float)
                    if "q05" in m_eval.columns
                    else None,
                    q10=m_eval["q10"].to_numpy(dtype=float)
                    if "q10" in m_eval.columns
                    else None,
                    q90=m_eval["q90"].to_numpy(dtype=float)
                    if "q90" in m_eval.columns
                    else None,
                    q95=m_eval["q95"].to_numpy(dtype=float)
                    if "q95" in m_eval.columns
                    else None,
                )
                rows.append(
                    {
                        "split": split,
                        "subset_name": subset_name,
                        "horizon_h": h,
                        "model_id": m,
                        "oxygen_unit": oxygen_unit,
                        "n_origins": metrics["n_origins"],
                        "n_total_eligible": int(n_total_eligible),
                        "n_missing_preds": int(n_missing),
                        "mae": metrics["mae"],
                        "rmse": metrics["rmse"],
                        "bias": metrics["bias"],
                        "coverage_80": metrics["coverage_80"],
                        "coverage_90": metrics["coverage_90"],
                    }
                )

    return pd.DataFrame(rows, columns=columns)


def compute_paired_delta_mae(
    preds_df: pd.DataFrame,
    model_a: str,
    model_b: str,
    split: str = "test",
    subset_name: str = SUBSET_PAIRED,
    horizon_h: int | float | None = None,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    min_independent_blocks: int = MIN_INDEPENDENT_BLOCKS,
    label: str | None = None,
) -> dict[str, Any]:
    """Compute delta_mae = MAE(model_a) - MAE(model_b) with block bootstrap CI.

    Positive delta_mae means model_b has lower MAE than model_a.
    When horizon_h is None, averages per origin error differences across all
    shared horizons so each origin contributes one contiguous timestamp.
    """
    comp_name = label or f"{model_a}_minus_{model_b}"
    norm_h = _normalize_horizon_value(horizon_h) if horizon_h is not None else None
    base = {
        "comparison": comp_name,
        "model_a": model_a,
        "model_b": model_b,
        "split": split,
        "subset_name": subset_name,
        "horizon_h": norm_h if norm_h is not None else "all",
        "oxygen_unit": "",
        "mae_a": None,
        "mae_b": None,
        "delta_mae": None,
        "relative_improvement_pct": None,
    }
    if preds_df.empty:
        return {
            **base,
            **moving_block_bootstrap_ci(
                [], n_resamples=n_resamples, seed=seed,
                min_independent_blocks=min_independent_blocks,
            ),
        }

    work = _normalize_predictions_frame(preds_df)
    if "split" in work.columns and split is not None:
        work = work.loc[work["split"].astype(str) == str(split)].copy()
    work = filter_valid_observations(work)
    if subset_name == SUBSET_PAIRED:
        work = work.loc[work["has_paired_sonar"]].copy()
    if norm_h is not None:
        work = work.loc[work["horizon_h"] == norm_h].copy()

    unit_values = work["oxygen_unit"].dropna().astype(str).unique().tolist()
    base["oxygen_unit"] = unit_values[0] if unit_values else ""

    df_a = work.loc[work["model_id"] == model_a].copy()
    df_b = work.loc[work["model_id"] == model_b].copy()
    if df_a.empty or df_b.empty:
        return {
            **base,
            **moving_block_bootstrap_ci(
                [], n_resamples=n_resamples, seed=seed,
                min_independent_blocks=min_independent_blocks,
            ),
        }

    join_cols = ["_origin_key", "horizon_h"]
    df_a = df_a.drop_duplicates(subset=join_cols, keep="last")
    df_b = df_b.drop_duplicates(subset=join_cols, keep="last")

    merged = df_a[join_cols + ["origin_utc", "observed_oxygen", "point_estimate"]].merge(
        df_b[join_cols + ["point_estimate"]],
        on=join_cols,
        suffixes=("_a", "_b"),
        how="inner",
    )
    finite_mask = (
        np.isfinite(merged["observed_oxygen"].to_numpy(dtype=float))
        & np.isfinite(merged["point_estimate_a"].to_numpy(dtype=float))
        & np.isfinite(merged["point_estimate_b"].to_numpy(dtype=float))
    )
    merged = merged.loc[finite_mask].copy()
    if merged.empty:
        return {
            **base,
            **moving_block_bootstrap_ci(
                [], n_resamples=n_resamples, seed=seed,
                min_independent_blocks=min_independent_blocks,
            ),
        }

    merged["abs_err_a"] = np.abs(merged["point_estimate_a"] - merged["observed_oxygen"])
    merged["abs_err_b"] = np.abs(merged["point_estimate_b"] - merged["observed_oxygen"])
    merged["diff"] = merged["abs_err_a"] - merged["abs_err_b"]

    if horizon_h is None:
        grouped = (
            merged.groupby("origin_utc", as_index=False)[["abs_err_a", "abs_err_b", "diff"]]
            .mean()
            .sort_values("origin_utc")
        )
        diffs = grouped["diff"].to_numpy(dtype=float)
        timestamps = grouped["origin_utc"]
        mae_a = float(grouped["abs_err_a"].mean())
        mae_b = float(grouped["abs_err_b"].mean())
    else:
        merged = merged.sort_values(["origin_utc", "_origin_key"])
        diffs = merged["diff"].to_numpy(dtype=float)
        timestamps = merged["origin_utc"]
        mae_a = float(merged["abs_err_a"].mean())
        mae_b = float(merged["abs_err_b"].mean())

    delta_mae = mae_a - mae_b
    rel_pct = float(100.0 * delta_mae / mae_a) if mae_a > 0 else None

    boot = moving_block_bootstrap_ci(
        diffs=diffs,
        timestamps=timestamps,
        n_resamples=n_resamples,
        seed=seed,
        min_independent_blocks=min_independent_blocks,
    )
    return {
        **base,
        "mae_a": mae_a,
        "mae_b": mae_b,
        "delta_mae": float(delta_mae),
        "relative_improvement_pct": rel_pct,
        **boot,
    }


def _find_strongest_baseline(
    metrics_df: pd.DataFrame,
    subset_name: str,
    horizon_h: int | None,
    candidate_models: Sequence[str],
) -> str | None:
    if metrics_df.empty:
        return None
    sub = metrics_df.loc[
        (metrics_df["subset_name"] == subset_name)
        & (metrics_df["model_id"].isin(candidate_models))
        & (metrics_df["mae"].notna())
    ].copy()
    if horizon_h is not None:
        sub = sub.loc[sub["horizon_h"] == int(horizon_h)]
    if sub.empty:
        return None
    mean_maes = sub.groupby("model_id")["mae"].mean()
    return str(mean_maes.idxmin())


def compute_all_comparisons(
    preds_df: pd.DataFrame,
    metrics_df: pd.DataFrame | None = None,
    split: str = "test",
    subset_name: str = SUBSET_PAIRED,
    horizons: Sequence[int] | None = None,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    min_independent_blocks: int = MIN_INDEPENDENT_BLOCKS,
) -> list[dict[str, Any]]:
    """Run all required paired decision comparisons across horizons and aggregate."""
    if preds_df.empty:
        return []
    present_models = set(preds_df["model_id"].astype(str).unique())
    if horizons is None:
        sub_h = preds_df["horizon_h"].dropna().astype(int).unique().tolist()
        eval_horizons: list[int | None] = sorted(sub_h)
    else:
        eval_horizons = [int(h) for h in horizons]

    if metrics_df is None:
        metrics_df = evaluate_predictions(
            preds_df, split=split, horizons=[h for h in eval_horizons if h is not None]
        )

    pairs: list[tuple[str, str, str]] = []
    if {"T1", "T2"}.issubset(present_models):
        pairs.append(("T1", "T2", "T1_minus_T2"))
    if {"X", "X+"}.issubset(present_models):
        pairs.append(("X", "X+", "X_minus_Xplus"))
    if {"T2_lag1", "T2"}.issubset(present_models):
        pairs.append(("T2_lag1", "T2", "T2_lag1_minus_T2"))

    results: list[dict[str, Any]] = []
    horizon_targets: list[int | None] = list(eval_horizons) + [None]

    for h in horizon_targets:
        for model_a, model_b, label in pairs:
            results.append(
                compute_paired_delta_mae(
                    preds_df=preds_df,
                    model_a=model_a,
                    model_b=model_b,
                    split=split,
                    subset_name=subset_name,
                    horizon_h=h,
                    n_resamples=n_resamples,
                    seed=seed,
                    min_independent_blocks=min_independent_blocks,
                    label=label,
                )
            )
        if "T2" in present_models:
            best_baseline = _find_strongest_baseline(
                metrics_df, subset_name, h, BASELINE_MODELS
            )
            if best_baseline is not None:
                results.append(
                    compute_paired_delta_mae(
                        preds_df=preds_df,
                        model_a=best_baseline,
                        model_b="T2",
                        split=split,
                        subset_name=subset_name,
                        horizon_h=h,
                        n_resamples=n_resamples,
                        seed=seed,
                        min_independent_blocks=min_independent_blocks,
                        label="strongest_baseline_minus_T2",
                    )
                )
            best_sensor = _find_strongest_baseline(
                metrics_df, subset_name, h, ("P", "S", "X")
            )
            if best_sensor is not None and best_sensor != best_baseline:
                results.append(
                    compute_paired_delta_mae(
                        preds_df=preds_df,
                        model_a=best_sensor,
                        model_b="T2",
                        split=split,
                        subset_name=subset_name,
                        horizon_h=h,
                        n_resamples=n_resamples,
                        seed=seed,
                        min_independent_blocks=min_independent_blocks,
                        label="strongest_sensor_baseline_minus_T2",
                    )
                )

    return results


def compute_weekly_metrics(
    preds_df: pd.DataFrame,
    split: str = "test",
    subset_name: str = SUBSET_PAIRED,
) -> pd.DataFrame:
    """Compute week by week forecast accuracy metrics and T1 minus T2 delta."""
    columns = [
        "split",
        "subset_name",
        "week_start_utc",
        "horizon_h",
        "model_id",
        "oxygen_unit",
        "n_origins",
        "mae",
        "rmse",
        "bias",
        "coverage_80",
        "coverage_90",
        "delta_mae_T1_minus_T2",
    ]
    if preds_df.empty:
        return pd.DataFrame(columns=columns)

    work = _normalize_predictions_frame(preds_df)
    if "split" in work.columns and split is not None:
        work = work.loc[work["split"].astype(str) == str(split)].copy()
    work = filter_valid_observations(work)
    if subset_name == SUBSET_PAIRED:
        work = work.loc[work["has_paired_sonar"]].copy()
    if work.empty:
        return pd.DataFrame(columns=columns)

    # ISO week start (Monday 00:00 UTC) derived strictly from origin_utc.
    origin_naive = work["origin_utc"].dt.tz_convert("UTC").dt.tz_localize(None)
    week_start = (
        origin_naive - pd.to_timedelta(origin_naive.dt.weekday, unit="D")
    ).dt.normalize()
    work["week_start_utc"] = week_start.dt.strftime("%Y-%m-%dT00:00:00Z")

    rows: list[dict[str, Any]] = []
    for (week_str, h), wk_df in work.groupby(["week_start_utc", "horizon_h"]):
        wk_metrics = evaluate_predictions(
            wk_df, split=split, horizons=[int(h)], subsets=[subset_name]
        )
        if wk_metrics.empty:
            continue
        t1_rows = wk_metrics.loc[wk_metrics["model_id"] == "T1", "mae"]
        t2_rows = wk_metrics.loc[wk_metrics["model_id"] == "T2", "mae"]
        delta_t1_t2: float | None = None
        if not t1_rows.empty and not t2_rows.empty:
            v1 = _safe_float(t1_rows.iloc[0])
            v2 = _safe_float(t2_rows.iloc[0])
            if v1 is not None and v2 is not None:
                delta_t1_t2 = v1 - v2

        for rec in wk_metrics.to_dict(orient="records"):
            rows.append(
                {
                    "split": split,
                    "subset_name": subset_name,
                    "week_start_utc": week_str,
                    "horizon_h": int(rec["horizon_h"]),
                    "model_id": rec["model_id"],
                    "oxygen_unit": rec["oxygen_unit"],
                    "n_origins": int(rec["n_origins"]),
                    "mae": rec["mae"],
                    "rmse": rec["rmse"],
                    "bias": rec["bias"],
                    "coverage_80": rec["coverage_80"],
                    "coverage_90": rec["coverage_90"],
                    "delta_mae_T1_minus_T2": delta_t1_t2,
                }
            )

    out = pd.DataFrame(rows, columns=columns)
    if not out.empty:
        out = out.sort_values(
            ["week_start_utc", "horizon_h", "model_id"],
            key=lambda s: s.map(_model_sort_key) if s.name == "model_id" else s,
        ).reset_index(drop=True)
    return out


def compute_missing_sonar_diagnostic(
    paired_df: pd.DataFrame,
    oxygen_col: str = "oxygen_value",
    sonar_col: str = "school_depth_m",
    time_col: str = "time_utc",
    night_hours_utc: Sequence[int] = DEFAULT_NIGHT_HOURS_UTC,
    low_oxygen_threshold: float | None = None,
) -> dict[str, Any]:
    """Diagnose whether missing sonar aligns with night hours or low oxygen."""
    if paired_df.empty:
        return {
            "n_observed_oxygen": 0,
            "n_sonar_present": 0,
            "n_sonar_missing": 0,
            "missing_rate_overall": None,
            "night_hours_utc": list(night_hours_utc),
            "day_n": 0,
            "day_missing_n": 0,
            "day_missing_rate": None,
            "night_n": 0,
            "night_missing_n": 0,
            "night_missing_rate": None,
            "fisher_exact_day_night": None,
            "oxygen_mean_present": None,
            "oxygen_median_present": None,
            "oxygen_std_present": None,
            "oxygen_mean_missing": None,
            "oxygen_median_missing": None,
            "oxygen_std_missing": None,
            "mann_whitney_u_oxygen": None,
            "low_oxygen_threshold": low_oxygen_threshold,
            "fisher_exact_low_oxygen": None,
        }

    work = paired_df.copy()
    o2_vals = pd.to_numeric(work[oxygen_col], errors="coerce")
    mask = np.isfinite(o2_vals.to_numpy(dtype=float))
    if "oxygen_observed" in work.columns:
        mask &= work["oxygen_observed"].fillna(False).astype(bool).to_numpy()
    if "oxygen_reconstructed" in work.columns:
        mask &= ~work["oxygen_reconstructed"].fillna(False).astype(bool).to_numpy()
    work = work.loc[mask].copy()
    if work.empty:
        return compute_missing_sonar_diagnostic(
            paired_df.iloc[0:0],
            oxygen_col=oxygen_col,
            sonar_col=sonar_col,
            time_col=time_col,
            night_hours_utc=night_hours_utc,
            low_oxygen_threshold=low_oxygen_threshold,
        )

    ts = _ensure_utc(work[time_col])
    o2 = pd.to_numeric(work[oxygen_col], errors="coerce").to_numpy(dtype=float)
    sonar_missing = pd.to_numeric(work[sonar_col], errors="coerce").isna().to_numpy()
    is_night = ts.dt.hour.isin(set(night_hours_utc)).to_numpy()

    n_obs = int(len(work))
    n_missing = int(sonar_missing.sum())
    n_present = n_obs - n_missing

    day_mask = ~is_night
    day_n = int(day_mask.sum())
    day_missing_n = int((day_mask & sonar_missing).sum())
    night_n = int(is_night.sum())
    night_missing_n = int((is_night & sonar_missing).sum())

    fisher_day_night: dict[str, Any] | None = None
    if day_n > 0 and night_n > 0:
        table = [
            [night_missing_n, night_n - night_missing_n],
            [day_missing_n, day_n - day_missing_n],
        ]
        odds_ratio, p_val = stats.fisher_exact(table, alternative="two-sided")
        fisher_day_night = {
            "odds_ratio_night_vs_day": _safe_float(odds_ratio),
            "p_value": _safe_float(p_val),
            "table_night_vs_day_missing_present": table,
        }

    o2_present = o2[~sonar_missing]
    o2_missing = o2[sonar_missing]

    mwu_res: dict[str, Any] | None = None
    if len(o2_present) > 0 and len(o2_missing) > 0:
        u_stat, p_val = stats.mannwhitneyu(
            o2_missing, o2_present, alternative="two-sided"
        )
        mwu_res = {
            "u_statistic": _safe_float(u_stat),
            "p_value": _safe_float(p_val),
        }

    fisher_low_o2: dict[str, Any] | None = None
    low_o2_missing_rate: float | None = None
    normal_o2_missing_rate: float | None = None
    if low_oxygen_threshold is not None:
        is_low = o2 <= float(low_oxygen_threshold)
        low_n = int(is_low.sum())
        low_miss = int((is_low & sonar_missing).sum())
        norm_n = int((~is_low).sum())
        norm_miss = int(((~is_low) & sonar_missing).sum())
        low_o2_missing_rate = float(low_miss / low_n) if low_n > 0 else None
        normal_o2_missing_rate = float(norm_miss / norm_n) if norm_n > 0 else None
        if low_n > 0 and norm_n > 0:
            table_low = [
                [low_miss, low_n - low_miss],
                [norm_miss, norm_n - norm_miss],
            ]
            odds_low, p_low = stats.fisher_exact(table_low, alternative="two-sided")
            fisher_low_o2 = {
                "odds_ratio_low_vs_normal": _safe_float(odds_low),
                "p_value": _safe_float(p_low),
                "low_oxygen_n": low_n,
                "low_oxygen_missing_n": low_miss,
                "low_oxygen_missing_rate": low_o2_missing_rate,
                "normal_oxygen_n": norm_n,
                "normal_oxygen_missing_n": norm_miss,
                "normal_oxygen_missing_rate": normal_o2_missing_rate,
            }

    return {
        "n_observed_oxygen": n_obs,
        "n_sonar_present": n_present,
        "n_sonar_missing": n_missing,
        "missing_rate_overall": float(n_missing / n_obs),
        "night_hours_utc": list(night_hours_utc),
        "night_definition_note": (
            "UTC hour proxy for darkness; replace with solar elevation if site coordinates are available"
        ),
        "day_n": day_n,
        "day_missing_n": day_missing_n,
        "day_missing_rate": float(day_missing_n / day_n) if day_n > 0 else None,
        "night_n": night_n,
        "night_missing_n": night_missing_n,
        "night_missing_rate": float(night_missing_n / night_n) if night_n > 0 else None,
        "fisher_exact_day_night": fisher_day_night,
        "oxygen_mean_present": _safe_float(np.mean(o2_present)) if len(o2_present) else None,
        "oxygen_median_present": _safe_float(np.median(o2_present)) if len(o2_present) else None,
        "oxygen_std_present": _safe_float(np.std(o2_present, ddof=1)) if len(o2_present) > 1 else None,
        "oxygen_mean_missing": _safe_float(np.mean(o2_missing)) if len(o2_missing) else None,
        "oxygen_median_missing": _safe_float(np.median(o2_missing)) if len(o2_missing) else None,
        "oxygen_std_missing": _safe_float(np.std(o2_missing, ddof=1)) if len(o2_missing) > 1 else None,
        "mann_whitney_u_oxygen": mwu_res,
        "low_oxygen_threshold": _safe_float(low_oxygen_threshold),
        "fisher_exact_low_oxygen": fisher_low_o2,
    }


def derive_low_oxygen_threshold(
    paired_df: pd.DataFrame,
    split_series: pd.Series,
    quantile: float = 0.10,
    oxygen_col: str = "oxygen_value",
    source_splits: Sequence[str] = ("dev", "val"),
) -> dict[str, Any]:
    """Derive a low oxygen threshold strictly from dev and val splits."""
    if not (0.0 < quantile < 1.0):
        raise ValueError("quantile must be strictly between 0 and 1")
    allowed = set(source_splits)
    if "test" in allowed:
        raise ValueError("Low oxygen threshold must never be derived from test split")

    work = paired_df.loc[split_series.isin(allowed)].copy()
    work = filter_valid_observations(work)
    vals = pd.to_numeric(work[oxygen_col], errors="coerce").dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        raise ValueError("No valid observed oxygen values in dev/val to derive threshold")

    unit_vals = (
        work["oxygen_unit"].dropna().astype(str).unique().tolist()
        if "oxygen_unit" in work.columns
        else []
    )
    thresh = float(np.quantile(vals, quantile))
    return {
        "threshold": thresh,
        "oxygen_unit": unit_vals[0] if unit_vals else "",
        "quantile": float(quantile),
        "source_splits": list(source_splits),
        "n_samples": int(len(vals)),
        "method": "empirical_quantile_dev_val_only",
    }


def detect_low_oxygen_episodes(
    df: pd.DataFrame,
    threshold: float,
    time_col: str = "time_utc",
    value_col: str = "oxygen_value",
    max_gap_hours: float = 2.0,
    cadence_hours: float = 1.0,
) -> list[dict[str, Any]]:
    """Detect contiguous low oxygen episodes at or below threshold."""
    if df.empty:
        return []
    work = df.copy()
    work["_ts"] = _ensure_utc(work[time_col])
    work["_val"] = pd.to_numeric(work[value_col], errors="coerce")
    work = (
        work.dropna(subset=["_ts", "_val"])
        .groupby("_ts", as_index=False)["_val"]
        .mean()
        .sort_values("_ts")
        .reset_index(drop=True)
    )
    if work.empty:
        return []

    episodes: list[dict[str, Any]] = []
    cur_ts: list[pd.Timestamp] = []
    cur_vals: list[float] = []

    def _flush() -> None:
        if not cur_ts:
            return
        start_ts = cur_ts[0]
        end_ts = cur_ts[-1]
        duration_h = float((end_ts - start_ts).total_seconds() / 3600.0) + float(cadence_hours)
        episodes.append(
            {
                "episode_id": len(episodes) + 1,
                "start_utc": start_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end_utc": end_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "duration_hours": duration_h,
                "n_observations": len(cur_ts),
                "min_oxygen": float(np.min(cur_vals)),
                "mean_oxygen": float(np.mean(cur_vals)),
            }
        )

    for ts_val, oxy_val in zip(work["_ts"], work["_val"]):
        ts = pd.Timestamp(ts_val)
        val = float(oxy_val)
        if val <= threshold:
            if cur_ts:
                gap_h = (ts - cur_ts[-1]).total_seconds() / 3600.0
                if gap_h > max_gap_hours:
                    _flush()
                    cur_ts = []
                    cur_vals = []
            cur_ts.append(ts)
            cur_vals.append(val)
        else:
            if cur_ts:
                _flush()
                cur_ts = []
                cur_vals = []

    _flush()
    return episodes


def _score_alert_series(
    df_model: pd.DataFrame,
    episodes: list[dict[str, Any]],
    alert_threshold: float,
    total_days: float,
) -> dict[str, Any]:
    """Score binary alerts (point_estimate <= alert_threshold) against episodes."""
    if df_model.empty or total_days <= 0:
        return {
            "alert_threshold": float(alert_threshold),
            "n_alerts": 0,
            "n_false_alerts": 0,
            "false_alerts_per_day": 0.0,
            "episodes_detected": 0,
            "episodes_detected_pre_onset": 0,
            "event_recall": None,
            "pre_onset_event_recall": None,
            "mean_lead_time_h": None,
            "median_lead_time_h": None,
        }

    alerts = df_model.loc[df_model["point_estimate"] <= alert_threshold].copy()
    n_alerts = int(len(alerts))

    ep_intervals = [
        (pd.Timestamp(ep["start_utc"]), pd.Timestamp(ep["end_utc"])) for ep in episodes
    ]

    # Mark each alert row as true if its target_utc falls inside any episode.
    if not ep_intervals or alerts.empty:
        n_false = n_alerts
    else:
        target_ts = alerts["target_utc"]
        is_hit = np.zeros(len(alerts), dtype=bool)
        for ep_start, ep_end in ep_intervals:
            is_hit |= ((target_ts >= ep_start) & (target_ts <= ep_end)).to_numpy()
        n_false = int((~is_hit).sum())

    false_per_day = float(n_false / total_days) if total_days > 0 else 0.0

    if not ep_intervals:
        return {
            "alert_threshold": float(alert_threshold),
            "n_alerts": n_alerts,
            "n_false_alerts": n_false,
            "false_alerts_per_day": false_per_day,
            "episodes_detected": 0,
            "episodes_detected_pre_onset": 0,
            "event_recall": None,
            "pre_onset_event_recall": None,
            "mean_lead_time_h": None,
            "median_lead_time_h": None,
        }

    detected = 0
    detected_pre_onset = 0
    lead_times: list[float] = []
    for ep_start, ep_end in ep_intervals:
        matching = alerts.loc[
            (alerts["target_utc"] >= ep_start) & (alerts["target_utc"] <= ep_end)
        ]
        if not matching.empty:
            detected += 1
            pre_onset = matching.loc[matching["origin_utc"] < ep_start]
            if not pre_onset.empty:
                detected_pre_onset += 1
                earliest_origin = pre_onset["origin_utc"].min()
                lead_h = float((ep_start - earliest_origin).total_seconds() / 3600.0)
                lead_times.append(lead_h)

    n_ep = len(ep_intervals)
    return {
        "alert_threshold": float(alert_threshold),
        "n_alerts": n_alerts,
        "n_false_alerts": n_false,
        "false_alerts_per_day": false_per_day,
        "episodes_detected": int(detected),
        "episodes_detected_pre_onset": int(detected_pre_onset),
        "event_recall": float(detected / n_ep),
        "pre_onset_event_recall": float(detected_pre_onset / n_ep),
        "mean_lead_time_h": float(np.mean(lead_times)) if lead_times else None,
        "median_lead_time_h": float(np.median(lead_times)) if lead_times else None,
    }


def _match_threshold_to_budget(
    df_model: pd.DataFrame,
    episodes: list[dict[str, Any]],
    total_days: float,
    budget_per_day: float,
) -> dict[str, Any]:
    """Select the highest alert threshold keeping false alerts per day <= budget."""
    preds = np.sort(
        df_model["point_estimate"].dropna().to_numpy(dtype=float)
    )
    if len(preds) == 0:
        return _score_alert_series(df_model, episodes, float("-inf"), total_days)

    if len(preds) > 80:
        candidates = np.unique(np.quantile(preds, np.linspace(0.0, 1.0, 81)))
    else:
        candidates = np.unique(preds)

    # Include a threshold strictly below min prediction so zero alerts is reachable.
    below_min = float(preds[0] - 1e-6)
    best = _score_alert_series(df_model, episodes, below_min, total_days)
    for cand in candidates:
        scored = _score_alert_series(df_model, episodes, float(cand), total_days)
        if scored["false_alerts_per_day"] <= budget_per_day + 1e-12:
            best = scored
        else:
            break
    return best


def evaluate_early_warning(
    preds_df: pd.DataFrame,
    threshold: float,
    split: str = "test",
    horizon_h: int | float | None = None,
    model_ids: Sequence[str] | None = None,
    false_alert_budget_per_day: float = 1.0,
    max_gap_hours: float = 2.0,
    subset_name: str | None = SUBSET_PAIRED,
    cadence_hours: float = 1.0,
) -> dict[str, Any]:
    """Evaluate low oxygen episode recall, false alerts per day, and lead time."""
    norm_h = _normalize_horizon_value(horizon_h) if horizon_h is not None else None
    if preds_df.empty:
        return {
            "threshold": float(threshold),
            "split": split,
            "horizon_h": norm_h,
            "subset_name": subset_name,
            "false_alert_budget_per_day": float(false_alert_budget_per_day),
            "episode_count": 0,
            "episode_scarcity": True,
            "episodes": [],
            "total_evaluated_days": 0.0,
            "models": {},
        }

    work = _normalize_predictions_frame(preds_df)
    if "split" in work.columns and split is not None:
        work = work.loc[work["split"].astype(str) == str(split)].copy()
    work = filter_valid_observations(work)
    if subset_name == SUBSET_PAIRED:
        work = work.loc[work["has_paired_sonar"]].copy()
    if norm_h is not None:
        work = work.loc[work["horizon_h"] == norm_h].copy()

    if work.empty:
        return {
            "threshold": float(threshold),
            "split": split,
            "horizon_h": norm_h,
            "subset_name": subset_name,
            "false_alert_budget_per_day": float(false_alert_budget_per_day),
            "episode_count": 0,
            "episode_scarcity": True,
            "episodes": [],
            "total_evaluated_days": 0.0,
            "models": {},
        }

    # Build deduplicated truth timeline from target_utc and observed_oxygen.
    truth = (
        work[["target_utc", "observed_oxygen"]]
        .drop_duplicates()
        .sort_values("target_utc")
        .rename(columns={"target_utc": "time_utc", "observed_oxygen": "oxygen_value"})
    )
    episodes = detect_low_oxygen_episodes(
        truth,
        threshold=threshold,
        max_gap_hours=max_gap_hours,
        cadence_hours=cadence_hours,
    )
    span_hours = (
        (truth["time_utc"].max() - truth["time_utc"].min()).total_seconds() / 3600.0
        + float(cadence_hours)
    )
    total_days = max(1.0 / 24.0, float(span_hours / 24.0))

    avail_models = sorted(work["model_id"].unique().tolist(), key=_model_sort_key)
    selected_models = (
        [m for m in model_ids if m in set(avail_models)]
        if model_ids is not None
        else avail_models
    )

    model_results: dict[str, Any] = {}
    for m in selected_models:
        m_df = work.loc[work["model_id"] == m].copy()
        m_df = m_df.loc[np.isfinite(m_df["point_estimate"].to_numpy(dtype=float))]
        raw_score = _score_alert_series(m_df, episodes, threshold, total_days)
        budget_score = _match_threshold_to_budget(
            m_df, episodes, total_days, false_alert_budget_per_day
        )
        model_results[m] = {
            "raw_threshold": raw_score,
            "matched_false_alert_budget": budget_score,
            "budget_tuning_note": (
                "Threshold matched on evaluated split for diagnostic comparison"
            ),
        }

    return {
        "threshold": float(threshold),
        "split": split,
        "horizon_h": norm_h if norm_h is not None else "all",
        "subset_name": subset_name,
        "false_alert_budget_per_day": float(false_alert_budget_per_day),
        "episode_count": len(episodes),
        "episode_scarcity": len(episodes) < MIN_EPISODES_NON_SCARCE,
        "scarcity_note": (
            "Fewer than 5 low oxygen episodes in evaluation split; treat recall and lead time as exploratory"
            if len(episodes) < MIN_EPISODES_NON_SCARCE
            else "At least 5 low oxygen episodes present"
        ),
        "episodes": episodes,
        "total_evaluated_days": total_days,
        "models": model_results,
    }
