"""Generate benchmark reports, decision summary JSON, and forecast figures."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.eval.metrics import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    MIN_INDEPENDENT_BLOCKS,
    SUBSET_PAIRED,
    SUBSET_SENSOR_ALL,
    compute_missing_sonar_diagnostic,
    compute_paired_delta_mae,
    compute_weekly_metrics,
    derive_low_oxygen_threshold,
    evaluate_early_warning,
    evaluate_predictions,
)
from src.eval.splits import (
    assign_split,
    check_split_embargo,
    split_boundaries_from_config,
    split_boundaries_to_dict,
)

ALL_MODEL_ORDER: tuple[str, ...] = (
    "P",
    "S",
    "OLS",
    "X",
    "X+",
    "X+_lag1",
    "X_res",
    "X+_res",
    "AquaPatch",
    "T0",
    "T1",
    "T2",
    "T2_lag1",
    "T0_28M",
    "T1_28M",
    "T2_28M",
)

EXTENDED_SENSOR_ONLY_MODELS: tuple[str, ...] = (
    "P",
    "S",
    "OLS",
    "X",
    "X_res",
    "AquaPatch",
    "T0",
    "T1",
    "T0_28M",
    "T1_28M",
)

EXTENDED_BASELINE_MODELS: tuple[str, ...] = (
    "P",
    "S",
    "OLS",
    "X",
    "X+",
    "X+_lag1",
    "X_res",
    "X+_res",
    "AquaPatch",
)

TIMESTRAL_FAMILY_MODELS: tuple[str, ...] = (
    "T0",
    "T1",
    "T2",
    "T2_lag1",
    "T0_28M",
    "T1_28M",
    "T2_28M",
)


def _model_sort_key(model_id: str) -> tuple[int, str]:
    if model_id in ALL_MODEL_ORDER:
        return (ALL_MODEL_ORDER.index(model_id), model_id)
    return (len(ALL_MODEL_ORDER), model_id)


def _clean_for_json(obj: Any) -> Any:
    """Convert numpy types and non finite floats to valid JSON primitives."""
    if isinstance(obj, dict):
        return {str(k): _clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        ts = obj.tz_convert("UTC") if obj.tzinfo is not None else obj.tz_localize("UTC")
        return ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    return obj


def _fmt_num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(val):
        return "n/a"
    return f"{val:.{digits}f}"


def _reject_synthetic_data(paired_df: pd.DataFrame, allow_synthetic: bool) -> None:
    if allow_synthetic:
        return
    if "is_synthetic" in paired_df.columns:
        flags = paired_df["is_synthetic"].fillna(False).astype(bool)
        if flags.any():
            raise ValueError(
                "Refusing to generate real benchmark outputs from synthetic fixture data"
            )


def _load_yaml(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    return loaded if isinstance(loaded, dict) else {}


def _choose_primary_horizon(horizons: list[int], config: Mapping[str, Any]) -> int:
    eval_cfg = config.get("evaluation", {}) if isinstance(config, Mapping) else {}
    configured = eval_cfg.get("primary_horizon_h")
    if configured is not None and int(configured) in horizons:
        return int(configured)
    if 1 in horizons:
        return 1
    if not horizons:
        return 1
    return int(horizons[0])


def _select_best_model(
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


def compute_extended_comparisons(
    preds_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    split: str = "test",
    subset_name: str = SUBSET_PAIRED,
    horizons: Sequence[int] | None = None,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    min_independent_blocks: int = MIN_INDEPENDENT_BLOCKS,
) -> list[dict[str, Any]]:
    """Run moving block bootstrap comparisons across all 16 GIFAS models."""
    if preds_df.empty:
        return []
    present_models = set(preds_df["model_id"].astype(str).unique())
    eval_horizons = (
        [int(h) for h in horizons]
        if horizons is not None
        else sorted(preds_df["horizon_h"].dropna().astype(int).unique().tolist())
    )

    candidate_pairs: list[tuple[str, str, str]] = [
        ("T1", "T2", "T1_minus_T2"),
        ("T1_28M", "T2_28M", "T1_28M_minus_T2_28M"),
        ("X", "X+", "X_minus_Xplus"),
        ("T2_lag1", "T2", "T2_lag1_minus_T2"),
        ("X", "X_res", "X_minus_X_res"),
        ("X+", "X+_res", "Xplus_minus_Xplus_res"),
        ("T0", "T0_28M", "T0_minus_T0_28M"),
        ("T1", "T1_28M", "T1_minus_T1_28M"),
        ("T2", "T2_28M", "T2_minus_T2_28M"),
    ]
    active_pairs = [
        (a, b, lbl)
        for (a, b, lbl) in candidate_pairs
        if a in present_models and b in present_models
    ]

    results: list[dict[str, Any]] = []
    horizon_targets: list[int | None] = list(eval_horizons) + [None]

    for h in horizon_targets:
        for model_a, model_b, label in active_pairs:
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

        best_baseline = _select_best_model(
            metrics_df, subset_name, h, [m for m in EXTENDED_BASELINE_MODELS if m in present_models]
        )
        best_timestral = _select_best_model(
            metrics_df, subset_name, h, [m for m in TIMESTRAL_FAMILY_MODELS if m in present_models]
        )
        if best_baseline is not None and best_timestral is not None:
            results.append(
                compute_paired_delta_mae(
                    preds_df=preds_df,
                    model_a=best_baseline,
                    model_b=best_timestral,
                    split=split,
                    subset_name=subset_name,
                    horizon_h=h,
                    n_resamples=n_resamples,
                    seed=seed,
                    min_independent_blocks=min_independent_blocks,
                    label="strongest_baseline_minus_best_timestral",
                )
            )

        if best_baseline is not None and "T2" in present_models:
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

        best_sensor = _select_best_model(
            metrics_df,
            subset_name,
            h,
            [m for m in ("P", "S", "OLS", "X", "X_res", "AquaPatch") if m in present_models],
        )
        if best_sensor is not None and best_sensor != best_baseline and "T2" in present_models:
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


def _select_preselected_test_week(
    preds_df: pd.DataFrame,
    horizon_h: int,
) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Select the first full test week with paired sonar coverage.

    Selection depends only on timestamps and paired sonar coverage, never on
    model forecast errors.
    """
    sub = preds_df.loc[
        (preds_df["split"].astype(str) == "test")
        & (preds_df["horizon_h"].astype(int) == int(horizon_h))
        & (preds_df["model_id"].isin(["T1", "T2"]))
    ].copy()
    if sub.empty:
        return None
    sub["target_utc"] = pd.to_datetime(sub["target_utc"], utc=True)
    sub["has_paired_sonar"] = sub["has_paired_sonar"].fillna(False).astype(bool)

    paired_sub = sub.loc[sub["has_paired_sonar"]]
    base = paired_sub if not paired_sub.empty else sub
    t_min = base["target_utc"].min()
    t_max = base["target_utc"].max()
    if pd.isna(t_min) or pd.isna(t_max):
        return None

    step = pd.Timedelta(days=1)
    cursor = t_min.normalize()
    while cursor <= t_max:
        end = cursor + pd.Timedelta(days=7)
        win = base.loc[(base["target_utc"] >= cursor) & (base["target_utc"] < end)]
        if win["target_utc"].nunique() >= 48:
            return (cursor, end)
        cursor += step
    return (t_min, min(t_max, t_min + pd.Timedelta(days=7)))


def plot_test_week_forecast(
    preds_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    out_path: Path,
    horizon_h: int,
    oxygen_unit: str,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Render actual oxygen, T1, T2, and top 28M / residual models for a test week."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    window = _select_preselected_test_week(preds_df, horizon_h)
    if window is None:
        return {"created": False, "reason": "no_test_predictions_for_figure"}

    start_utc, end_utc = window
    sub = preds_df.loc[
        (preds_df["split"].astype(str) == "test")
        & (preds_df["horizon_h"].astype(int) == int(horizon_h))
    ].copy()
    sub["target_utc"] = pd.to_datetime(sub["target_utc"], utc=True)
    sub = sub.loc[(sub["target_utc"] >= start_utc) & (sub["target_utc"] < end_utc)]

    def _model_line(mid: str) -> pd.DataFrame:
        return (
            sub.loc[sub["model_id"] == mid].drop_duplicates("target_utc").sort_values("target_utc")
        )

    t1 = _model_line("T1")
    t2 = _model_line("T2")
    t2_28m = _model_line("T2_28M")
    x_res = _model_line("X_res")
    truth = (
        sub[["target_utc", "observed_oxygen"]]
        .dropna()
        .drop_duplicates("target_utc")
        .sort_values("target_utc")
    )

    p_df = paired_df.copy()
    p_df["time_utc"] = pd.to_datetime(p_df["time_utc"], utc=True)
    p_win = p_df.loc[(p_df["time_utc"] >= start_utc) & (p_df["time_utc"] < end_utc)].sort_values(
        "time_utc"
    )

    fig, (ax_oxy, ax_dep) = plt.subplots(
        2,
        1,
        figsize=(11.5, 6.4),
        sharex=True,
        gridspec_kw={"height_ratios": [2.3, 1.0]},
    )
    fig.patch.set_facecolor("#FFFFFF")

    if not truth.empty:
        ax_oxy.plot(
            truth["target_utc"],
            truth["observed_oxygen"],
            color="#111111",
            linewidth=1.9,
            label="Actual dissolved oxygen",
            zorder=5,
        )

    if not t1.empty:
        ax_oxy.plot(
            t1["target_utc"],
            t1["point_estimate"],
            color="#3B6FB6",
            linewidth=1.3,
            linestyle="--",
            label="T1 5M sensor only median",
            zorder=3,
        )
        if {"q10", "q90"}.issubset(t1.columns):
            ax_oxy.fill_between(
                t1["target_utc"],
                pd.to_numeric(t1["q10"], errors="coerce"),
                pd.to_numeric(t1["q90"], errors="coerce"),
                color="#3B6FB6",
                alpha=0.10,
                label="T1 5M 80 percent interval",
            )

    if not t2.empty:
        ax_oxy.plot(
            t2["target_utc"],
            t2["point_estimate"],
            color="#FA500F",
            linewidth=1.4,
            label="T2 5M sensor plus behavior median",
            zorder=4,
        )
        if {"q10", "q90"}.issubset(t2.columns):
            ax_oxy.fill_between(
                t2["target_utc"],
                pd.to_numeric(t2["q10"], errors="coerce"),
                pd.to_numeric(t2["q90"], errors="coerce"),
                color="#FA500F",
                alpha=0.12,
                label="T2 5M 80 percent interval",
            )

    if not t2_28m.empty:
        ax_oxy.plot(
            t2_28m["target_utc"],
            t2_28m["point_estimate"],
            color="#6E3CBC",
            linewidth=1.35,
            linestyle="-.",
            label="T2 28M sensor plus behavior median",
            zorder=4,
        )

    if not x_res.empty:
        ax_oxy.plot(
            x_res["target_utc"],
            x_res["point_estimate"],
            color="#1F7A72",
            linewidth=1.15,
            linestyle=":",
            label="XGBoost residual target",
            zorder=3,
        )

    if threshold is not None and math.isfinite(threshold):
        ax_oxy.axhline(
            threshold,
            color="#A62639",
            linewidth=1.1,
            linestyle=":",
            label=f"Low oxygen threshold ({threshold:.2f})",
        )

    unit_label = (
        "percent saturation" if oxygen_unit == "pct_sat" else (oxygen_unit or "oxygen unit")
    )
    ax_oxy.set_ylabel(f"Oxygen ({unit_label})")
    start_str = start_utc.strftime("%Y/%m/%d")
    end_str = end_utc.strftime("%Y/%m/%d")
    ax_oxy.set_title(
        f"GIFAS test week forecast comparison at {horizon_h} hour horizon ({start_str} to {end_str} UTC)",
        loc="left",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax_oxy.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)
    ax_oxy.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", fontsize=8.0, ncol=2)
    ax_oxy.spines["top"].set_visible(False)
    ax_oxy.spines["right"].set_visible(False)

    if not p_win.empty and "school_depth_m" in p_win.columns:
        ax_dep.plot(
            p_win["time_utc"],
            pd.to_numeric(p_win["school_depth_m"], errors="coerce"),
            color="#1F7A72",
            linewidth=1.4,
            label="Mean school depth",
        )
        ax_dep.invert_yaxis()
        ax_dep.set_ylabel("Depth (m)")
        ax_dep.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", fontsize=8.5)
    else:
        ax_dep.text(
            0.5,
            0.5,
            "School depth unavailable in selected window",
            ha="center",
            va="center",
            transform=ax_dep.transAxes,
            fontsize=9,
            color="#555555",
        )
    ax_dep.set_xlabel("Target time (UTC)")
    ax_dep.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)
    ax_dep.spines["top"].set_visible(False)
    ax_dep.spines["right"].set_visible(False)
    ax_dep.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return {
        "created": True,
        "path": str(out_path),
        "window_start_utc": start_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window_end_utc": end_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "horizon_h": int(horizon_h),
    }


def _find_comparison(
    comparisons: list[dict[str, Any]],
    comparison_name: str,
    horizon_h: int | str,
) -> dict[str, Any] | None:
    for item in comparisons:
        if item.get("comparison") == comparison_name and str(item.get("horizon_h")) == str(
            horizon_h
        ):
            return item
    return None


def _render_benchmark_markdown(
    metrics_df: pd.DataFrame,
    comparisons: list[dict[str, Any]],
    summary: dict[str, Any],
) -> str:
    unit = summary.get("oxygen_unit") or "unit"
    primary = summary.get("primary_decision") or {}
    splits = summary.get("split_boundaries") or {}
    ew = summary.get("early_warning") or {}
    miss = summary.get("missing_sonar_diagnostic") or {}
    models_count = int(metrics_df["model_id"].nunique()) if not metrics_df.empty else 0

    lines: list[str] = [
        "# Fishstral GIFAS Forecast Benchmark Report",
        "",
        "## Overview",
        "",
        f"This report summarizes strictly causal rolling origin forecasts across {models_count} models "
        f"evaluated on the held out GIFAS test split. Oxygen measurements are reported in `{unit}` "
        f"(percent saturation).",
        "",
        f"Primary verdict (`T1` minus `T2` at horizon `{primary.get('horizon_h')}` hours): "
        f"**{primary.get('verdict', 'inconclusive')}** "
        f"(delta MAE `{_fmt_num(primary.get('delta_mae'))}` `{unit}`, "
        f"95 percent moving block bootstrap interval from `{_fmt_num(primary.get('ci_low'))}` to `{_fmt_num(primary.get('ci_high'))}`).",
        "",
        "## Chronological Split Boundaries",
        "",
        "Splits use common UTC date cutoffs across cages and probes with strict target embargo "
        "so no dev target enters validation and no validation target enters test.",
        "",
        "| Split | Start UTC | End UTC | Unique timestamps |",
        "| --- | --- | --- | --- |",
        f"| dev | `{splits.get('dev_start_utc', 'n/a')}` | `{splits.get('dev_end_utc', 'n/a')}` | {splits.get('n_dev_timestamps', 'n/a')} |",
        f"| val | `{splits.get('val_start_utc', 'n/a')}` | `{splits.get('val_end_utc', 'n/a')}` | {splits.get('n_val_timestamps', 'n/a')} |",
        f"| test | `{splits.get('test_start_utc', 'n/a')}` | `{splits.get('test_end_utc', 'n/a')}` | {splits.get('n_test_timestamps', 'n/a')} |",
        "",
        "## Paired Sonar Test Metrics (All 16 Models)",
        "",
        f"All {models_count} models within each horizon share the exact same intersection of eligible origins where sonar is available. "
        "Because seasonal persistence (`S`) requires a prior 24 hour observation, the full intersection drops origins where `S` is missing, "
        "whereas direct pairwise bootstrap comparisons below use all shared origins available for each pair.",
        "",
        f"| Horizon (h) | Model | Origins | Missing | MAE ({unit}) | RMSE ({unit}) | Bias ({unit}) | Cov 80 | Cov 90 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    paired_rows = (
        metrics_df.loc[metrics_df["subset_name"] == SUBSET_PAIRED]
        if not metrics_df.empty
        else metrics_df
    )
    for rec in paired_rows.to_dict(orient="records"):
        lines.append(
            f"| {rec['horizon_h']} | `{rec['model_id']}` | {rec['n_origins']} | {rec['n_missing_preds']} | "
            f"{_fmt_num(rec['mae'])} | {_fmt_num(rec['rmse'])} | {_fmt_num(rec['bias'])} | "
            f"{_fmt_num(rec['coverage_80'], 3)} | {_fmt_num(rec['coverage_90'], 3)} |"
        )

    lines.extend(
        [
            "",
            "## Sensor Only Evaluation Across All Observed Hours",
            "",
            "Sensor only models are evaluated separately across every observed oxygen hour without dropping hours that lack sonar.",
            "",
            f"| Horizon (h) | Model | Origins | Missing | MAE ({unit}) | RMSE ({unit}) | Bias ({unit}) | Cov 80 | Cov 90 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    sensor_rows = (
        metrics_df.loc[metrics_df["subset_name"] == SUBSET_SENSOR_ALL]
        if not metrics_df.empty
        else metrics_df
    )
    for rec in sensor_rows.to_dict(orient="records"):
        lines.append(
            f"| {rec['horizon_h']} | `{rec['model_id']}` | {rec['n_origins']} | {rec['n_missing_preds']} | "
            f"{_fmt_num(rec['mae'])} | {_fmt_num(rec['rmse'])} | {_fmt_num(rec['bias'])} | "
            f"{_fmt_num(rec['coverage_80'], 3)} | {_fmt_num(rec['coverage_90'], 3)} |"
        )

    lines.extend(
        [
            "",
            "## Key Pairwise Decision Comparisons (Moving Block Bootstrap)",
            "",
            "All intervals use 2,000 moving block bootstrap resamples (seed 42) with autocorrelation selected block length. "
            "Positive delta MAE means Model B achieves lower error than Model A.",
            "",
            f"| Comparison | Horizon | Model A | Model B | Origins | Delta MAE ({unit}) | 95% CI low | 95% CI high | Lag 1 AC | Block len | Indep blocks | Verdict |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for comp in comparisons:
        lines.append(
            f"| `{comp.get('comparison')}` | {comp.get('horizon_h')} | `{comp.get('model_a')}` | `{comp.get('model_b')}` | "
            f"{comp.get('n_obs', 'n/a')} | "
            f"{_fmt_num(comp.get('delta_mae'))} | {_fmt_num(comp.get('ci_low'))} | {_fmt_num(comp.get('ci_high'))} | "
            f"{_fmt_num(comp.get('lag1_autocorr'), 3)} | {comp.get('block_length', 'n/a')} | "
            f"{comp.get('n_independent_blocks', 'n/a')} | {comp.get('verdict', 'inconclusive')} |"
        )

    fisher_dn = miss.get("fisher_exact_day_night") or {}
    mwu = miss.get("mann_whitney_u_oxygen") or {}
    lines.extend(
        [
            "",
            "## Key Takeaways from Expanded Model Suite",
            "",
        ]
    )
    c_xres_1 = _find_comparison(comparisons, "X_minus_X_res", 1)
    c_xpres_1 = _find_comparison(comparisons, "Xplus_minus_Xplus_res", 1)
    c_t1_28_1 = _find_comparison(comparisons, "T1_minus_T1_28M", 1)
    c_t0_28_1 = _find_comparison(comparisons, "T0_minus_T0_28M", 1)
    c_t1t2_28_1 = _find_comparison(comparisons, "T1_28M_minus_T2_28M", 1)
    c_best_1 = _find_comparison(comparisons, "strongest_baseline_minus_best_timestral", 1)
    c_best_6 = _find_comparison(comparisons, "strongest_baseline_minus_best_timestral", 6)

    if c_xres_1:
        lines.append(
            f"1. **Residual target XGBoost fix (`X` minus `X_res` at 1h)**: delta MAE `{_fmt_num(c_xres_1.get('delta_mae'))}` `{unit}` "
            f"(CI `{_fmt_num(c_xres_1.get('ci_low'))}` to `{_fmt_num(c_xres_1.get('ci_high'))}`, verdict `{c_xres_1.get('verdict')}`)."
        )
    if c_xpres_1:
        lines.append(
            f"2. **Residual target with behavior (`X+` minus `X+_res` at 1h)**: delta MAE `{_fmt_num(c_xpres_1.get('delta_mae'))}` `{unit}` "
            f"(CI `{_fmt_num(c_xpres_1.get('ci_low'))}` to `{_fmt_num(c_xpres_1.get('ci_high'))}`, verdict `{c_xpres_1.get('verdict')}`)."
        )
    if c_t0_28_1 and c_t1_28_1:
        lines.append(
            f"3. **Timestral 28M versus 5M at 1h**: `T0` minus `T0_28M` delta MAE `{_fmt_num(c_t0_28_1.get('delta_mae'))}` `{unit}` (`{c_t0_28_1.get('verdict')}`); "
            f"`T1` minus `T1_28M` delta MAE `{_fmt_num(c_t1_28_1.get('delta_mae'))}` `{unit}` (`{c_t1_28_1.get('verdict')}`)."
        )
    if c_t1t2_28_1:
        lines.append(
            f"4. **Behavior signal with Timestral 28M (`T1_28M` minus `T2_28M` at 1h)**: delta MAE `{_fmt_num(c_t1t2_28_1.get('delta_mae'))}` `{unit}` "
            f"(CI `{_fmt_num(c_t1t2_28_1.get('ci_low'))}` to `{_fmt_num(c_t1t2_28_1.get('ci_high'))}`, verdict `{c_t1t2_28_1.get('verdict')}`)."
        )
    if c_best_1:
        lines.append(
            f"5. **Strongest baseline versus best Timestral**: at 1h (`{c_best_1.get('model_a')}` vs `{c_best_1.get('model_b')}`), delta MAE `{_fmt_num(c_best_1.get('delta_mae'))}` `{unit}` (`{c_best_1.get('verdict')}`); "
            + (
                f"at 6h (`{c_best_6.get('model_a')}` vs `{c_best_6.get('model_b')}`), delta MAE `{_fmt_num(c_best_6.get('delta_mae'))}` `{unit}` (`{c_best_6.get('verdict')}`)."
                if c_best_6
                else ""
            )
        )

    lines.extend(
        [
            "",
            "## Missing Sonar Diagnostic",
            "",
            f"Observed oxygen hours audited: {miss.get('n_observed_oxygen', 0)}. "
            f"Missing sonar rate overall: {_fmt_num(miss.get('missing_rate_overall'), 3)}. "
            f"Day missing rate: {_fmt_num(miss.get('day_missing_rate'), 3)} ({miss.get('day_missing_n', 0)} of {miss.get('day_n', 0)}). "
            f"Night missing rate: {_fmt_num(miss.get('night_missing_rate'), 3)} ({miss.get('night_missing_n', 0)} of {miss.get('night_n', 0)}). "
            f"Fisher exact p value (night versus day): {_fmt_num(fisher_dn.get('p_value'), 4)}.",
            "",
            f"Oxygen mean when sonar is present: {_fmt_num(miss.get('oxygen_mean_present'))} (median {_fmt_num(miss.get('oxygen_median_present'))}). "
            f"Oxygen mean when sonar is missing: {_fmt_num(miss.get('oxygen_mean_missing'))} (median {_fmt_num(miss.get('oxygen_median_missing'))}). "
            f"Mann Whitney U p value: {_fmt_num(mwu.get('p_value'), 4)}.",
            "",
            "## Early Warning Evaluation",
            "",
            f"Declared low oxygen threshold: {_fmt_num(ew.get('threshold'))} `{unit}` (10th percentile of dev and val only). "
            f"Contiguous episodes in evaluation split: {ew.get('episode_count', 0)}. "
            f"Scarcity flag (fewer than 5 episodes): {ew.get('episode_scarcity', True)}.",
            "",
            "| Model | Raw recall | Pre onset recall | Raw false alerts/day | Mean lead (h) | Budget recall | Budget false alerts/day | Budget lead (h) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for model_id, m_res in (ew.get("models") or {}).items():
        raw = m_res.get("raw_threshold") or {}
        bud = m_res.get("matched_false_alert_budget") or {}
        lines.append(
            f"| `{model_id}` | {_fmt_num(raw.get('event_recall'), 3)} | {_fmt_num(raw.get('pre_onset_event_recall'), 3)} | "
            f"{_fmt_num(raw.get('false_alerts_per_day'), 3)} | {_fmt_num(raw.get('mean_lead_time_h'), 2)} | "
            f"{_fmt_num(bud.get('event_recall'), 3)} | {_fmt_num(bud.get('false_alerts_per_day'), 3)} | "
            f"{_fmt_num(bud.get('mean_lead_time_h'), 2)} |"
        )

    lines.extend(
        [
            "",
            "## Reproducibility and Embargo Check",
            "",
            f"Target boundary embargo passed: {summary.get('embargo_check', {}).get('passed', False)}. "
            f"Violations found: {summary.get('embargo_check', {}).get('n_total_violations', 0)}.",
            "",
            "Figure output: `reports/figures/test_week_forecast.png`.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_decision_memo(summary: dict[str, Any]) -> str:
    unit = summary.get("oxygen_unit") or "unit"
    primary = summary.get("primary_decision") or {}
    verdict = primary.get("verdict", "inconclusive")
    reason = primary.get("verdict_reason", "unknown")
    ew = summary.get("early_warning") or {}
    miss = summary.get("missing_sonar_diagnostic") or {}
    embargo = summary.get("embargo_check") or {}
    comps = summary.get("comparisons") or []

    c_t1t2_28 = _find_comparison(comps, "T1_28M_minus_T2_28M", 1) or {}
    c_xres = _find_comparison(comps, "X_minus_X_res", 1) or {}
    c_t1_28 = _find_comparison(comps, "T1_minus_T1_28M", 1) or {}
    c_best_b = _find_comparison(comps, "strongest_baseline_minus_best_timestral", 1) or {}

    if verdict == "positive":
        interpretation = (
            "Adding paired sonar school behavior covariates produced a statistically supported "
            "reduction in forecast MAE on the held out test split."
        )
    elif verdict == "negative":
        interpretation = (
            "Adding paired sonar school behavior covariates increased forecast MAE relative to "
            "the sensor only model on the held out test split."
        )
    else:
        interpretation = (
            "The evidence on the held out test split is inconclusive. Either the 95 percent block "
            "bootstrap confidence interval spans zero or fewer than 8 independent temporal blocks "
            "were available."
        )

    lines = [
        "# Fishstral Decision Memo",
        "",
        "## Decision Question",
        "",
        "Does adding causal fish school behavior summaries derived from in cage sonar improve "
        "short horizon dissolved oxygen forecasts compared to an identical sensor only foundation model?",
        "",
        "## Verdict",
        "",
        f"**{verdict.upper()}** (reason: `{reason}`).",
        "",
        interpretation,
        "",
        "## Primary Evidence (16 Model Suite)",
        "",
        f"Primary metric: delta MAE equal to MAE(`T1`) minus MAE(`T2`) in `{unit}` at horizon "
        f"`{primary.get('horizon_h')}` hours (positive values favor behavior features).",
        "",
        f"Estimated delta MAE (`T1` minus `T2`, 5M): `{_fmt_num(primary.get('delta_mae'))}` `{unit}` "
        f"(T1 MAE `{_fmt_num(primary.get('mae_a'))}`, T2 MAE `{_fmt_num(primary.get('mae_b'))}`).",
        "",
        f"95 percent moving block bootstrap confidence interval: "
        f"`{_fmt_num(primary.get('ci_low'))}` to `{_fmt_num(primary.get('ci_high'))}` `{unit}` "
        f"over {primary.get('n_obs', 0)} paired origins.",
        "",
        f"Autocorrelation adjustment: lag 1 autocorrelation `{_fmt_num(primary.get('lag1_autocorr'), 3)}`, "
        f"block length {primary.get('block_length', 'n/a')} hours, "
        f"independent blocks {primary.get('n_independent_blocks', 'n/a')}.",
        "",
        "## Additional Model Family Findings (1h Horizon)",
        "",
        f"1. **Timestral 28M behavior test (`T1_28M` minus `T2_28M`)**: delta MAE `{_fmt_num(c_t1t2_28.get('delta_mae'))}` `{unit}` "
        f"(CI `{_fmt_num(c_t1t2_28.get('ci_low'))}` to `{_fmt_num(c_t1t2_28.get('ci_high'))}`, verdict `{c_t1t2_28.get('verdict', 'n/a')}`).",
        f"2. **Residual target fix (`X` minus `X_res`)**: delta MAE `{_fmt_num(c_xres.get('delta_mae'))}` `{unit}` "
        f"(CI `{_fmt_num(c_xres.get('ci_low'))}` to `{_fmt_num(c_xres.get('ci_high'))}`, verdict `{c_xres.get('verdict', 'n/a')}`).",
        f"3. **Model scale (`T1` minus `T1_28M`)**: delta MAE `{_fmt_num(c_t1_28.get('delta_mae'))}` `{unit}` "
        f"(CI `{_fmt_num(c_t1_28.get('ci_low'))}` to `{_fmt_num(c_t1_28.get('ci_high'))}`, verdict `{c_t1_28.get('verdict', 'n/a')}`).",
        f"4. **Best baseline versus best Timestral**: `{c_best_b.get('model_a', 'n/a')}` versus `{c_best_b.get('model_b', 'n/a')}`, "
        f"delta MAE `{_fmt_num(c_best_b.get('delta_mae'))}` `{unit}` (verdict `{c_best_b.get('verdict', 'n/a')}`).",
        "",
        "## Robustness and Caveats",
        "",
        f"1. Split embargo check passed: `{embargo.get('passed', False)}` "
        f"({embargo.get('n_total_violations', 0)} crossing targets).",
        f"2. Missing sonar rate across observed oxygen hours is "
        f"`{_fmt_num(miss.get('missing_rate_overall'), 3)}`. "
        "Day versus night missingness and oxygen shift statistics are documented in `reports/benchmark.md`.",
        f"3. Early warning evaluation detected {ew.get('episode_count', 0)} contiguous low oxygen episodes "
        f"below `{_fmt_num(ew.get('threshold'))}` `{unit}` "
        f"(scarcity flag: `{ew.get('episode_scarcity', True)}`).",
        "4. Vision benchmark results from BoostCompTrack evaluate camera feasibility only and are never paired with GIFAS sensor measurements.",
        "5. Cross dataset trout results (`reports/trout_benchmark.md`) evaluate Preore and Royer separately; Royer is a strict 696 hour subset of Preore Campaign 1 rather than an independent farm.",
        "",
        "## Next Step",
        "",
        "Execute the pre registered French rainbow trout raceway passive trial (`reports/trout_pilot_protocol.md`) "
        "to obtain paired multi zone oxygen, flow, feeding, and calibrated camera behavior with enough low oxygen episodes "
        "to decisively resolve whether behavioral covariates improve early warning.",
        "",
    ]
    return "\n".join(lines)


def generate_reports(
    data_path: Path,
    predictions_path: Path,
    config_path: Path | None,
    manifest_path: Path | None,
    vision_json_path: Path | None,
    out_results: Path,
    out_reports: Path,
    out_figures: Path,
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Run full frozen evaluation pipeline and write all tabular, JSON, and MD outputs."""
    paired_df = pd.read_parquet(data_path)
    _reject_synthetic_data(paired_df, allow_synthetic=allow_synthetic)
    preds_df = pd.read_parquet(predictions_path)
    config = _load_yaml(config_path)

    eval_cfg = config.get("evaluation", {}) if isinstance(config, Mapping) else {}
    bench_cfg = config.get("benchmark", {}) if isinstance(config, Mapping) else {}
    n_resamples = int(
        eval_cfg.get(
            "bootstrap_resamples", bench_cfg.get("bootstrap_resamples", DEFAULT_BOOTSTRAP_RESAMPLES)
        )
    )
    seed = int(eval_cfg.get("bootstrap_seed", bench_cfg.get("seed", DEFAULT_BOOTSTRAP_SEED)))
    min_blocks = int(eval_cfg.get("min_independent_blocks", MIN_INDEPENDENT_BLOCKS))
    low_o2_quantile = float(
        eval_cfg.get("low_oxygen_quantile", bench_cfg.get("early_warning_quantile", 0.10))
    )
    false_alert_budget = float(eval_cfg.get("false_alert_budget_per_day", 1.0))

    boundaries = split_boundaries_from_config(paired_df, config=config, time_col="time_utc")
    paired_splits = assign_split(paired_df, boundaries, time_col="time_utc")
    embargo_report = check_split_embargo(preds_df, boundaries)

    horizons = sorted(
        pd.to_numeric(preds_df["horizon_h"], errors="raise").astype(int).unique().tolist()
    )
    primary_horizon = _choose_primary_horizon(horizons, config)
    present_models = sorted(preds_df["model_id"].astype(str).unique().tolist(), key=_model_sort_key)
    sensor_models = [m for m in present_models if m in EXTENDED_SENSOR_ONLY_MODELS]

    paired_metrics_df = evaluate_predictions(
        preds_df,
        split="test",
        horizons=horizons,
        subsets=(SUBSET_PAIRED,),
        models=present_models,
    )
    sensor_metrics_df = evaluate_predictions(
        preds_df,
        split="test",
        horizons=horizons,
        subsets=(SUBSET_SENSOR_ALL,),
        models=sensor_models,
    )
    metrics_df = pd.concat([paired_metrics_df, sensor_metrics_df], ignore_index=True)
    if not metrics_df.empty:
        metrics_df["_morder"] = metrics_df["model_id"].map(_model_sort_key)
        metrics_df["_sorder"] = (
            metrics_df["subset_name"].map({SUBSET_PAIRED: 0, SUBSET_SENSOR_ALL: 1}).fillna(2)
        )
        metrics_df = (
            metrics_df.sort_values(["_sorder", "horizon_h", "_morder"])
            .drop(columns=["_morder", "_sorder"])
            .reset_index(drop=True)
        )

    weekly_df = compute_weekly_metrics(preds_df, split="test", subset_name=SUBSET_PAIRED)
    comparisons = compute_extended_comparisons(
        preds_df=preds_df,
        metrics_df=metrics_df,
        split="test",
        subset_name=SUBSET_PAIRED,
        horizons=horizons,
        n_resamples=n_resamples,
        seed=seed,
        min_independent_blocks=min_blocks,
    )

    configured_thresh = eval_cfg.get("low_oxygen_threshold")
    if configured_thresh is not None:
        unit_vals = paired_df["oxygen_unit"].dropna().astype(str).unique().tolist()
        threshold_info = {
            "threshold": float(configured_thresh),
            "oxygen_unit": unit_vals[0] if unit_vals else "",
            "quantile": None,
            "source_splits": ["config"],
            "n_samples": None,
            "method": "configured_threshold",
        }
    else:
        threshold_info = derive_low_oxygen_threshold(
            paired_df,
            split_series=paired_splits,
            quantile=low_o2_quantile,
        )

    raw_threshold = threshold_info["threshold"]
    threshold_val = float(raw_threshold) if isinstance(raw_threshold, (int, float, str)) else None
    if threshold_val is None:
        raise ValueError("Missing numeric low oxygen threshold")
    missing_diag = compute_missing_sonar_diagnostic(
        paired_df,
        low_oxygen_threshold=threshold_val,
    )
    early_warning = evaluate_early_warning(
        preds_df=preds_df,
        threshold=threshold_val,
        split="test",
        horizon_h=primary_horizon,
        model_ids=present_models,
        false_alert_budget_per_day=false_alert_budget,
        subset_name=SUBSET_PAIRED,
    )

    unit_vals = paired_df["oxygen_unit"].dropna().astype(str).unique().tolist()
    oxygen_unit = unit_vals[0] if unit_vals else ""

    primary_comp = (
        _find_comparison(comparisons, "T1_minus_T2", primary_horizon)
        or _find_comparison(comparisons, "T1_minus_T2", "all")
        or {}
    )

    manifest_rows = 0
    if manifest_path is not None and manifest_path.exists():
        manifest_rows = int(len(pd.read_csv(manifest_path)))

    vision_status: dict[str, Any] = {"status": "not_provided"}
    if vision_json_path is not None and vision_json_path.exists():
        with vision_json_path.open("r", encoding="utf-8") as f:
            vision_status = json.load(f)

    out_results.mkdir(parents=True, exist_ok=True)
    out_reports.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    figure_info = plot_test_week_forecast(
        preds_df=preds_df,
        paired_df=paired_df,
        out_path=out_figures / "test_week_forecast.png",
        horizon_h=primary_horizon,
        oxygen_unit=oxygen_unit,
        threshold=threshold_val,
    )

    best_primary = _select_best_model(metrics_df, SUBSET_PAIRED, primary_horizon, present_models)

    decision_summary = _clean_for_json(
        {
            "evaluation_frozen": True,
            "oxygen_unit": oxygen_unit,
            "primary_horizon_h": primary_horizon,
            "horizons": horizons,
            "models_evaluated": present_models,
            "best_model_primary_horizon": best_primary,
            "primary_decision": primary_comp,
            "comparisons": comparisons,
            "split_boundaries": split_boundaries_to_dict(boundaries),
            "embargo_check": embargo_report,
            "low_oxygen_threshold": threshold_info,
            "early_warning": early_warning,
            "missing_sonar_diagnostic": missing_diag,
            "figure": figure_info,
            "manifest_file_count": manifest_rows,
            "vision_available": vision_status.get("status") != "not_provided",
            "bootstrap_config": {
                "n_resamples": n_resamples,
                "seed": seed,
                "min_independent_blocks": min_blocks,
                "ci_level": 0.95,
            },
        }
    )

    metrics_df.to_csv(out_results / "metrics.csv", index=False)
    weekly_df.to_csv(out_results / "weekly_metrics.csv", index=False)
    with (out_results / "decision_summary.json").open("w", encoding="utf-8") as f:
        json.dump(decision_summary, f, indent=2)

    benchmark_md = _render_benchmark_markdown(metrics_df, comparisons, decision_summary)
    memo_md = _render_decision_memo(decision_summary)
    (out_reports / "benchmark.md").write_text(benchmark_md, encoding="utf-8")
    (out_reports / "decision_memo.md").write_text(memo_md, encoding="utf-8")

    return decision_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Fishstral evaluation metrics, JSON summary, Markdown reports, and figures."
    )
    parser.add_argument("--data", type=Path, required=True, help="Path to paired.parquet")
    parser.add_argument(
        "--predictions", type=Path, required=True, help="Path to predictions.parquet"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--vision-json", type=Path, default=None)
    parser.add_argument("--out-results", type=Path, default=Path("results"))
    parser.add_argument("--out-reports", type=Path, default=Path("reports"))
    parser.add_argument("--out-figures", type=Path, default=Path("reports/figures"))
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Explicit opt in strictly for isolated unit tests",
    )
    args = parser.parse_args()

    summary = generate_reports(
        data_path=args.data,
        predictions_path=args.predictions,
        config_path=args.config,
        manifest_path=args.manifest,
        vision_json_path=args.vision_json,
        out_results=args.out_results,
        out_reports=args.out_reports,
        out_figures=args.out_figures,
        allow_synthetic=args.allow_synthetic,
    )
    primary = summary.get("primary_decision") or {}
    print(
        f"Reports generated over {len(summary.get('models_evaluated', []))} models. "
        f"Primary verdict: {primary.get('verdict', 'inconclusive')} "
        f"(delta MAE {primary.get('delta_mae')})."
    )


if __name__ == "__main__":
    main()
