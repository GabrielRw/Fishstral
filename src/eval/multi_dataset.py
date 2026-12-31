"""Multi dataset statistical evaluation for Preore and Royer trout raceways.

Produces strictly common origin metrics, moving block bootstrap 95 percent
confidence intervals, real early warning evaluations using strictly dev and val
derived thresholds, cross site comparison JSON, and clean Matplotlib figures.
"""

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
    compute_paired_delta_mae,
    derive_low_oxygen_threshold,
    evaluate_early_warning,
    evaluate_predictions,
    filter_valid_observations,
)
from src.eval.splits import SplitBoundaries, assign_split, check_split_embargo

TROUT_MODEL_ORDER: tuple[str, ...] = (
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

TROUT_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("P", "T1_28M", "P_minus_T1_28M"),
    ("OLS", "T1_28M", "OLS_minus_T1_28M"),
    ("X_res", "T1_28M", "X_res_minus_T1_28M"),
    ("AquaPatch", "T1_28M", "AquaPatch_minus_T1_28M"),
    ("T0", "T1", "T0_minus_T1"),
    ("T0_28M", "T1_28M", "T0_28M_minus_T1_28M"),
    ("X", "X_res", "X_minus_X_res"),
    ("T1", "T1_28M", "T1_minus_T1_28M"),
    ("T0", "T0_28M", "T0_minus_T0_28M"),
    ("P", "AquaPatch", "P_minus_AquaPatch"),
    ("P", "X_res", "P_minus_X_res"),
    ("P", "OLS", "P_minus_OLS"),
)


def _trout_sort_key(model_id: str) -> tuple[int, str]:
    if model_id in TROUT_MODEL_ORDER:
        return (TROUT_MODEL_ORDER.index(model_id), model_id)
    return (len(TROUT_MODEL_ORDER), model_id)


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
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


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    return loaded if isinstance(loaded, dict) else {}


def _reject_synthetic(df: pd.DataFrame) -> None:
    if "is_synthetic" in df.columns and df["is_synthetic"].fillna(False).astype(bool).any():
        raise ValueError("Refusing to evaluate synthetic rows inside trout benchmark outputs")


def build_boundaries_from_trout_config(
    df: pd.DataFrame, config: Mapping[str, Any]
) -> SplitBoundaries:
    """Construct exact SplitBoundaries honoring YAML benchmark val/test overrides."""
    times = pd.to_datetime(df["time_utc"], utc=True).dropna().sort_values().unique()
    if len(times) < 3:
        raise ValueError("Need at least 3 timestamps to build trout split boundaries")
    bench = config.get("benchmark", {}) if isinstance(config, Mapping) else {}
    val_override = bench.get("val_start_utc")
    test_override = bench.get("test_start_utc")
    fracs = bench.get("split_fractions", [0.6, 0.2, 0.2])
    dev_f, val_f, test_f = (float(x) for x in fracs)

    val_ts = pd.to_datetime(val_override, utc=True) if val_override is not None else None
    test_ts = pd.to_datetime(test_override, utc=True) if test_override is not None else None
    if val_ts is None or test_ts is None:
        raise ValueError("Expected explicit val_start_utc and test_start_utc in trout config")

    dev_ts = times[times < val_ts]
    mid_ts = times[(times >= val_ts) & (times < test_ts)]
    tst_ts = times[times >= test_ts]
    return SplitBoundaries(
        dev_start_utc=pd.Timestamp(dev_ts[0]),
        dev_end_utc=pd.Timestamp(dev_ts[-1]),
        val_start_utc=pd.Timestamp(mid_ts[0]),
        val_end_utc=pd.Timestamp(mid_ts[-1]),
        test_start_utc=pd.Timestamp(tst_ts[0]),
        test_end_utc=pd.Timestamp(tst_ts[-1]),
        dev_fraction=dev_f,
        val_fraction=val_f,
        test_fraction=test_f,
        n_unique_timestamps=int(len(times)),
        n_dev_timestamps=int(len(dev_ts)),
        n_val_timestamps=int(len(mid_ts)),
        n_test_timestamps=int(len(tst_ts)),
        boundary_rule="Explicit chronological UTC cutoffs from config benchmark section",
        embargo_rule="Exclude dev rows with target_utc >= val_start_utc and val rows with target_utc >= test_start_utc",
    )


def _compute_overlap_proof(preore_df: pd.DataFrame, royer_df: pd.DataFrame) -> dict[str, Any]:
    """Verify exact timestamp and measurement identity between Royer and Preore C1."""
    pre = preore_df.copy()
    roy = royer_df.copy()
    pre["time_utc"] = pd.to_datetime(pre["time_utc"], utc=True)
    roy["time_utc"] = pd.to_datetime(roy["time_utc"], utc=True)
    merged = roy[["time_utc", "oxygen_value", "inlet_oxygen_value", "temperature_c"]].merge(
        pre[["time_utc", "oxygen_value", "inlet_oxygen_value", "temperature_c"]],
        on="time_utc",
        suffixes=("_royer", "_preore"),
        how="inner",
    )
    o2_diff = np.abs(
        pd.to_numeric(merged["oxygen_value_royer"], errors="coerce")
        - pd.to_numeric(merged["oxygen_value_preore"], errors="coerce")
    )
    inlet_diff = np.abs(
        pd.to_numeric(merged["inlet_oxygen_value_royer"], errors="coerce")
        - pd.to_numeric(merged["inlet_oxygen_value_preore"], errors="coerce")
    )
    temp_diff = np.abs(
        pd.to_numeric(merged["temperature_c_royer"], errors="coerce")
        - pd.to_numeric(merged["temperature_c_preore"], errors="coerce")
    )
    return {
        "royer_is_strict_subset_of_preore_c1": bool(
            len(merged) == len(roy) and float(o2_diff.max()) == 0.0
        ),
        "independent_farm": False,
        "royer_rows": int(len(roy)),
        "matched_utc_rows": int(len(merged)),
        "max_abs_outlet_oxygen_diff_mg_l": float(o2_diff.max()) if not o2_diff.empty else None,
        "max_abs_inlet_oxygen_diff_mg_l": float(inlet_diff.max()) if not inlet_diff.empty else None,
        "max_abs_temp_diff_c": float(temp_diff.max()) if not temp_diff.empty else None,
        "royer_extra_columns": ["vaki_weight_g", "leo_biomass_kg"],
        "overlap_note": (
            "Royer and Pastres (Zenodo 7309038, 696h) is a strict subset of Preore Campaign 1 "
            "(Zenodo 5907365) augmented with daily VAKI_WEIGHT_g and LEO_BIOMASS_kg, not an independent farm."
        ),
    }


def _evaluate_trout_dataset(
    dataset_id: str,
    data_path: Path,
    preds_path: Path,
    config_path: Path,
    out_metrics_csv: Path,
) -> dict[str, Any]:
    df = pd.read_parquet(data_path)
    _reject_synthetic(df)
    preds = pd.read_parquet(preds_path)
    cfg = _load_yaml(config_path)

    bench_cfg = cfg.get("benchmark", {})
    horizons = sorted(
        pd.to_numeric(preds["horizon_h"], errors="raise").astype(int).unique().tolist()
    )
    n_resamples = int(bench_cfg.get("bootstrap_resamples", DEFAULT_BOOTSTRAP_RESAMPLES))
    seed = int(bench_cfg.get("seed", DEFAULT_BOOTSTRAP_SEED))

    boundaries = build_boundaries_from_trout_config(df, cfg)
    split_labels = assign_split(df, boundaries, time_col="time_utc")
    embargo = check_split_embargo(preds, boundaries)

    obs_mask = (
        df["oxygen_observed"].fillna(False).astype(bool)
        & pd.to_numeric(df["oxygen_value"], errors="coerce").notna()
    )
    split_obs_counts = {
        s: int((obs_mask & (split_labels == s)).sum()) for s in ("dev", "val", "test")
    }

    present_models = sorted(preds["model_id"].astype(str).unique().tolist(), key=_trout_sort_key)
    metrics_df = evaluate_predictions(
        preds_df=preds,
        split="test",
        horizons=horizons,
        subsets=(SUBSET_SENSOR_ALL,),
        models=present_models,
    )
    if not metrics_df.empty:
        metrics_df["_morder"] = metrics_df["model_id"].map(_trout_sort_key)
        metrics_df = (
            metrics_df.sort_values(["horizon_h", "_morder"])
            .drop(columns=["_morder"])
            .reset_index(drop=True)
        )
    out_metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(out_metrics_csv, index=False)

    comparisons: list[dict[str, Any]] = []
    for h in list(horizons) + [None]:
        for model_a, model_b, label in TROUT_COMPARISONS:
            if model_a in present_models and model_b in present_models:
                comparisons.append(
                    compute_paired_delta_mae(
                        preds_df=preds,
                        model_a=model_a,
                        model_b=model_b,
                        split="test",
                        subset_name=SUBSET_SENSOR_ALL,
                        horizon_h=h,
                        n_resamples=n_resamples,
                        seed=seed,
                        min_independent_blocks=MIN_INDEPENDENT_BLOCKS,
                        label=label,
                    )
                )

    p05_info = derive_low_oxygen_threshold(
        df, split_labels, quantile=0.05, source_splits=("dev", "val")
    )
    p10_info = derive_low_oxygen_threshold(
        df, split_labels, quantile=0.10, source_splits=("dev", "val")
    )
    ref7_info = {
        "threshold": 7.0,
        "oxygen_unit": "mg/L",
        "quantile": None,
        "source_splits": ["welfare_reference"],
        "n_samples": None,
        "method": "trout_stress_reference_mg_l",
    }

    early_warning: dict[str, Any] = {}
    for thresh_key, t_info in (
        ("p05_dev_val", p05_info),
        ("p10_dev_val", p10_info),
        ("ref_7mg_l", ref7_info),
    ):
        ew_by_h: dict[str, Any] = {}
        for h_eval in (1, 3, 6):
            if h_eval in horizons:
                ew_by_h[f"h{h_eval}"] = evaluate_early_warning(
                    preds_df=preds,
                    threshold=float(str(t_info["threshold"])),
                    split="test",
                    horizon_h=h_eval,
                    model_ids=present_models,
                    false_alert_budget_per_day=1.0,
                    subset_name=SUBSET_SENSOR_ALL,
                )
        early_warning[thresh_key] = {
            "threshold_info": t_info,
            "horizons": ew_by_h,
        }

    # Note: verify exact best model per horizon.
    best_by_h: dict[str, dict[str, Any]] = {}
    for h in horizons:
        h_rows = metrics_df.loc[
            (metrics_df["horizon_h"] == h) & (metrics_df["mae"].notna())
        ].sort_values("mae")
        if not h_rows.empty:
            top = h_rows.iloc[0]
            p_row = h_rows.loc[h_rows["model_id"] == "P"]
            p_mae = float(p_row.iloc[0]["mae"]) if not p_row.empty else None
            rel_gain = (
                (100.0 * (p_mae - float(top["mae"])) / p_mae) if (p_mae and p_mae > 0) else None
            )
            best_by_h[str(h)] = {
                "model_id": str(top["model_id"]),
                "mae": float(top["mae"]),
                "persistence_mae": p_mae,
                "relative_gain_vs_persistence_pct": rel_gain,
            }

    obs_all = filter_valid_observations(df)
    o2_vals = pd.to_numeric(obs_all["oxygen_value"], errors="coerce").dropna()

    return {
        "dataset_id": dataset_id,
        "oxygen_unit": "mg/L",
        "source_doi": cfg.get("dataset", {}).get("source_doi"),
        "site_id": cfg.get("dataset", {}).get("site_id"),
        "cage_id": cfg.get("dataset", {}).get("cage_id"),
        "probe_id": cfg.get("dataset", {}).get("probe_id"),
        "total_rows": int(len(df)),
        "observed_oxygen_hours": int(len(obs_all)),
        "observed_oxygen_by_split": split_obs_counts,
        "oxygen_stats_mg_l": {
            "min": float(o2_vals.min()),
            "median": float(o2_vals.median()),
            "mean": float(o2_vals.mean()),
            "max": float(o2_vals.max()),
        },
        "models_evaluated": present_models,
        "horizons": horizons,
        "primary_horizon_h": 1,
        "split_boundaries": boundaries.to_dict(),
        "embargo_check": embargo,
        "best_model_by_horizon": best_by_h,
        "thresholds": {
            "p05_dev_val": p05_info,
            "p10_dev_val": p10_info,
            "ref_7mg_l": ref7_info,
        },
        "early_warning": early_warning,
        "comparisons": comparisons,
        "metrics_csv": str(out_metrics_csv),
        "metrics": metrics_df.to_dict(orient="records"),
    }


def _plot_trout_forecast(
    df: pd.DataFrame,
    preds: pd.DataFrame,
    out_path: Path,
    title: str,
    models_to_plot: Sequence[tuple[str, str, str, str]],
    threshold_mg_l: float,
    threshold_label: str,
    window_days: int | None = None,
) -> dict[str, Any]:
    """Render observed outlet oxygen, inlet oxygen, and selected 1h forecasts."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub = preds.loc[
        (preds["split"].astype(str) == "test") & (preds["horizon_h"].astype(int) == 1)
    ].copy()
    sub["target_utc"] = pd.to_datetime(sub["target_utc"], utc=True)

    t_min = sub["target_utc"].min()
    t_max = sub["target_utc"].max()
    if window_days is not None:
        end_win = min(t_max, t_min + pd.Timedelta(days=window_days))
        sub = sub.loc[(sub["target_utc"] >= t_min) & (sub["target_utc"] <= end_win)]
        start_utc, end_utc = t_min, end_win
    else:
        start_utc, end_utc = t_min, t_max

    truth = (
        sub[["target_utc", "observed_oxygen"]]
        .dropna()
        .drop_duplicates("target_utc")
        .sort_values("target_utc")
    )
    work_df = df.copy()
    work_df["time_utc"] = pd.to_datetime(work_df["time_utc"], utc=True)
    inlet_win = work_df.loc[
        (work_df["time_utc"] >= start_utc) & (work_df["time_utc"] <= end_utc)
    ].sort_values("time_utc")

    fig, ax = plt.subplots(figsize=(11.6, 4.9))
    fig.patch.set_facecolor("#FFFFFF")

    if "inlet_oxygen_value" in inlet_win.columns:
        inlet_vals = pd.to_numeric(inlet_win["inlet_oxygen_value"], errors="coerce")
        if inlet_vals.notna().any():
            ax.plot(
                inlet_win["time_utc"],
                inlet_vals,
                color="#7B8794",
                linewidth=1.1,
                linestyle=":",
                alpha=0.9,
                label="Inlet oxygen (mg/L)",
                zorder=2,
            )

    if not truth.empty:
        ax.plot(
            truth["target_utc"],
            truth["observed_oxygen"],
            color="#111111",
            linewidth=1.7,
            label="Observed outlet oxygen",
            zorder=5,
        )

    for model_id, label, color, linestyle in models_to_plot:
        m_df = (
            sub.loc[sub["model_id"] == model_id]
            .drop_duplicates("target_utc")
            .sort_values("target_utc")
        )
        if m_df.empty:
            continue
        ax.plot(
            m_df["target_utc"],
            pd.to_numeric(m_df["point_estimate"], errors="coerce"),
            color=color,
            linewidth=1.35,
            linestyle=linestyle,
            alpha=0.92,
            label=label,
            zorder=4 if model_id == "T1_28M" else 3,
        )
        if model_id == "T1_28M" and {"q10", "q90"}.issubset(m_df.columns):
            lo = pd.to_numeric(m_df["q10"], errors="coerce")
            hi = pd.to_numeric(m_df["q90"], errors="coerce")
            if lo.notna().any() and hi.notna().any():
                ax.fill_between(
                    m_df["target_utc"],
                    lo,
                    hi,
                    color=color,
                    alpha=0.14,
                    label="T1 28M 80 percent interval",
                    zorder=1,
                )

    ax.axhline(
        threshold_mg_l,
        color="#A62639",
        linewidth=1.15,
        linestyle="--",
        label=threshold_label,
        zorder=2,
    )

    ax.set_ylabel("Dissolved oxygen (mg/L)")
    ax.set_xlabel("Target time (UTC)")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=10)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", fontsize=8.0, ncol=3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return {
        "created": True,
        "path": str(out_path),
        "window_start_utc": start_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window_end_utc": end_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _plot_cross_dataset_mae(
    gifas_metrics_csv: Path,
    preore_metrics_df: pd.DataFrame,
    royer_metrics_df: pd.DataFrame,
    out_path: Path,
) -> dict[str, Any]:
    """Create 3 panel normalized relative MAE vs Persistence across GIFAS, Preore, Royer."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gifas_df = pd.read_csv(gifas_metrics_csv)
    gifas_paired = gifas_df.loc[gifas_df["subset_name"] == SUBSET_PAIRED].copy()

    panels = [
        (
            "GIFAS sea cage (pct sat, n=176 at 1h)",
            gifas_paired,
            ("P", "OLS", "X", "X_res", "AquaPatch", "T1", "T2_28M"),
        ),
        (
            "Preore trout raceway (mg/L, n=654 at 1h)",
            preore_metrics_df,
            ("P", "OLS", "X", "X_res", "AquaPatch", "T1", "T1_28M"),
        ),
        (
            "Royer subset of Preore C1 (mg/L, n=278 at 1h)",
            royer_metrics_df,
            ("P", "OLS", "X", "X_res", "AquaPatch", "T1", "T1_28M"),
        ),
    ]

    display_names = {
        "P": "P",
        "OLS": "OLS",
        "X": "X",
        "X_res": "X res",
        "AquaPatch": "AquaPatch",
        "T1": "T1 5M",
        "T1_28M": "T1 28M",
        "T2_28M": "T2 28M",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9), sharey=True)
    fig.patch.set_facecolor("#FFFFFF")

    color_h1 = "#FA500F"
    color_h6 = "#1F7A72"
    bar_w = 0.36

    for ax, (panel_title, mdf, model_keys) in zip(axes, panels, strict=True):
        p_h1 = mdf.loc[(mdf["model_id"] == "P") & (mdf["horizon_h"] == 1), "mae"]
        p_h6 = mdf.loc[(mdf["model_id"] == "P") & (mdf["horizon_h"] == 6), "mae"]
        base_h1 = float(p_h1.iloc[0]) if not p_h1.empty else np.nan
        base_h6 = float(p_h6.iloc[0]) if not p_h6.empty else np.nan

        vals_h1: list[float] = []
        vals_h6: list[float] = []
        labels: list[str] = []
        for mk in model_keys:
            r1 = mdf.loc[(mdf["model_id"] == mk) & (mdf["horizon_h"] == 1), "mae"]
            r6 = mdf.loc[(mdf["model_id"] == mk) & (mdf["horizon_h"] == 6), "mae"]
            v1 = (float(r1.iloc[0]) / base_h1) if (not r1.empty and base_h1 > 0) else np.nan
            v6 = (float(r6.iloc[0]) / base_h6) if (not r6.empty and base_h6 > 0) else np.nan
            vals_h1.append(v1)
            vals_h6.append(v6)
            labels.append(display_names.get(mk, mk))

        x = np.arange(len(model_keys))
        b1 = ax.bar(
            x - bar_w / 2,
            vals_h1,
            width=bar_w,
            color=color_h1,
            label="1h horizon",
            alpha=0.92,
            zorder=3,
        )
        b6 = ax.bar(
            x + bar_w / 2,
            vals_h6,
            width=bar_w,
            color=color_h6,
            label="6h horizon",
            alpha=0.92,
            zorder=3,
        )

        ax.axhline(
            1.0,
            color="#111111",
            linestyle="--",
            linewidth=1.0,
            zorder=2,
            label="Persistence baseline (1.0)",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
        ax.set_title(panel_title, fontsize=10, fontweight="bold", pad=8)
        ax.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.6, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Annotate bars exceeding 1.25 clearly above the bar top without clipping.
        for bar, raw_v in list(zip(b1, vals_h1, strict=True)) + list(zip(b6, vals_h6, strict=True)):
            if np.isfinite(raw_v) and raw_v > 1.25:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    raw_v + 0.025,
                    f"{raw_v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                    color="#222222",
                )

    axes[0].set_ylabel("Relative MAE (lower beats Persistence)")
    axes[0].set_ylim(0.0, 1.65)
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        bbox_to_anchor=(0.5, 0.99),
        fontsize=9,
    )
    fig.suptitle(
        "Cross dataset normalized MAE relative to Persistence at 1h and 6h horizons",
        fontsize=12.5,
        fontweight="bold",
        y=1.06,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return {"created": True, "path": str(out_path)}


def run_multi_dataset_eval(
    gifas_metrics_csv: Path = Path("results/metrics.csv"),
    preore_data: Path = Path("data/preore.parquet"),
    preore_preds: Path = Path("results/preore_predictions.parquet"),
    preore_config: Path = Path("configs/preore.yaml"),
    royer_data: Path = Path("data/royer.parquet"),
    royer_preds: Path = Path("results/royer_predictions.parquet"),
    royer_config: Path = Path("configs/royer.yaml"),
    out_results: Path = Path("results"),
    out_figures: Path = Path("reports/figures"),
) -> dict[str, Any]:
    out_results.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    preore_res = _evaluate_trout_dataset(
        dataset_id="preore",
        data_path=preore_data,
        preds_path=preore_preds,
        config_path=preore_config,
        out_metrics_csv=out_results / "preore_metrics.csv",
    )
    royer_res = _evaluate_trout_dataset(
        dataset_id="royer",
        data_path=royer_data,
        preds_path=royer_preds,
        config_path=royer_config,
        out_metrics_csv=out_results / "royer_metrics.csv",
    )

    preore_df = pd.read_parquet(preore_data)
    royer_df = pd.read_parquet(royer_data)
    overlap = _compute_overlap_proof(preore_df, royer_df)

    preore_preds_df = pd.read_parquet(preore_preds)
    royer_preds_df = pd.read_parquet(royer_preds)

    p05_preore = float(preore_res["thresholds"]["p05_dev_val"]["threshold"])
    p05_royer = float(royer_res["thresholds"]["p05_dev_val"]["threshold"])

    fig_preore = _plot_trout_forecast(
        df=preore_df,
        preds=preore_preds_df,
        out_path=out_figures / "preore_forecast.png",
        title="Preore trout raceway test window at 1 hour horizon (observed exit, inlet, and forecasts)",
        models_to_plot=[
            ("T1_28M", "T1 28M (inlet plus temp)", "#FA500F", "-"),
            ("AquaPatch", "AquaPatch dual branch", "#1F7A72", "--"),
            ("X_res", "XGBoost residual target", "#3B6FB6", "-."),
        ],
        threshold_mg_l=p05_preore,
        threshold_label=f"Dev val 5th percentile ({p05_preore:.2f} mg/L)",
        window_days=14,
    )
    fig_royer = _plot_trout_forecast(
        df=royer_df,
        preds=royer_preds_df,
        out_path=out_figures / "royer_forecast.png",
        title="Royer raceway 279h test window (strict Preore C1 subset) at 1 hour horizon",
        models_to_plot=[
            ("T1_28M", "T1 28M (inlet plus temp)", "#FA500F", "-"),
            ("OLS", "Direct OLS baseline", "#3B6FB6", "--"),
            ("P", "Persistence baseline", "#8E44AD", "-."),
        ],
        threshold_mg_l=p05_royer,
        threshold_label=f"Dev val 5th percentile ({p05_royer:.2f} mg/L)",
        window_days=None,
    )
    fig_cross = _plot_cross_dataset_mae(
        gifas_metrics_csv=gifas_metrics_csv,
        preore_metrics_df=pd.read_csv(out_results / "preore_metrics.csv"),
        royer_metrics_df=pd.read_csv(out_results / "royer_metrics.csv"),
        out_path=out_figures / "cross_dataset_mae.png",
    )

    # Compact GIFAS snapshot for cross site reference.
    gifas_df = pd.read_csv(gifas_metrics_csv)
    gifas_paired = gifas_df.loc[gifas_df["subset_name"] == SUBSET_PAIRED]
    gifas_best_h: dict[str, dict[str, Any]] = {}
    for h in sorted(gifas_paired["horizon_h"].unique().tolist()):
        h_rows = gifas_paired.loc[
            (gifas_paired["horizon_h"] == h) & (gifas_paired["mae"].notna())
        ].sort_values("mae")
        if not h_rows.empty:
            top = h_rows.iloc[0]
            p_row = h_rows.loc[h_rows["model_id"] == "P"]
            p_mae = float(p_row.iloc[0]["mae"]) if not p_row.empty else None
            gifas_best_h[str(int(h))] = {
                "model_id": str(top["model_id"]),
                "mae": float(top["mae"]),
                "persistence_mae": p_mae,
                "relative_gain_vs_persistence_pct": (100.0 * (p_mae - float(top["mae"])) / p_mae)
                if (p_mae and p_mae > 0)
                else None,
            }

    payload = _clean_json(
        {
            "evaluation_frozen": True,
            "bootstrap_config": {
                "n_resamples": DEFAULT_BOOTSTRAP_RESAMPLES,
                "seed": DEFAULT_BOOTSTRAP_SEED,
                "min_independent_blocks": MIN_INDEPENDENT_BLOCKS,
                "ci_level": 0.95,
            },
            "overlap_audit": overlap,
            "gifas_reference": {
                "oxygen_unit": "pct_sat",
                "best_model_by_horizon": gifas_best_h,
            },
            "preore": preore_res,
            "royer": royer_res,
            "figures": {
                "preore_forecast": fig_preore,
                "royer_forecast": fig_royer,
                "cross_dataset_mae": fig_cross,
            },
        }
    )

    out_json = out_results / "trout_comparison.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Preore and Royer trout raceway benchmarks."
    )
    parser.add_argument("--out-results", type=Path, default=Path("results"))
    parser.add_argument("--out-figures", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    res = run_multi_dataset_eval(out_results=args.out_results, out_figures=args.out_figures)
    print(
        f"Trout evaluation complete. Preore best 1h: {res['preore']['best_model_by_horizon']['1']['model_id']} "
        f"({res['preore']['best_model_by_horizon']['1']['mae']:.4f} mg/L). "
        f"Royer best 1h: {res['royer']['best_model_by_horizon']['1']['model_id']} "
        f"({res['royer']['best_model_by_horizon']['1']['mae']:.4f} mg/L). "
        f"Overlap verified: {res['overlap_audit']['royer_is_strict_subset_of_preore_c1']}."
    )


if __name__ == "__main__":
    main()
