"""Export Dual Track Fishstral evaluation outputs and figures for the web app."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import shutil
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.eval.metrics import (
    SUBSET_SENSOR_ALL,
    compute_missing_sonar_diagnostic,
    compute_paired_delta_mae,
    derive_low_oxygen_threshold,
    detect_low_oxygen_episodes,
    evaluate_early_warning,
    filter_valid_observations,
)
from src.eval.multi_dataset import build_boundaries_from_trout_config
from src.eval.splits import assign_split, split_boundaries_from_config, split_boundaries_to_dict
from src.safety.modbus_map import export_register_map_dict

GIFAS_MODELS_EXPORT: tuple[str, ...] = (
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

TROUT_MODELS_EXPORT: tuple[str, ...] = (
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

HIGHFREQ_COMPARISON_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("P", "T1_28M", "P_minus_T1_28M"),
    ("OLS", "T1_28M", "OLS_minus_T1_28M"),
    ("X_res", "T1_28M", "X_res_minus_T1_28M"),
    ("AquaPatch", "T1_28M", "AquaPatch_minus_T1_28M"),
    ("T0", "T1", "T0_minus_T1"),
    ("T0_28M", "T1_28M", "T0_28M_minus_T1_28M"),
    ("X", "X_res", "X_minus_X_res"),
    ("T1", "T1_28M", "T1_minus_T1_28M"),
)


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
    if pd.isna(obj) if not isinstance(obj, (str, bytes)) else False:
        return None
    return obj


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_clean_json(payload), f, indent=2)


def _reject_synthetic(df: pd.DataFrame, allow_synthetic: bool) -> None:
    if allow_synthetic:
        return
    if "is_synthetic" in df.columns and df["is_synthetic"].fillna(False).astype(bool).any():
        raise ValueError("Refusing to export synthetic fixture data into web public assets")


def _load_yaml(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _norm_horizon_h(value: Any) -> int | float:
    fval = float(value)
    rval = round(fval, 6)
    if abs(rval - round(rval)) < 1e-6:
        return int(round(rval))
    return rval


def _horizon_to_min(horizon_h: float | int) -> int:
    return int(round(float(horizon_h) * 60.0))


def _horizon_label(horizon_h: float | int, prefer_minutes: bool = False) -> str:
    mins = _horizon_to_min(horizon_h)
    if prefer_minutes or mins < 60 or mins % 60 != 0:
        return f"{mins} min"
    return f"{mins // 60} h"


def _collect_package_versions() -> dict[str, str]:
    pkgs = [
        "torch",
        "timestral",
        "xgboost",
        "ultralytics",
        "pandas",
        "pyarrow",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "opencv-python-headless",
        "pillow",
        "fastapi",
        "pytest",
        "huggingface_hub",
    ]
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _model_json_key(model_id: str) -> str:
    return model_id.replace("+", "_plus")


def _build_forecast_series_payload(
    data_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    primary_horizon_h: int | float | None,
    split_boundaries: dict[str, Any],
    early_warning_threshold: float | None,
    model_list: Sequence[str],
    quantile_models: Sequence[str] = ("T1", "T2", "T1_28M", "T2_28M"),
    prefer_minutes: bool = False,
) -> dict[str, Any]:
    """Build test split forecast series supporting both hourly and minute horizons."""
    p_df = data_df.copy()
    p_df["time_utc"] = pd.to_datetime(p_df["time_utc"], utc=True)

    pred = preds_df.copy()
    pred["origin_utc"] = pd.to_datetime(pred["origin_utc"], utc=True)
    pred["target_utc"] = pd.to_datetime(pred["target_utc"], utc=True)
    pred["horizon_h"] = pd.to_numeric(pred["horizon_h"], errors="raise").map(_norm_horizon_h)

    test_pred = pred.loc[pred["split"].astype(str) == "test"].copy()
    horizons = sorted(test_pred["horizon_h"].unique().tolist())
    norm_primary = _norm_horizon_h(primary_horizon_h) if primary_horizon_h is not None else None
    primary_h = norm_primary if norm_primary in horizons else (horizons[0] if horizons else None)

    unit_vals = p_df["oxygen_unit"].dropna().astype(str).unique().tolist()
    oxygen_unit = unit_vals[0] if unit_vals else ""

    p_lookup = p_df.drop_duplicates(subset=["time_utc"], keep="last").set_index("time_utc")
    present_models = [m for m in model_list if m in set(test_pred["model_id"].astype(str).unique())]
    active_q_models = [m for m in quantile_models if m in present_models]

    series_by_horizon: dict[str, list[dict[str, Any]]] = {}
    horizon_labels: dict[str, str] = {}
    horizons_min: list[int] = []
    for h in horizons:
        h_min = _horizon_to_min(h)
        horizons_min.append(h_min)
        h_key = str(h)
        horizon_labels[h_key] = _horizon_label(h, prefer_minutes=prefer_minutes)

        h_df = test_pred.loc[test_pred["horizon_h"] == h].copy()
        target_times = sorted(h_df["target_utc"].unique().tolist())
        by_model: dict[str, pd.DataFrame] = {}
        for m in present_models:
            m_sub = (
                h_df.loc[h_df["model_id"] == m]
                .drop_duplicates(subset=["target_utc"], keep="last")
                .set_index("target_utc")
            )
            if not m_sub.empty:
                by_model[m] = m_sub

        truth_map = (
            h_df.dropna(subset=["observed_oxygen"])
            .drop_duplicates(subset=["target_utc"], keep="last")
            .set_index("target_utc")["observed_oxygen"]
        )
        sonar_flag_map = h_df.drop_duplicates(subset=["target_utc"], keep="last").set_index(
            "target_utc"
        )["has_paired_sonar"]

        rows: list[dict[str, Any]] = []
        for ts in target_times:
            row: dict[str, Any] = {
                "time_utc": pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "horizon_h": h,
                "horizon_min": h_min,
                "actual_oxygen": truth_map.get(ts, None),
                "oxygen_observed": None,
                "school_depth_m": None,
                "depth_spread_m": None,
                "upper_share": None,
                "sonar_coverage": None,
                "inlet_oxygen_value": None,
                "inlet_temperature_c": None,
                "temperature_c": None,
                "has_paired_sonar": bool(sonar_flag_map.get(ts, False)),
            }
            if ts in p_lookup.index:
                pr = p_lookup.loc[ts]
                if row["actual_oxygen"] is None or pd.isna(row["actual_oxygen"]):
                    row["actual_oxygen"] = pr.get("oxygen_value", None)
                row["oxygen_observed"] = bool(pr.get("oxygen_observed", False))
                for col in (
                    "school_depth_m",
                    "depth_spread_m",
                    "upper_share",
                    "sonar_coverage",
                    "inlet_oxygen_value",
                    "inlet_temperature_c",
                    "temperature_c",
                ):
                    if col in pr.index:
                        row[col] = pr.get(col, None)

            for m in present_models:
                key = _model_json_key(m)
                row[key] = (
                    by_model[m].loc[ts, "point_estimate"]
                    if (m in by_model and ts in by_model[m].index)
                    else None
                )

            for q_model in active_q_models:
                q_key = _model_json_key(q_model)
                if q_model in by_model and ts in by_model[q_model].index:
                    m_row = by_model[q_model].loc[ts]
                    for q_col in ("q05", "q10", "q25", "q50", "q75", "q90", "q95"):
                        row[f"{q_key}_{q_col}"] = m_row.get(q_col, None)
                else:
                    for q_col in ("q05", "q10", "q25", "q50", "q75", "q90", "q95"):
                        row[f"{q_key}_{q_col}"] = None

            rows.append(row)
        series_by_horizon[h_key] = rows

    primary_series = series_by_horizon.get(str(primary_h), []) if primary_h is not None else []
    return {
        "oxygen_unit": oxygen_unit,
        "primary_horizon_h": primary_h,
        "primary_horizon_min": _horizon_to_min(primary_h) if primary_h is not None else None,
        "horizons": horizons,
        "horizons_min": horizons_min,
        "horizon_labels": horizon_labels,
        "models": present_models,
        "split_boundaries": split_boundaries,
        "early_warning_threshold": early_warning_threshold,
        "series": primary_series,
        "series_by_horizon": series_by_horizon,
    }


def _build_audit_payload(
    data_df: pd.DataFrame,
    boundaries: Any,
    low_o2_threshold_info: dict[str, Any] | None,
    missing_diag: dict[str, Any] | None = None,
    cadence_minutes: int = 60,
) -> dict[str, Any]:
    work = data_df.copy()
    work["time_utc"] = pd.to_datetime(work["time_utc"], utc=True)
    work = work.sort_values("time_utc")

    split_labels = assign_split(work, boundaries, time_col="time_utc")
    obs_df = filter_valid_observations(work)
    o2 = pd.to_numeric(obs_df["oxygen_value"], errors="coerce").dropna()
    sonar_present = pd.to_numeric(work["school_depth_m"], errors="coerce").notna()
    both_present = (
        work["oxygen_observed"].fillna(False).astype(bool)
        & pd.to_numeric(work["oxygen_value"], errors="coerce").notna()
        & sonar_present
    )

    diffs_h = obs_df["time_utc"].sort_values().diff().dt.total_seconds().dropna() / 3600.0
    longest_gap_h = float(diffs_h.max()) if not diffs_h.empty else None
    median_step_h = float(diffs_h.median()) if not diffs_h.empty else None
    median_step_min = float(median_step_h * 60.0) if median_step_h is not None else None

    threshold = (low_o2_threshold_info or {}).get("threshold")
    max_gap_h = max(2.0 * (cadence_minutes / 60.0), 0.25) if cadence_minutes < 60 else 2.0
    episodes = (
        detect_low_oxygen_episodes(obs_df, threshold=float(threshold), max_gap_hours=max_gap_h)
        if threshold is not None
        else []
    )

    if missing_diag is None:
        missing_diag = compute_missing_sonar_diagnostic(work, low_oxygen_threshold=threshold)

    unit_vals = work["oxygen_unit"].dropna().astype(str).unique().tolist()
    sites = (
        work["site_id"].dropna().astype(str).unique().tolist() if "site_id" in work.columns else []
    )
    cages = (
        work["cage_id"].dropna().astype(str).unique().tolist() if "cage_id" in work.columns else []
    )
    probes = (
        work["probe_id"].dropna().astype(str).unique().tolist()
        if "probe_id" in work.columns
        else []
    )
    depths = (
        sorted(pd.to_numeric(work["probe_depth_m"], errors="coerce").dropna().unique().tolist())
        if "probe_depth_m" in work.columns
        else []
    )

    flag_counts: dict[str, int] = {}
    if "quality_flags" in work.columns:
        for val in work["quality_flags"].fillna("none").astype(str):
            flag_counts[val] = flag_counts.get(val, 0) + 1

    step_diffs = o2.diff().dropna()
    mad_sigma = (
        float(np.median(np.abs(step_diffs - np.median(step_diffs))) * 1.4826)
        if not step_diffs.empty
        else None
    )

    return {
        "sites": sites,
        "cages": cages,
        "probes": probes,
        "probe_depths_m": depths,
        "oxygen_unit": unit_vals[0] if unit_vals else "",
        "cadence_minutes": int(cadence_minutes),
        "start_utc": work["time_utc"].min(),
        "end_utc": work["time_utc"].max(),
        "total_rows": int(len(work)),
        "observed_oxygen_hours": int(len(obs_df)),
        "observed_oxygen_rows": int(len(obs_df)),
        "sonar_present_hours": int(sonar_present.sum()),
        "paired_oxygen_and_sonar_hours": int(both_present.sum()),
        "median_step_hours": median_step_h,
        "median_step_minutes": median_step_min,
        "longest_oxygen_gap_hours": longest_gap_h,
        "step_diff_mad_sigma": mad_sigma,
        "oxygen_min": float(o2.min()) if not o2.empty else None,
        "oxygen_max": float(o2.max()) if not o2.empty else None,
        "oxygen_mean": float(o2.mean()) if not o2.empty else None,
        "oxygen_median": float(o2.median()) if not o2.empty else None,
        "split_row_counts": {
            "dev": int((split_labels == "dev").sum()),
            "val": int((split_labels == "val").sum()),
            "test": int((split_labels == "test").sum()),
        },
        "split_boundaries": split_boundaries_to_dict(boundaries),
        "low_oxygen_threshold": low_o2_threshold_info,
        "all_split_episode_count": len(episodes),
        "missing_sonar_diagnostic": missing_diag,
        "quality_flags_counts": flag_counts,
    }


def _check_embargo(preds_df: pd.DataFrame, boundaries: Any) -> dict[str, Any]:
    pred = preds_df.copy()
    pred["origin_utc"] = pd.to_datetime(pred["origin_utc"], utc=True)
    pred["target_utc"] = pd.to_datetime(pred["target_utc"], utc=True)
    val_start = pd.Timestamp(boundaries.val_start_utc)
    test_start = pd.Timestamp(boundaries.test_start_utc)
    dev_cross = int(((pred["split"] == "dev") & (pred["target_utc"] >= val_start)).sum())
    val_cross = int(((pred["split"] == "val") & (pred["target_utc"] >= test_start)).sum())
    test_before = int(((pred["split"] == "test") & (pred["origin_utc"] < test_start)).sum())
    return {
        "dev_into_val": dev_cross,
        "val_into_test": val_cross,
        "test_origin_before_start": test_before,
        "passed": (dev_cross == 0 and val_cross == 0 and test_before == 0),
    }


def _build_highfreq_bundle(
    ds_id: str,
    data_path: Path,
    preds_path: Path,
    metrics_csv_path: Path,
    config_path: Path,
    exported_utc: str,
    headline: str,
    caveats: list[str],
    cadence_min: int,
    primary_horizon_min: int,
    overlap_note: str | None,
    independent_site: bool,
    copied_figures: list[str],
    allow_synthetic: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build summary, metrics, forecast_series, audit, and dataset index entry for high frequency datasets."""
    df = pd.read_parquet(data_path)
    _reject_synthetic(df, allow_synthetic=allow_synthetic)
    preds = pd.read_parquet(preds_path)
    cfg = _load_yaml(config_path)
    bounds = build_boundaries_from_trout_config(df, cfg)
    split_dict = split_boundaries_to_dict(bounds)

    metrics_df = pd.read_csv(metrics_csv_path) if metrics_csv_path.exists() else pd.DataFrame()
    if not metrics_df.empty:
        metrics_df["horizon_h"] = pd.to_numeric(metrics_df["horizon_h"], errors="coerce").map(
            _norm_horizon_h
        )
        if "horizon_min" not in metrics_df.columns:
            metrics_df["horizon_min"] = metrics_df["horizon_h"].map(_horizon_to_min)
        metrics_records = metrics_df.to_dict(orient="records")
    else:
        metrics_records = []

    preds_norm = preds.copy()
    preds_norm["horizon_h"] = pd.to_numeric(preds_norm["horizon_h"], errors="raise").map(
        _norm_horizon_h
    )
    horizons = sorted(preds_norm["horizon_h"].unique().tolist())
    horizons_min = [_horizon_to_min(h) for h in horizons]
    primary_h = _norm_horizon_h(primary_horizon_min / 60.0)
    if primary_h not in horizons and horizons:
        primary_h = horizons[0]

    split_series = assign_split(df, bounds, time_col="time_utc")
    p10_info = derive_low_oxygen_threshold(
        df, split_series=split_series, quantile=0.10, source_splits=("dev", "val")
    )
    p05_info = derive_low_oxygen_threshold(
        df, split_series=split_series, quantile=0.05, source_splits=("dev", "val")
    )
    cadence_h = cadence_min / 60.0
    max_gap_h = max(2.0 * cadence_h, 0.25)

    ew_all: dict[str, Any] = {}
    thr_specs: list[tuple[str, float, str]] = []
    if p10_info.get("threshold") is not None:
        thr_specs.append(
            ("dev_val_p10", float(p10_info["threshold"]), "dev plus val 10th percentile")
        )
    if ds_id == "preore_20min":
        thr_specs.append(("operational_8_5", 8.5, "Fixed operational watch level"))
    thr_specs.append(("welfare_7_0", 7.0, "Fixed trout welfare reference"))

    for key, thr_val, thr_label in thr_specs:
        by_h: dict[str, Any] = {}
        for h in horizons:
            h_min = _horizon_to_min(h)
            by_h[f"m{h_min}"] = evaluate_early_warning(
                preds_df=preds_norm,
                threshold=thr_val,
                split="test",
                horizon_h=h,
                subset_name=SUBSET_SENSOR_ALL,
                max_gap_hours=max_gap_h,
                cadence_hours=cadence_h,
            )
        ew_all[key] = {
            "label": thr_label,
            "threshold": thr_val,
            "horizons": by_h,
        }

    primary_ew_key = "dev_val_p10" if "dev_val_p10" in ew_all else "welfare_7_0"
    primary_ew_h = ((ew_all.get(primary_ew_key) or {}).get("horizons") or {}).get(
        f"m{primary_horizon_min}", {}
    )

    comparisons: list[dict[str, Any]] = []
    present_models = set(preds_norm["model_id"].astype(str).unique())
    eval_horizons: list[int | float | None] = list(horizons) + [None]
    for h in eval_horizons:
        for model_a, model_b, label in HIGHFREQ_COMPARISON_PAIRS:
            if {model_a, model_b}.issubset(present_models):
                comp = compute_paired_delta_mae(
                    preds_df=preds_norm,
                    model_a=model_a,
                    model_b=model_b,
                    split="test",
                    subset_name=SUBSET_SENSOR_ALL,
                    horizon_h=h,
                    n_resamples=2000,
                    seed=42,
                    min_independent_blocks=8,
                    label=label,
                )
                comp["horizon_min"] = _horizon_to_min(h) if h is not None else None
                comparisons.append(comp)

    best_by_h: dict[str, dict[str, Any]] = {}
    if not metrics_df.empty:
        for h in horizons:
            sub = (
                metrics_df.loc[metrics_df["horizon_h"] == h]
                .dropna(subset=["mae"])
                .sort_values("mae")
            )
            if not sub.empty:
                top = sub.iloc[0]
                best_by_h[str(_horizon_to_min(h))] = {
                    "model_id": str(top["model_id"]),
                    "mae": float(top["mae"]),
                }

    best_primary = (best_by_h.get(str(primary_horizon_min)) or {}).get("model_id")
    best_1h = (best_by_h.get("60") or {}).get("model_id") or best_primary
    primary_decision = next(
        (
            c
            for c in comparisons
            if c.get("comparison") == "P_minus_T1_28M"
            and c.get("horizon_min") == primary_horizon_min
        ),
        {},
    )

    embargo_check = _check_embargo(preds_norm, bounds)
    models_eval = [m for m in TROUT_MODELS_EXPORT if m in present_models]
    source_doi = (cfg.get("dataset") or {}).get("source_doi")
    obs_rows = int(filter_valid_observations(df).shape[0])

    summary = {
        "dataset_id": ds_id,
        "track": "track_1",
        "cadence_minutes": int(cadence_min),
        "cadence_label": f"{cadence_min} min",
        "exported_utc": exported_utc,
        "oxygen_unit": "mg/L",
        "primary_horizon_h": primary_h,
        "primary_horizon_min": int(primary_horizon_min),
        "horizons": horizons,
        "horizons_min": horizons_min,
        "horizon_labels": {str(h): _horizon_label(h, prefer_minutes=True) for h in horizons},
        "models_evaluated": models_eval,
        "primary_decision": primary_decision,
        "best_model_primary_horizon": best_primary,
        "best_model_1h": best_1h,
        "best_model_by_horizon_min": best_by_h,
        "split_boundaries": split_dict,
        "embargo_check": embargo_check,
        "low_oxygen_threshold": p10_info,
        "p05_threshold": p05_info,
        "early_warning_episode_count": primary_ew_h.get("episode_count"),
        "early_warning_scarcity": primary_ew_h.get("episode_scarcity"),
        "paired_oxygen_and_sonar_hours": 0,
        "observed_oxygen_hours": round(obs_rows * cadence_h, 2),
        "observed_oxygen_rows": obs_rows,
        "independent_site": independent_site,
        "overlap_note": overlap_note,
        "headline": headline,
        "caveats": caveats,
        "figures": copied_figures,
    }

    metrics_payload = {
        "oxygen_unit": "mg/L",
        "cadence_minutes": int(cadence_min),
        "horizons": horizons,
        "horizons_min": horizons_min,
        "horizon_labels": summary["horizon_labels"],
        "metrics": metrics_records,
        "weekly_metrics": [],
        "comparisons": comparisons,
        "early_warning": primary_ew_h,
        "early_warning_all_thresholds": ew_all,
    }

    series_payload = _build_forecast_series_payload(
        data_df=df,
        preds_df=preds_norm,
        primary_horizon_h=primary_h,
        split_boundaries=split_dict,
        early_warning_threshold=p10_info.get("threshold"),
        model_list=TROUT_MODELS_EXPORT,
        quantile_models=("T1", "T1_28M"),
        prefer_minutes=True,
    )

    audit_payload = _build_audit_payload(
        data_df=df,
        boundaries=bounds,
        low_o2_threshold_info=p10_info,
        missing_diag=None,
        cadence_minutes=cadence_min,
    )

    label_map = {
        "preore_20min": "Preore Raceway 20 min (Trout)",
        "iot_5min": "Oman IoT Pond 5 min (Tilapia)",
    }
    index_entry = {
        "id": ds_id,
        "label": label_map.get(ds_id, ds_id),
        "track": "track_1",
        "cadence_label": f"{cadence_min} min",
        "cadence_minutes": int(cadence_min),
        "water_type": "freshwater_raceway" if ds_id == "preore_20min" else "freshwater_pond_iot",
        "oxygen_unit": "mg/L",
        "source_doi": source_doi,
        "primary_horizon_h": primary_h,
        "primary_horizon_min": int(primary_horizon_min),
        "best_model_1h": best_1h,
        "best_model_primary": best_primary,
        "n_models": len(models_eval),
        "observed_oxygen_hours": summary["observed_oxygen_hours"],
        "observed_oxygen_rows": obs_rows,
        "has_sonar_behavior": False,
        "independent_site": independent_site,
        "overlap_note": overlap_note,
        "headline": headline,
        "caveats": caveats,
        "paths": {
            "summary": f"data/{ds_id}/summary.json",
            "metrics": f"data/{ds_id}/metrics.json",
            "forecast_series": f"data/{ds_id}/forecast_series.json",
            "audit": f"data/{ds_id}/audit.json",
        },
    }
    return summary, metrics_payload, series_payload, audit_payload, index_entry


def _build_vision_payload(results_dir: Path) -> dict[str, Any]:
    vision_path = results_dir / "vision_summary.json"
    if not vision_path.exists():
        return {"status": "not_available", "message": "Vision benchmark summary not yet generated."}
    payload = _load_json(vision_path)
    activity_path = results_dir / "vision_activity.csv"
    if activity_path.exists():
        act_df = pd.read_csv(activity_path)
        payload["activity_rows"] = int(len(act_df))
        payload["activity_preview"] = act_df.head(120).to_dict(orient="records")
    return payload


def _build_aeration_replay_payload(results_dir: Path, exported_utc: str) -> dict[str, Any]:
    replay_path = results_dir / "aeration_replay.json"
    if not replay_path.exists():
        raise FileNotFoundError(f"Missing required aeration replay file: {replay_path}")
    payload = _load_json(replay_path)
    if payload.get("is_offline_replay") is not True:
        raise ValueError("aeration_replay.json must declare is_offline_replay: true")
    payload["exported_utc"] = exported_utc
    return payload


def _build_timestral_ops_payload(results_dir: Path, exported_utc: str) -> dict[str, Any]:
    """Bundle all three verified timestral-ops benchmark summaries into a single JSON payload."""
    event_classifier = _load_json(results_dir / "event_classifier_summary.json")
    feeding_timestral = _load_json(results_dir / "feeding_timestral_summary.json")
    imputation = _load_json(results_dir / "imputation_summary.json")

    if imputation and imputation.get("strictly_retrospective_offline_only") is not True:
        raise ValueError(
            "imputation_summary.json must declare strictly_retrospective_offline_only: true"
        )

    return {
        "exported_utc": exported_utc,
        "package": {
            "name": "timestral-ops",
            "version": "0.2.1",
            "commit": "ea3727b1d693e161ba740e7473d1f3f25bc2f7ae",
            "license": "Apache 2.0",
        },
        "event_classifier": event_classifier,
        "feeding_timestral": feeding_timestral,
        "imputation": imputation,
    }


def _build_conformal_trigger_payload(results_dir: Path, exported_utc: str) -> dict[str, Any]:
    """Build compact conformal CQR calibration and offline Pareto trigger bundle."""
    summary_path = results_dir / "conformal_trigger_summary.json"
    if not summary_path.exists():
        return {
            "status": "not_available",
            "message": "Conformal trigger summary not yet generated.",
        }
    raw = _load_json(summary_path)
    if raw.get("is_offline_replay") is not True:
        raise ValueError("conformal_trigger_summary.json must declare is_offline_replay: true")

    pareto_raw = raw.get("pareto") or {}
    compact_thresholds: dict[str, Any] = {}
    for thr_key, thr_val in (pareto_raw.get("thresholds") or {}).items():
        if not isinstance(thr_val, dict):
            continue
        compact_fams: dict[str, Any] = {}
        for fam_key, fam_val in (thr_val.get("conformal_families") or {}).items():
            if not isinstance(fam_val, dict):
                continue
            compact_fams[fam_key] = {k: v for k, v in fam_val.items() if k != "fine_curve_compact"}
        compact_thresholds[thr_key] = {
            **thr_val,
            "conformal_families": compact_fams,
        }

    pareto_csv_path = results_dir / "conformal_pareto.csv"
    pareto_rows: list[dict[str, Any]] = []
    if pareto_csv_path.exists():
        p_df = pd.read_csv(pareto_csv_path)
        pareto_rows = p_df.to_dict(orient="records")

    payload = dict(raw)
    payload["pareto"] = {
        **pareto_raw,
        "thresholds": compact_thresholds,
    }
    payload["pareto_rows"] = pareto_rows
    payload["pareto_row_count"] = len(pareto_rows)
    payload["exported_utc"] = exported_utc
    return payload


def _build_safety_supervisor_payload(results_dir: Path, exported_utc: str) -> dict[str, Any]:
    """Bundle EXP-014 safety supervisor summary, incident rows, and EXP-013 ops ablation."""
    summary_path = results_dir / "safety_supervisor_summary.json"
    if not summary_path.exists():
        return {
            "status": "not_available",
            "message": "Safety supervisor summary not yet generated.",
        }
    summary = _load_json(summary_path)
    if summary.get("is_offline_replay") is not True:
        raise ValueError("safety_supervisor_summary.json must declare is_offline_replay: true")

    incidents_path = results_dir / "safety_incidents.csv"
    incidents: list[dict[str, Any]] = []
    if incidents_path.exists():
        incidents = pd.read_csv(incidents_path).to_dict(orient="records")

    ablation_path = results_dir / "iot_ops_ablation_summary.json"
    ablation = _load_json(ablation_path)
    ablation_block = ablation.get("ablation") or {}
    for flag in ("is_synthetic", "oxygen_reconstructed"):
        if ablation_block.get(flag) is not False:
            raise ValueError(f"iot_ops_ablation_summary.json must declare {flag}: false")

    plc_path = results_dir / "plc_interlock_verification.json"
    plc_verification = _load_json(plc_path)
    if plc_verification and plc_verification.get("is_offline_hardware_emulation") is not True:
        raise ValueError(
            "plc_interlock_verification.json must declare is_offline_hardware_emulation: true"
        )

    return {
        "status": "ok",
        "experiment": "EXP-014",
        "companion_experiment": "EXP-013",
        "plc_experiment": "EXP-015",
        "is_offline_replay": True,
        "is_offline_hardware_emulation": bool(
            plc_verification.get("is_offline_hardware_emulation", False)
        ),
        "is_synthetic": False,
        "oxygen_reconstructed": False,
        "exported_utc": exported_utc,
        "summary": summary,
        "incidents": incidents,
        "incident_count": len(incidents),
        "iot_ops_ablation": ablation,
        "plc_interlock_verification": plc_verification or None,
        "modbus_map": export_register_map_dict(),
        "production_readiness_gaps": summary.get("production_readiness_gaps") or [],
    }


def _build_virtual_probe_payload(results_dir: Path, exported_utc: str) -> dict[str, Any]:
    """Bundle EXP-016 virtual third probe summary, 20/20 PLC verification, and Modbus map."""
    vp_path = results_dir / "virtual_probe_summary.json"
    if not vp_path.exists():
        return {
            "status": "not_available",
            "message": "Virtual probe summary not yet generated.",
        }
    vp = _load_json(vp_path)
    if vp.get("is_offline_replay") is not True:
        raise ValueError("virtual_probe_summary.json must declare is_offline_replay: true")
    if vp.get("is_injected_drift_eval") is not True:
        raise ValueError("virtual_probe_summary.json must declare is_injected_drift_eval: true")

    plc = _load_json(results_dir / "plc_interlock_verification.json")
    if plc and plc.get("is_offline_hardware_emulation") is not True:
        raise ValueError(
            "plc_interlock_verification.json must declare is_offline_hardware_emulation: true"
        )

    payload = dict(vp)
    payload["status"] = "ok"
    payload["exported_utc"] = exported_utc
    payload["plc_interlock_verification"] = plc or None
    payload["modbus_map"] = export_register_map_dict()
    return payload


def _build_mpc_benchmark_payload(results_dir: Path, exported_utc: str) -> dict[str, Any]:
    """Bundle EXP-017 closed loop PID vs Fishstral Conformal MPC simulation summary."""
    mpc_path = results_dir / "mpc_benchmark_summary.json"
    if not mpc_path.exists():
        return {
            "status": "not_available",
            "message": "MPC benchmark summary not yet generated.",
        }
    mpc = _load_json(mpc_path)
    if mpc.get("is_closed_loop_control_simulation") is not True:
        raise ValueError(
            "mpc_benchmark_summary.json must declare is_closed_loop_control_simulation: true"
        )
    payload = dict(mpc)
    payload["status"] = "ok"
    payload["exported_utc"] = exported_utc
    return payload


def _build_external_validation_payload(results_dir: Path, exported_utc: str) -> dict[str, Any]:
    """Bundle EXP-018 free public external dataset validation and forensic audit summary."""
    ext_path = results_dir / "external_validation_summary.json"
    if not ext_path.exists():
        return {
            "status": "not_available",
            "message": "External validation summary not yet generated.",
        }
    ext = _load_json(ext_path)
    if ext.get("parquet_synthetic_rows", 0) != 0:
        raise ValueError("external_validation_summary.json must have parquet_synthetic_rows == 0")
    payload = dict(ext)
    payload["status"] = "ok"
    payload["exported_utc"] = exported_utc
    return payload


def _build_yolo_v2_payload(results_dir: Path, exported_utc: str) -> dict[str, Any]:
    """Build multi source YOLOv8n v2 benchmark and zero leakage audit bundle."""
    summary_path = results_dir / "yolo_v2_summary.json"
    if not summary_path.exists():
        return {
            "status": "not_available",
            "message": "YOLOv8n v2 summary not yet generated.",
        }
    payload = _load_json(summary_path)
    payload["exported_utc"] = exported_utc
    return payload


def _build_track2_camera_payload(results_dir: Path, exported_utc: str) -> dict[str, Any]:
    feeding_summary = _load_json(results_dir / "feeding_summary.json")
    anomaly_summary = _load_json(results_dir / "anomaly_summary.json")
    vision_summary = _build_vision_payload(results_dir)

    if anomaly_summary and anomaly_summary.get("is_offline_fault_injection") is not True:
        raise ValueError("anomaly_summary.json must declare is_offline_fault_injection: true")

    feeding_windows_path = results_dir / "feeding_windows.csv"
    feeding_timeline: list[dict[str, Any]] = []
    feeding_split_counts: dict[str, int] = {}
    if feeding_windows_path.exists():
        fw_df = pd.read_csv(feeding_windows_path)
        feeding_split_counts = {
            str(k): int(v) for k, v in fw_df["split"].value_counts().to_dict().items()
        }
        keep_cols = [
            c
            for c in (
                "clip_id",
                "label",
                "second_idx",
                "window_start_s",
                "window_end_s",
                "split",
                "is_excluded_intro",
                "flow_mean",
                "diff_mean",
                "diff_p95",
                "grid_motion_entropy",
                "splash_energy",
            )
            if c in fw_df.columns
        ]
        feeding_timeline = fw_df[keep_cols].to_dict(orient="records")

    continuous_tracks_path = results_dir / "continuous_tracks.csv"
    continuous_timeline: list[dict[str, Any]] = []
    if continuous_tracks_path.exists():
        ct_df = pd.read_csv(continuous_tracks_path)
        continuous_timeline = ct_df.to_dict(orient="records")

    return {
        "exported_utc": exported_utc,
        "pairing_status": "strictly_standalone_unpaired_with_water_logs",
        "headline": "Dual Track camera intelligence covers feeding cessation, continuous occlusion tracking, and cross camera detector gains strictly separate from water probes.",
        "pillar_a_feeding": {
            "summary": feeding_summary,
            "window_count": len(feeding_timeline),
            "split_counts": feeding_split_counts,
            "timeline": feeding_timeline,
            "caveat": "All four UFFIA demo clips share the same fixed overhead indoor tank within 7 minutes on June 24, 2022. Results are a same tank temporal upper bound requiring cross tank validation.",
        },
        "pillar_b_continuous_anomaly": {
            "is_offline_fault_injection": bool(
                anomaly_summary.get("is_offline_fault_injection", False)
            ),
            "summary": anomaly_summary,
            "timeline_rows": len(continuous_timeline),
            "timeline": continuous_timeline,
            "caveat": "The 20 second normal baseline produced 11 of 20 raw MAD false alarms (55.0 percent) versus 0 of 20 IsolationForest alone and 2 of 20 at 3 second persistence. Fault injection results are offline mathematical checks, not field hypoxia events.",
        },
        "pillar_c_cross_camera_vision": {
            "summary": vision_summary,
            "caveat": "BoostCompTrack lacks persistent cross frame ground truth track IDs, so IDF1 is omitted as null. Legacy pixtral-large-24-11 is retired and live API calls remain not_run_missing_api_key.",
        },
    }


def _build_provenance_payload(
    manifest_paths: dict[str, Path],
    config: dict[str, Any],
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    counts: dict[str, int] = {}
    combined: list[dict[str, Any]] = []

    for group_name, m_path in manifest_paths.items():
        rows: list[dict[str, Any]] = []
        if m_path.exists():
            df = pd.read_csv(m_path)
            records = df.to_dict(orient="records")
            for rec in records:
                rec["manifest_group"] = group_name
                rows.append(rec)
        groups[group_name] = rows
        counts[group_name] = len(rows)
        combined.extend(rows)

    model_cfg = config.get("timestral") or config.get("model") or {}
    model_28m_cfg = config.get("timestral_28m") or {}
    bench_cfg = config.get("benchmark") or {}
    return {
        "exported_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest_groups": list(manifest_paths.keys()),
        "manifest_group_counts": counts,
        "data_manifest_count": counts.get("gifas", 0),
        "data_manifest": groups.get("gifas", []),
        "trout_manifest_count": counts.get("trout", 0),
        "trout_manifest": groups.get("trout", []),
        "vision_manifest_count": counts.get("vision", 0),
        "vision_manifest": groups.get("vision", []),
        "vision_expanded_manifest_count": counts.get("vision_expanded", 0),
        "vision_expanded_manifest": groups.get("vision_expanded", []),
        "highfreq_manifest_count": counts.get("highfreq", 0),
        "highfreq_manifest": groups.get("highfreq", []),
        "feeding_manifest_count": counts.get("feeding", 0),
        "feeding_manifest": groups.get("feeding", []),
        "continuous_video_manifest_count": counts.get("continuous_video", 0),
        "continuous_video_manifest": groups.get("continuous_video", []),
        "iot_raw_ops_manifest_count": counts.get("iot_raw_ops", 0),
        "iot_raw_ops_manifest": groups.get("iot_raw_ops", []),
        "external_validation_manifest_count": counts.get("external_validation", 0),
        "external_validation_manifest": groups.get("external_validation", []),
        "all_manifest_entries": combined,
        "total_manifest_entries": len(combined),
        "benchmark_config": {
            "model_repo": model_cfg.get("model_repo") or config.get("model_repo"),
            "model_revision_sha": model_cfg.get("revision") or config.get("revision_sha"),
            "model_28m_repo": model_28m_cfg.get("model_repo"),
            "model_28m_revision_sha": model_28m_cfg.get("revision"),
            "device": model_cfg.get("device") or config.get("device"),
            "context_window": model_cfg.get("context_window") or config.get("context_window"),
            "horizons": bench_cfg.get("horizons_h") or config.get("horizons"),
            "splits": bench_cfg.get("split_fractions") or config.get("splits"),
            "seeds": bench_cfg.get("seed") or config.get("seeds") or config.get("seed"),
            "bootstrap_resamples": bench_cfg.get("bootstrap_resamples"),
            "early_warning_quantile": bench_cfg.get("early_warning_quantile"),
        },
        "package_versions": _collect_package_versions(),
    }


def _build_pilot_protocol_payload(exported_utc: str) -> dict[str, Any]:
    return {
        "title": "Dual Track French Rainbow Trout Raceway Passive Pilot Protocol",
        "architecture": "dual_track",
        "exported_utc": exported_utc,
        "mode": "passive_shadow_only",
        "target_species": "Oncorhynchus mykiss (rainbow trout)",
        "minimum_duration_days": 90,
        "target_paired_hours": 2000,
        "target_independent_blocks": 30,
        "target_low_oxygen_excursions": 15,
        "cadence": {
            "raw_sensor_minutes": 1,
            "aligned_model_bin_minutes": 5,
            "video_continuous_fps": 5,
            "video_event_burst_fps": 25,
            "primary_horizon_minutes": 30,
            "continuity_horizon_minutes": 60,
        },
        "tracks": {
            "track_1": "Sensor first short horizon oxygen control using industrial optical DO probes, inlet hydraulics, flow, feeding timestamps, and actuator logs at 1 to 5 minute NTP synced UTC cadence.",
            "track_2": "School level camera intelligence using calibrated overhead feeding and angled raceway cameras, multi day baseline anomaly models, persistence filtering, and cross tank feeding evaluation.",
        },
        "phases": [
            {
                "id": "phase_1",
                "name": "Track 1 sensor instrumentation and clock sync",
                "items": [
                    "Select two adjacent hydraulically comparable concrete raceways (monitored unit plus shadow control).",
                    "Install industrial optical dissolved oxygen probes at outlet weir and inlet mixing zone (mg/L and pct_sat, 1 min raw, 5 min aligned, MAD sigma under 0.20 mg/L).",
                    "Co locate temperature probes, intake flow meter (L/s), feeder dry contact timestamps, and aerator or LOX valve relay taps.",
                    "Pin edge gateway and all cameras to NTP UTC with drift under 1 second over 7 days and zero write access to existing farm PLCs.",
                ],
            },
            {
                "id": "phase_2",
                "name": "Track 2 camera setup, calibration, and lighting",
                "items": [
                    "Mount overhead feeding camera (Pillar A), overhead inlet or outlet camera (Pillar B), and angled raceway wall camera (Pillar B and C).",
                    "Capture rigid floating checkerboard at 9 water level positions per camera to derive planar homography (RMS error under 0.03 m).",
                    "Deploy diffused 850 nm near IR illuminators and circular polarizing filters to keep day versus night missingness gap under 10 percentage points.",
                    "Annotate 150 to 250 local raceway frames across lighting and turbidity regimes and apply automated luma and Laplacian sharpness QC gates.",
                ],
            },
            {
                "id": "phase_3",
                "name": "Track 2 continuous anomaly and cross tank feeding pipeline",
                "items": [
                    "Run fine tuned YOLOv8n plus two stage ByteTrack continuously at 5 fps with dense held out days to compute real IDF1.",
                    "Replace short 20 second baselines with rolling multi day baselines (minimum 72 hours) stratified by light regime and feeder state.",
                    "Pair IsolationForest with a 3 to 10 second consecutive persistence filter and add a dedicated one sided 30 to 60 second rolling mean lethargy detector.",
                    "Evaluate feeding appetite and cessation strictly across separate raceways and lighting days rather than same clip temporal splits.",
                ],
            },
            {
                "id": "phase_4",
                "name": "Pre registered causal evaluations and replay gates",
                "items": [
                    "Freeze chronological 60 / 20 / 20 split boundaries with strict zero crossing target embargo prior to test evaluation.",
                    "Evaluate Track 1 horizons (15, 30, 60, 180 min) and test Track 2 covariate value (T1 versus T2) via moving block bootstrap (2,000 resamples, seed 42, minimum 8 independent blocks).",
                    "Score offline proactive aeration replay policies (q10, q25, median) OR latched with reactive hardware probes, separating abrupt operational shocks below 7.0 mg/L.",
                    "Collect at least 90 continuous summer days targeting 2,000 paired hours and 15 natural excursions below 7.5 mg/L with zero induced hypoxia.",
                ],
            },
            {
                "id": "phase_5",
                "name": "Safety isolation and governance",
                "items": [
                    "Keep certified farm oxygen probes and hardware backup alarms solely authoritative throughout the passive pilot.",
                    "Allow zero automated PLC, LOX valve, aerator, or feeder actuation from pilot forecasts.",
                    "Route engineering watchdog alerts separately from operator alarm channels and retain full SHA256 manifests.",
                ],
            },
        ],
        "readiness_gates": [
            {
                "id": "G1",
                "track": "governance",
                "requirement": "Passive read only tap verified with zero PLC write path",
                "artifact": "Electrical schematic and farm sign off",
            },
            {
                "id": "G2",
                "track": "track_1",
                "requirement": "NTP UTC drift under 1 second across gateway and cameras",
                "artifact": "7 day edge clock audit log",
            },
            {
                "id": "G3",
                "track": "track_1",
                "requirement": "Optical DO probe MAD sigma under 0.20 mg/L and inlet/outlet co aligned",
                "artifact": "Weekly calibration JSON and QC report",
            },
            {
                "id": "G4",
                "track": "track_1",
                "requirement": "Feeder, flow (L/s), and aerator or LOX state logs verified",
                "artifact": "Event correlation audit against DO drops",
            },
            {
                "id": "G5",
                "track": "track_2",
                "requirement": "Checkerboard homography RMS error under 0.03 m on all cameras",
                "artifact": "Per camera calibration report",
            },
            {
                "id": "G6",
                "track": "track_2",
                "requirement": "Night IR missingness gap under 10 percentage points versus day",
                "artifact": "Day versus night Fisher exact test",
            },
            {
                "id": "G7",
                "track": "track_2",
                "requirement": "Local YOLOv8n plus ByteTrack F1 at least 0.70 and IDF1 at least 0.65",
                "artifact": "Continuous 5 fps held out video report",
            },
            {
                "id": "G8",
                "track": "track_2",
                "requirement": "Multi day baseline plus 3 s persistence keeps normal FA under 1 per hour",
                "artifact": "72 h untouched baseline report",
            },
            {
                "id": "G9",
                "track": "track_2",
                "requirement": "Cross tank feeding cessation AUROC at least 0.85 across two raceways",
                "artifact": "Cross tank evaluation report",
            },
            {
                "id": "G10",
                "track": "statistical",
                "requirement": "Split boundaries, T1 versus T2 test, and bootstrap frozen",
                "artifact": "Versioned YAML plus SHA256 manifest",
            },
            {
                "id": "G11",
                "track": "duration",
                "requirement": "Minimum 90 summer days and 15 natural excursions below 7.5 mg/L",
                "artifact": "Final audit report and Dual Track memo",
            },
        ],
    }


def _copy_figures(reports_figures_dir: Path, out_figures_dir: Path) -> list[str]:
    out_figures_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    if not reports_figures_dir.exists():
        return copied
    for img_path in sorted(reports_figures_dir.glob("*.png")):
        dest = out_figures_dir / img_path.name
        shutil.copy2(img_path, dest)
        copied.append(img_path.name)
    return copied


def export_web_data(
    data_path: Path,
    predictions_path: Path,
    results_dir: Path,
    reports_dir: Path,
    manifest_path: Path,
    vision_manifest_path: Path,
    config_path: Path,
    out_data: Path,
    out_figures: Path,
    trout_manifest_path: Path | None = Path("data/trout_manifest.csv"),
    highfreq_manifest_path: Path | None = Path("data/highfreq_manifest.csv"),
    feeding_manifest_path: Path | None = Path("data/feeding_manifest.csv"),
    continuous_video_manifest_path: Path | None = Path("data/continuous_video_manifest.csv"),
    vision_expanded_manifest_path: Path | None = Path("data/vision_expanded_manifest.csv"),
    iot_raw_manifest_path: Path | None = Path("data/iot_raw_manifest.csv"),
    external_manifest_path: Path | None = Path("data/external_manifest.csv"),
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Export Dual Track JSON bundles, camera outputs, protocol, provenance, and all report figures."""
    paired_df = pd.read_parquet(data_path)
    _reject_synthetic(paired_df, allow_synthetic=allow_synthetic)
    preds_df = pd.read_parquet(predictions_path)
    config = _load_yaml(config_path)

    decision_summary = _load_json(results_dir / "decision_summary.json")
    trout_comparison = _load_json(results_dir / "trout_comparison.json")
    metrics_csv = results_dir / "metrics.csv"
    weekly_csv = results_dir / "weekly_metrics.csv"

    metrics_records = (
        pd.read_csv(metrics_csv).to_dict(orient="records") if metrics_csv.exists() else []
    )
    weekly_records = (
        pd.read_csv(weekly_csv).to_dict(orient="records") if weekly_csv.exists() else []
    )

    manifest_paths: dict[str, Path] = {
        "gifas": manifest_path,
        "vision": vision_manifest_path,
    }
    if trout_manifest_path is not None:
        manifest_paths["trout"] = trout_manifest_path
    if highfreq_manifest_path is not None:
        manifest_paths["highfreq"] = highfreq_manifest_path
    if feeding_manifest_path is not None:
        manifest_paths["feeding"] = feeding_manifest_path
    if continuous_video_manifest_path is not None:
        manifest_paths["continuous_video"] = continuous_video_manifest_path
    if vision_expanded_manifest_path is not None and vision_expanded_manifest_path.exists():
        manifest_paths["vision_expanded"] = vision_expanded_manifest_path
    if iot_raw_manifest_path is not None and iot_raw_manifest_path.exists():
        manifest_paths["iot_raw_ops"] = iot_raw_manifest_path
    if external_manifest_path is not None and external_manifest_path.exists():
        manifest_paths["external_validation"] = external_manifest_path

    provenance_payload = _build_provenance_payload(
        manifest_paths=manifest_paths,
        config=config,
    )
    exported_utc = provenance_payload["exported_utc"]
    copied_figures = _copy_figures(reports_dir / "figures", out_figures)

    gifas_boundaries = split_boundaries_from_config(paired_df, config=config, time_col="time_utc")
    gifas_forecast_series = _build_forecast_series_payload(
        data_df=paired_df,
        preds_df=preds_df,
        primary_horizon_h=decision_summary.get("primary_horizon_h"),
        split_boundaries=decision_summary.get(
            "split_boundaries", split_boundaries_to_dict(gifas_boundaries)
        ),
        early_warning_threshold=(decision_summary.get("low_oxygen_threshold") or {}).get(
            "threshold"
        ),
        model_list=GIFAS_MODELS_EXPORT,
    )
    gifas_audit = _build_audit_payload(
        data_df=paired_df,
        boundaries=gifas_boundaries,
        low_o2_threshold_info=decision_summary.get("low_oxygen_threshold"),
        missing_diag=decision_summary.get("missing_sonar_diagnostic"),
        cadence_minutes=60,
    )
    vision_payload = _build_vision_payload(results_dir)

    primary_h = decision_summary.get("primary_horizon_h")
    gifas_best_model = decision_summary.get("best_model_primary_horizon")
    gifas_summary = {
        "dataset_id": "gifas",
        "track": "dual_pivot_baseline",
        "cadence_minutes": 60,
        "cadence_label": "1 h",
        "exported_utc": exported_utc,
        "oxygen_unit": decision_summary.get("oxygen_unit") or gifas_audit["oxygen_unit"],
        "primary_horizon_h": primary_h,
        "primary_horizon_min": _horizon_to_min(primary_h) if primary_h is not None else 60,
        "horizons": decision_summary.get("horizons") or gifas_forecast_series["horizons"],
        "models_evaluated": decision_summary.get("models_evaluated") or list(GIFAS_MODELS_EXPORT),
        "primary_decision": decision_summary.get("primary_decision", {}),
        "best_model_primary_horizon": gifas_best_model,
        "split_boundaries": decision_summary.get("split_boundaries")
        or gifas_audit["split_boundaries"],
        "embargo_check": decision_summary.get("embargo_check", {}),
        "low_oxygen_threshold": decision_summary.get("low_oxygen_threshold"),
        "early_warning_episode_count": (decision_summary.get("early_warning") or {}).get(
            "episode_count"
        ),
        "early_warning_scarcity": (decision_summary.get("early_warning") or {}).get(
            "episode_scarcity"
        ),
        "paired_oxygen_and_sonar_hours": gifas_audit["paired_oxygen_and_sonar_hours"],
        "observed_oxygen_hours": gifas_audit["observed_oxygen_hours"],
        "vision_status": (
            vision_payload.get("status")
            or (vision_payload.get("mistral_vision_api_benchmark") or {}).get("status")
            or "unknown"
        ),
        "figures": copied_figures,
        "headline": "Primary 1 hour fish depth test is inconclusive (+0.0184 pct_sat 5M, +0.0169 pct_sat 28M); residual XGBoost cuts 1 hour MAE by 1.1157 pct_sat.",
        "caveats": [
            "Sonar missingness differs sharply between day and night hours (37.9 percent overall).",
            "Zero low oxygen episodes fell inside the paired autumn test split.",
            "BoostCompTrack vision frames are strictly unpaired camera feasibility evidence.",
        ],
    }

    gifas_metrics_payload = {
        "oxygen_unit": gifas_summary["oxygen_unit"],
        "horizons": gifas_summary["horizons"],
        "metrics": metrics_records,
        "weekly_metrics": weekly_records,
        "comparisons": decision_summary.get("comparisons", []),
        "early_warning": decision_summary.get("early_warning", {}),
    }

    out_data.mkdir(parents=True, exist_ok=True)
    # Write root backward compatible files.
    _write_json(out_data / "summary.json", gifas_summary)
    _write_json(out_data / "metrics.json", gifas_metrics_payload)
    _write_json(out_data / "forecast_series.json", gifas_forecast_series)
    _write_json(out_data / "audit.json", gifas_audit)
    _write_json(out_data / "vision.json", vision_payload)
    _write_json(out_data / "provenance.json", provenance_payload)

    # Write dataset scoped GIFAS bundle.
    _write_json(out_data / "gifas" / "summary.json", gifas_summary)
    _write_json(out_data / "gifas" / "metrics.json", gifas_metrics_payload)
    _write_json(out_data / "gifas" / "forecast_series.json", gifas_forecast_series)
    _write_json(out_data / "gifas" / "audit.json", gifas_audit)

    dataset_index: list[dict[str, Any]] = []

    # Export Track 1 high frequency datasets first: preore_20min, iot_5min.
    hf_specs = (
        (
            "preore_20min",
            Path("data/preore_20min.parquet"),
            results_dir / "preore_20min_predictions.parquet",
            results_dir / "preore_20min_metrics.csv",
            Path("configs/preore_20min.yaml"),
            20,
            20,
            "Timestral 28M with inlet DO and temperature achieves 0.1918 mg/L MAE at 20 min, winning every horizon; 5M ties 28M in half the CPU time.",
            [
                "Higher resolution source behind Preore Campaign 3, not an independent site relative to hourly Preore.",
                "Exit nitrate drifted up to 3,994.88 mg/L and was strictly excluded from covariates.",
                "Severe drops below 7.0 mg/L scored 0.0 percent pre onset recall (0 of 6 episodes) even at 20 min cadence.",
            ],
            "Higher resolution source behind Preore Campaign 3 (Zenodo 5907365), disjoint in time from Royer (Campaign 1).",
            True,
        ),
        (
            "iot_5min",
            Path("data/iot_5min.parquet"),
            results_dir / "iot_5min_predictions.parquet",
            results_dir / "iot_5min_metrics.csv",
            Path("configs/iot_5min.yaml"),
            5,
            5,
            "Analog probe noise (MAD sigma 0.583 mg/L) dominates 5 min swings; AquaPatch wins 5 min, OLS wins 15 min, X wins 30 min, and Timestral wins 60 min.",
            [
                "Low cost analog galvanic probe noise is 4.9x higher than Preore optical probe noise.",
                "Operational flag columns in aggregated_data.csv are identically zero and were excluded.",
                "Zero test rows fall below 7.0 mg/L; covariates add no measurable gain over 42.92 hours.",
            ],
            None,
            True,
        ),
    )

    for (
        ds_id,
        d_path,
        p_path,
        m_path,
        c_path,
        cad_min,
        prim_min,
        headline,
        caveats,
        overlap_note,
        indep,
    ) in hf_specs:
        if not (d_path.exists() and p_path.exists()):
            continue
        hf_sum, hf_met, hf_ser, hf_aud, hf_entry = _build_highfreq_bundle(
            ds_id=ds_id,
            data_path=d_path,
            preds_path=p_path,
            metrics_csv_path=m_path,
            config_path=c_path,
            exported_utc=exported_utc,
            headline=headline,
            caveats=caveats,
            cadence_min=cad_min,
            primary_horizon_min=prim_min,
            overlap_note=overlap_note,
            independent_site=indep,
            copied_figures=copied_figures,
            allow_synthetic=allow_synthetic,
        )
        _write_json(out_data / ds_id / "summary.json", hf_sum)
        _write_json(out_data / ds_id / "metrics.json", hf_met)
        _write_json(out_data / ds_id / "forecast_series.json", hf_ser)
        _write_json(out_data / ds_id / "audit.json", hf_aud)
        dataset_index.append(hf_entry)

    # Export Preore (hourly).
    trout_specs = (
        (
            "preore",
            Path("data/preore.parquet"),
            results_dir / "preore_predictions.parquet",
            Path("configs/preore.yaml"),
            "Preore Raceway (Trout)",
            "Timestral 28M with inlet oxygen and temperature achieves 0.2311 mg/L MAE at 1 hour, beating Persistence by 20.8 percent and cutting 6 hour error by 41.9 percent.",
            [
                "Exit nitrate drifted up to 1,441.19 mg/L in Campaign 3 and was excluded from covariates.",
                "Seasonal gaps of 2,471 h and 4,707 h separate the three campaigns.",
                "Zero sonar or video behavioral streams exist in this archive.",
            ],
            None,
            True,
            "track_1",
        ),
    )

    def _export_trout_entry(
        ds_id: str,
        d_path: Path,
        p_path: Path,
        c_path: Path,
        label: str,
        headline: str,
        caveats: list[str],
        overlap_note: str | None,
        indep: bool,
        track: str,
    ) -> None:
        ds_info = trout_comparison.get(ds_id)
        if not (d_path.exists() and p_path.exists() and ds_info):
            return
        t_df = pd.read_parquet(d_path)
        _reject_synthetic(t_df, allow_synthetic=allow_synthetic)
        t_preds = pd.read_parquet(p_path)
        t_cfg = _load_yaml(c_path)
        t_bounds = build_boundaries_from_trout_config(t_df, t_cfg)
        p05_info = (ds_info.get("thresholds") or {}).get("p05_dev_val")
        ew_p05_h1 = (
            ((ds_info.get("early_warning") or {}).get("p05_dev_val") or {}).get("horizons") or {}
        ).get("h1") or {}
        best_1h = ((ds_info.get("best_model_by_horizon") or {}).get("1") or {}).get("model_id")

        t_summary = {
            "dataset_id": ds_id,
            "track": track,
            "cadence_minutes": 60,
            "cadence_label": "1 h",
            "exported_utc": exported_utc,
            "oxygen_unit": "mg/L",
            "primary_horizon_h": 1,
            "primary_horizon_min": 60,
            "horizons": ds_info.get("horizons", [1, 3, 6, 12, 24]),
            "models_evaluated": ds_info.get("models_evaluated", list(TROUT_MODELS_EXPORT)),
            "primary_decision": next(
                (
                    c
                    for c in ds_info.get("comparisons", [])
                    if c.get("comparison") == "P_minus_T1_28M" and str(c.get("horizon_h")) == "1"
                ),
                {},
            ),
            "best_model_primary_horizon": best_1h,
            "split_boundaries": ds_info.get("split_boundaries", {}),
            "embargo_check": ds_info.get("embargo_check", {}),
            "low_oxygen_threshold": p05_info,
            "early_warning_episode_count": ew_p05_h1.get("episode_count"),
            "early_warning_scarcity": ew_p05_h1.get("episode_scarcity"),
            "paired_oxygen_and_sonar_hours": 0,
            "observed_oxygen_hours": ds_info.get("observed_oxygen_hours"),
            "independent_site": indep,
            "overlap_note": overlap_note,
            "headline": headline,
            "caveats": caveats,
            "figures": copied_figures,
        }
        t_metrics = {
            "oxygen_unit": "mg/L",
            "horizons": t_summary["horizons"],
            "metrics": ds_info.get("metrics", []),
            "weekly_metrics": [],
            "comparisons": ds_info.get("comparisons", []),
            "early_warning": ew_p05_h1,
            "early_warning_all_thresholds": ds_info.get("early_warning", {}),
        }
        t_series = _build_forecast_series_payload(
            data_df=t_df,
            preds_df=t_preds,
            primary_horizon_h=1,
            split_boundaries=t_summary["split_boundaries"],
            early_warning_threshold=(p05_info or {}).get("threshold"),
            model_list=TROUT_MODELS_EXPORT,
            quantile_models=("T1", "T1_28M"),
        )
        t_audit = _build_audit_payload(
            data_df=t_df,
            boundaries=t_bounds,
            low_o2_threshold_info=p05_info,
            missing_diag=None,
            cadence_minutes=60,
        )

        _write_json(out_data / ds_id / "summary.json", t_summary)
        _write_json(out_data / ds_id / "metrics.json", t_metrics)
        _write_json(out_data / ds_id / "forecast_series.json", t_series)
        _write_json(out_data / ds_id / "audit.json", t_audit)

        dataset_index.append(
            {
                "id": ds_id,
                "label": label,
                "track": track,
                "cadence_label": "1 h",
                "cadence_minutes": 60,
                "water_type": "freshwater_raceway",
                "oxygen_unit": "mg/L",
                "source_doi": ds_info.get("source_doi"),
                "primary_horizon_h": 1,
                "primary_horizon_min": 60,
                "best_model_1h": best_1h,
                "best_model_primary": best_1h,
                "n_models": len(t_summary["models_evaluated"]),
                "observed_oxygen_hours": t_summary["observed_oxygen_hours"],
                "has_sonar_behavior": False,
                "independent_site": indep,
                "overlap_note": overlap_note,
                "headline": headline,
                "caveats": caveats,
                "paths": {
                    "summary": f"data/{ds_id}/summary.json",
                    "metrics": f"data/{ds_id}/metrics.json",
                    "forecast_series": f"data/{ds_id}/forecast_series.json",
                    "audit": f"data/{ds_id}/audit.json",
                },
            }
        )

    for spec in trout_specs:
        _export_trout_entry(*spec)

    # Append GIFAS in exact requested order: preore_20min, iot_5min, preore, gifas, royer.
    dataset_index.append(
        {
            "id": "gifas",
            "label": "GIFAS Sea Cage (Salmon)",
            "track": "dual_pivot_baseline",
            "cadence_label": "1 h",
            "cadence_minutes": 60,
            "water_type": "marine_sea_cage",
            "oxygen_unit": "pct_sat",
            "source_doi": "10.5281/zenodo.5870744",
            "primary_horizon_h": 1,
            "primary_horizon_min": 60,
            "best_model_1h": gifas_best_model,
            "best_model_primary": gifas_best_model,
            "n_models": len(gifas_summary["models_evaluated"]),
            "observed_oxygen_hours": gifas_audit["observed_oxygen_hours"],
            "has_sonar_behavior": True,
            "independent_site": True,
            "overlap_note": None,
            "headline": gifas_summary["headline"],
            "caveats": gifas_summary["caveats"],
            "paths": {
                "summary": "data/gifas/summary.json",
                "metrics": "data/gifas/metrics.json",
                "forecast_series": "data/gifas/forecast_series.json",
                "audit": "data/gifas/audit.json",
            },
        }
    )

    # Export Royer last (strict subset of Preore Campaign 1).
    _export_trout_entry(
        "royer",
        Path("data/royer.parquet"),
        results_dir / "royer_predictions.parquet",
        Path("configs/royer.yaml"),
        "Royer Subset (Preore C1)",
        "Strict 696 hour subset of Preore Campaign 1, not an independent farm. Timestral 28M achieves 0.4248 mg/L MAE at 1 hour, beating Persistence by 17.5 percent.",
        [
            "Strict subset of Preore Campaign 1 augmented with VAKI_WEIGHT_g and LEO_BIOMASS_kg; not an independent farm.",
            "All 5 test dips below 7.0 mg/L are abrupt shocks missed by every 1 hour model.",
            "Zero sonar or video behavioral streams exist in this archive.",
        ],
        "Royer and Pastres (Zenodo 7309038, 696 hours) is a strict subset of Preore Campaign 1 (Zenodo 5907365), not an independent farm.",
        False,
        "track_1_subset",
    )

    datasets_payload = {
        "exported_utc": exported_utc,
        "default_dataset_id": "preore_20min"
        if any(d["id"] == "preore_20min" for d in dataset_index)
        else "gifas",
        "overlap_audit": trout_comparison.get("overlap_audit", {}),
        "datasets": dataset_index,
    }
    pilot_payload = _build_pilot_protocol_payload(exported_utc)
    aeration_payload = _build_aeration_replay_payload(results_dir, exported_utc)
    track2_payload = _build_track2_camera_payload(results_dir, exported_utc)
    timestral_ops_payload = _build_timestral_ops_payload(results_dir, exported_utc)
    conformal_trigger_payload = _build_conformal_trigger_payload(results_dir, exported_utc)
    yolo_v2_payload = _build_yolo_v2_payload(results_dir, exported_utc)
    safety_supervisor_payload = _build_safety_supervisor_payload(results_dir, exported_utc)
    virtual_probe_payload = _build_virtual_probe_payload(results_dir, exported_utc)
    mpc_benchmark_payload = _build_mpc_benchmark_payload(results_dir, exported_utc)
    external_validation_payload = _build_external_validation_payload(results_dir, exported_utc)

    _write_json(out_data / "datasets.json", datasets_payload)
    _write_json(out_data / "pilot_protocol.json", pilot_payload)
    _write_json(out_data / "aeration_replay.json", aeration_payload)
    _write_json(out_data / "track2_camera.json", track2_payload)
    _write_json(out_data / "timestral_ops.json", timestral_ops_payload)
    _write_json(out_data / "conformal_trigger.json", conformal_trigger_payload)
    _write_json(out_data / "yolo_v2.json", yolo_v2_payload)
    _write_json(out_data / "safety_supervisor.json", safety_supervisor_payload)
    _write_json(out_data / "virtual_probe.json", virtual_probe_payload)
    _write_json(out_data / "mpc_benchmark.json", mpc_benchmark_payload)
    _write_json(out_data / "external_validation.json", external_validation_payload)

    return {
        "datasets": [d["id"] for d in dataset_index],
        "figures": copied_figures,
        "manifest_counts": {
            **provenance_payload["manifest_group_counts"],
            "total": provenance_payload["total_manifest_entries"],
        },
        "extra_exports": [
            "aeration_replay.json",
            "track2_camera.json",
            "pilot_protocol.json",
            "provenance.json",
            "timestral_ops.json",
            "conformal_trigger.json",
            "yolo_v2.json",
            "safety_supervisor.json",
            "virtual_probe.json",
            "mpc_benchmark.json",
            "external_validation.json",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Dual Track Fishstral evaluation JSON files and figures into web/public."
    )
    parser.add_argument("--data", type=Path, default=Path("data/paired.parquet"))
    parser.add_argument("--predictions", type=Path, default=Path("results/predictions.parquet"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--trout-manifest", type=Path, default=Path("data/trout_manifest.csv"))
    parser.add_argument("--vision-manifest", type=Path, default=Path("data/vision_manifest.csv"))
    parser.add_argument(
        "--highfreq-manifest", type=Path, default=Path("data/highfreq_manifest.csv")
    )
    parser.add_argument("--feeding-manifest", type=Path, default=Path("data/feeding_manifest.csv"))
    parser.add_argument(
        "--continuous-video-manifest", type=Path, default=Path("data/continuous_video_manifest.csv")
    )
    parser.add_argument(
        "--vision-expanded-manifest", type=Path, default=Path("data/vision_expanded_manifest.csv")
    )
    parser.add_argument("--iot-raw-manifest", type=Path, default=Path("data/iot_raw_manifest.csv"))
    parser.add_argument(
        "--external-manifest", type=Path, default=Path("data/external_manifest.csv")
    )
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    parser.add_argument("--out-data", type=Path, default=Path("web/public/data"))
    parser.add_argument("--out-figures", type=Path, default=Path("web/public/figures"))
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Explicit opt in strictly for isolated unit tests",
    )
    args = parser.parse_args()

    result = export_web_data(
        data_path=args.data,
        predictions_path=args.predictions,
        results_dir=args.results_dir,
        reports_dir=args.reports_dir,
        manifest_path=args.manifest,
        trout_manifest_path=args.trout_manifest,
        vision_manifest_path=args.vision_manifest,
        highfreq_manifest_path=args.highfreq_manifest,
        feeding_manifest_path=args.feeding_manifest,
        continuous_video_manifest_path=args.continuous_video_manifest,
        vision_expanded_manifest_path=args.vision_expanded_manifest,
        iot_raw_manifest_path=args.iot_raw_manifest,
        external_manifest_path=args.external_manifest,
        config_path=args.config,
        out_data=args.out_data,
        out_figures=args.out_figures,
        allow_synthetic=args.allow_synthetic,
    )
    print(
        f"Exported datasets={result['datasets']}, figures={len(result['figures'])}, "
        f"manifests={result['manifest_counts']}, extra={result['extra_exports']}."
    )


if __name__ == "__main__":
    main()
