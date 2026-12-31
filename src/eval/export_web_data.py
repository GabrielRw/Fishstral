"""Export multi dataset Fishstral evaluation outputs and figures for the web app."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

from src.eval.metrics import (
    compute_missing_sonar_diagnostic,
    detect_low_oxygen_episodes,
    filter_valid_observations,
)
from src.eval.multi_dataset import build_boundaries_from_trout_config
from src.eval.splits import assign_split, split_boundaries_from_config, split_boundaries_to_dict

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
    primary_horizon_h: int | None,
    split_boundaries: dict[str, Any],
    early_warning_threshold: float | None,
    model_list: Sequence[str],
    quantile_models: Sequence[str] = ("T1", "T2", "T1_28M", "T2_28M"),
) -> dict[str, Any]:
    """Build hourly test split forecast series with predictions and quantile bands."""
    p_df = data_df.copy()
    p_df["time_utc"] = pd.to_datetime(p_df["time_utc"], utc=True)

    pred = preds_df.copy()
    pred["origin_utc"] = pd.to_datetime(pred["origin_utc"], utc=True)
    pred["target_utc"] = pd.to_datetime(pred["target_utc"], utc=True)
    pred["horizon_h"] = pd.to_numeric(pred["horizon_h"], errors="raise").astype(int)

    test_pred = pred.loc[pred["split"].astype(str) == "test"].copy()
    horizons = sorted(test_pred["horizon_h"].unique().tolist())
    primary_h = primary_horizon_h
    if primary_h not in horizons and horizons:
        primary_h = horizons[0]

    unit_vals = p_df["oxygen_unit"].dropna().astype(str).unique().tolist()
    oxygen_unit = unit_vals[0] if unit_vals else ""

    p_lookup = p_df.drop_duplicates(subset=["time_utc"], keep="last").set_index("time_utc")
    present_models = [m for m in model_list if m in set(test_pred["model_id"].astype(str).unique())]
    active_q_models = [m for m in quantile_models if m in present_models]

    series_by_horizon: dict[str, list[dict[str, Any]]] = {}
    for h in horizons:
        h_df = test_pred.loc[test_pred["horizon_h"] == int(h)].copy()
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
        sonar_flag_map = (
            h_df.drop_duplicates(subset=["target_utc"], keep="last")
            .set_index("target_utc")["has_paired_sonar"]
        )

        rows: list[dict[str, Any]] = []
        for ts in target_times:
            row: dict[str, Any] = {
                "time_utc": pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "horizon_h": int(h),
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
                row[key] = by_model[m].loc[ts, "point_estimate"] if (m in by_model and ts in by_model[m].index) else None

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
        series_by_horizon[str(h)] = rows

    primary_series = series_by_horizon.get(str(primary_h), []) if primary_h is not None else []
    return {
        "oxygen_unit": oxygen_unit,
        "primary_horizon_h": primary_h,
        "horizons": horizons,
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

    threshold = (low_o2_threshold_info or {}).get("threshold")
    episodes = detect_low_oxygen_episodes(obs_df, threshold=float(threshold)) if threshold is not None else []

    if missing_diag is None:
        missing_diag = compute_missing_sonar_diagnostic(work, low_oxygen_threshold=threshold)

    unit_vals = work["oxygen_unit"].dropna().astype(str).unique().tolist()
    sites = work["site_id"].dropna().astype(str).unique().tolist() if "site_id" in work.columns else []
    cages = work["cage_id"].dropna().astype(str).unique().tolist() if "cage_id" in work.columns else []
    probes = work["probe_id"].dropna().astype(str).unique().tolist() if "probe_id" in work.columns else []
    depths = (
        sorted(pd.to_numeric(work["probe_depth_m"], errors="coerce").dropna().unique().tolist())
        if "probe_depth_m" in work.columns
        else []
    )

    flag_counts: dict[str, int] = {}
    if "quality_flags" in work.columns:
        for val in work["quality_flags"].fillna("none").astype(str):
            flag_counts[val] = flag_counts.get(val, 0) + 1

    return {
        "sites": sites,
        "cages": cages,
        "probes": probes,
        "probe_depths_m": depths,
        "oxygen_unit": unit_vals[0] if unit_vals else "",
        "start_utc": work["time_utc"].min(),
        "end_utc": work["time_utc"].max(),
        "total_rows": int(len(work)),
        "observed_oxygen_hours": int(len(obs_df)),
        "sonar_present_hours": int(sonar_present.sum()),
        "paired_oxygen_and_sonar_hours": int(both_present.sum()),
        "median_step_hours": median_step_h,
        "longest_oxygen_gap_hours": longest_gap_h,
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


def _build_provenance_payload(
    manifest_path: Path,
    vision_manifest_path: Path,
    config: dict[str, Any],
    trout_manifest_path: Path | None = None,
) -> dict[str, Any]:
    data_files = pd.read_csv(manifest_path).to_dict(orient="records") if manifest_path.exists() else []
    trout_files = (
        pd.read_csv(trout_manifest_path).to_dict(orient="records")
        if trout_manifest_path is not None and trout_manifest_path.exists()
        else []
    )
    vision_files = pd.read_csv(vision_manifest_path).to_dict(orient="records") if vision_manifest_path.exists() else []

    model_cfg = config.get("timestral") or config.get("model") or {}
    model_28m_cfg = config.get("timestral_28m") or {}
    bench_cfg = config.get("benchmark") or {}
    return {
        "exported_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_manifest_count": len(data_files),
        "data_manifest": data_files,
        "trout_manifest_count": len(trout_files),
        "trout_manifest": trout_files,
        "vision_manifest_count": len(vision_files),
        "vision_manifest": vision_files,
        "total_manifest_entries": len(data_files) + len(trout_files) + len(vision_files),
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
        "title": "French Rainbow Trout Raceway Passive Pilot Protocol",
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
            "video_continuous_fps": 2,
            "video_event_burst_fps": 25,
            "primary_horizon_minutes": 30,
            "continuity_horizon_minutes": 60,
        },
        "phases": [
            {
                "id": "phase_1",
                "name": "Site layout and sensor instrumentation",
                "items": [
                    "Select two adjacent hydraulically comparable concrete raceways (monitored plus shadow control).",
                    "Install optical dissolved oxygen probes at both outlet weir and inlet mixing zone (mg/L and pct_sat, 1 min raw).",
                    "Co locate temperature probes, intake flow meter (L/s), feeder dry contact logs, and aerator or LOX valve status clamps.",
                    "Sync edge gateway and cameras via NTP UTC with zero write access to existing farm control PLCs.",
                ],
            },
            {
                "id": "phase_2",
                "name": "Camera setup and spatial calibration",
                "items": [
                    "Mount overhead IP68 global shutter cameras over inlet third and outlet third plus one angled wall camera.",
                    "Capture rigid floating checkerboard at 9 grid positions to derive intrinsic undistortion and pixel to metre homography.",
                    "Deploy diffused 850 nm near IR illuminators and circular polarizing filters to avoid day versus night missingness.",
                    "Annotate 150 to 250 local raceway frames across day, night IR, feeding, and turbidity regimes before freezing weights.",
                ],
            },
            {
                "id": "phase_3",
                "name": "Behavioral feature extraction",
                "items": [
                    "Run fine tuned YOLOv8n plus two stage ByteTrack (3.83x F1 jump over classical OpenCV on BoostCompTrack).",
                    "Extract inlet crowding index, 3x3 spatial entropy, surface zone share, dispersion, optical flow burst velocity, and feeding cessation score.",
                    "Treat visible count strictly as a relative activity index, never total stock biomass.",
                    "Emit per frame turbidity, occlusion, and glare quality flags into causal 5 minute completed bins.",
                ],
            },
            {
                "id": "phase_4",
                "name": "Pre registered statistical design",
                "items": [
                    "Freeze chronological 60 / 20 / 20 split boundaries with strict target embargo prior to test evaluation.",
                    "Compare T1 (sensor, flow, feeding, valve state) against T2 (adding vision behavioral features) on Timestral 28M.",
                    "Apply moving block bootstrap (2,000 resamples, seed 42, autocorrelation block length) with minimum 8 independent blocks.",
                    "Score early warning recall, pre onset recall, false alerts per day, and lead time on dev and val percentile thresholds plus 7.0 mg/L.",
                ],
            },
            {
                "id": "phase_5",
                "name": "Safety isolation and governance",
                "items": [
                    "Keep certified farm oxygen probes and hardware backup alarms fully authoritative.",
                    "Allow zero automated valve, aerator, or feeder actuation from pilot forecasts.",
                    "Route research uptime alerts solely to engineering staff with SHA256 manifests for full auditability.",
                ],
            },
        ],
        "readiness_gates": [
            {"id": "G1", "requirement": "Passive tap verified with zero PLC write path", "artifact": "Electrical schematic and farm sign off"},
            {"id": "G2", "requirement": "NTP UTC drift under 1 second over 7 days", "artifact": "Edge clock audit log"},
            {"id": "G3", "requirement": "Optical probes calibrated and co aligned", "artifact": "Weekly calibration JSON log"},
            {"id": "G4", "requirement": "Homography RMS error under 0.03 m", "artifact": "Checkerboard calibration report"},
            {"id": "G5", "requirement": "Night IR missingness gap under 10 percentage points", "artifact": "Day versus night Fisher exact test"},
            {"id": "G6", "requirement": "Local YOLOv8n plus ByteTrack F1 at least 0.70 and IDF1 at least 0.65", "artifact": "Held out 5 fps video report"},
            {"id": "G7", "requirement": "Split boundaries and bootstrap script frozen", "artifact": "Versioned YAML plus SHA256 manifest"},
            {"id": "G8", "requirement": "Minimum 90 days and 15 natural excursions under 7.5 mg/L", "artifact": "Pilot audit and decision memo"},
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
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Export multi dataset JSON bundles, protocol checklist, and all report figures."""
    paired_df = pd.read_parquet(data_path)
    _reject_synthetic(paired_df, allow_synthetic=allow_synthetic)
    preds_df = pd.read_parquet(predictions_path)
    config = _load_yaml(config_path)

    decision_summary = _load_json(results_dir / "decision_summary.json")
    trout_comparison = _load_json(results_dir / "trout_comparison.json")
    metrics_csv = results_dir / "metrics.csv"
    weekly_csv = results_dir / "weekly_metrics.csv"

    metrics_records = pd.read_csv(metrics_csv).to_dict(orient="records") if metrics_csv.exists() else []
    weekly_records = pd.read_csv(weekly_csv).to_dict(orient="records") if weekly_csv.exists() else []

    gifas_boundaries = split_boundaries_from_config(paired_df, config=config, time_col="time_utc")
    gifas_forecast_series = _build_forecast_series_payload(
        data_df=paired_df,
        preds_df=preds_df,
        primary_horizon_h=decision_summary.get("primary_horizon_h"),
        split_boundaries=decision_summary.get("split_boundaries", split_boundaries_to_dict(gifas_boundaries)),
        early_warning_threshold=(decision_summary.get("low_oxygen_threshold") or {}).get("threshold"),
        model_list=GIFAS_MODELS_EXPORT,
    )
    gifas_audit = _build_audit_payload(
        data_df=paired_df,
        boundaries=gifas_boundaries,
        low_o2_threshold_info=decision_summary.get("low_oxygen_threshold"),
        missing_diag=decision_summary.get("missing_sonar_diagnostic"),
    )
    vision_payload = _build_vision_payload(results_dir)
    provenance_payload = _build_provenance_payload(
        manifest_path=manifest_path,
        trout_manifest_path=trout_manifest_path,
        vision_manifest_path=vision_manifest_path,
        config=config,
    )
    copied_figures = _copy_figures(reports_dir / "figures", out_figures)

    primary_h = decision_summary.get("primary_horizon_h")
    gifas_best_model = decision_summary.get("best_model_primary_horizon")
    gifas_summary = {
        "dataset_id": "gifas",
        "exported_utc": provenance_payload["exported_utc"],
        "oxygen_unit": decision_summary.get("oxygen_unit") or gifas_audit["oxygen_unit"],
        "primary_horizon_h": primary_h,
        "horizons": decision_summary.get("horizons") or gifas_forecast_series["horizons"],
        "models_evaluated": decision_summary.get("models_evaluated") or list(GIFAS_MODELS_EXPORT),
        "primary_decision": decision_summary.get("primary_decision", {}),
        "best_model_primary_horizon": gifas_best_model,
        "split_boundaries": decision_summary.get("split_boundaries") or gifas_audit["split_boundaries"],
        "embargo_check": decision_summary.get("embargo_check", {}),
        "low_oxygen_threshold": decision_summary.get("low_oxygen_threshold"),
        "early_warning_episode_count": (decision_summary.get("early_warning") or {}).get("episode_count"),
        "early_warning_scarcity": (decision_summary.get("early_warning") or {}).get("episode_scarcity"),
        "paired_oxygen_and_sonar_hours": gifas_audit["paired_oxygen_and_sonar_hours"],
        "observed_oxygen_hours": gifas_audit["observed_oxygen_hours"],
        "vision_status": (
            vision_payload.get("status")
            or (vision_payload.get("mistral_vision_api_benchmark") or {}).get("status")
            or "unknown"
        ),
        "figures": copied_figures,
        "headline": "Primary 1h behavior test inconclusive on both Timestral 5M and 28M; residual XGBoost cuts 1h MAE by 1.12 pct sat.",
        "caveats": [
            "Sonar missingness differs sharply between day and night hours.",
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

    # Write dataset scoped Preore and Royer bundles when present.
    dataset_index: list[dict[str, Any]] = [
        {
            "id": "gifas",
            "label": "GIFAS Sea Cage (Salmon)",
            "water_type": "marine_sea_cage",
            "oxygen_unit": "pct_sat",
            "source_doi": "10.5281/zenodo.5870744",
            "primary_horizon_h": 1,
            "best_model_1h": gifas_best_model,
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
    ]

    for ds_id, d_path, p_path, c_path, label, headline, caveats, overlap_note, indep in (
        (
            "preore",
            Path("data/preore.parquet"),
            results_dir / "preore_predictions.parquet",
            Path("configs/preore.yaml"),
            "Preore Raceway (Trout)",
            "Timestral 28M with inlet oxygen and temperature achieves 0.2311 mg/L MAE at 1h, beating Persistence by 20.8 percent and cutting 6h error by 41.9 percent.",
            [
                "Exit nitrate drifted up to 1,441.19 mg/L in Campaign 3 and was excluded from covariates.",
                "Seasonal gaps of 2,471h and 4,707h separate the three campaigns.",
                "Zero sonar or video behavioral streams exist in this archive.",
            ],
            None,
            True,
        ),
        (
            "royer",
            Path("data/royer.parquet"),
            results_dir / "royer_predictions.parquet",
            Path("configs/royer.yaml"),
            "Royer Subset (Preore C1)",
            "Strict 696h subset of Preore Campaign 1. Timestral 28M achieves 0.4248 mg/L MAE at 1h, beating Persistence by 17.5 percent.",
            [
                "Strict subset of Preore Campaign 1 augmented with VAKI_WEIGHT_g and LEO_BIOMASS_kg; not an independent farm.",
                "All 5 test dips below 7.0 mg/L are single hour shocks missed by every 1h model.",
                "Zero sonar or video behavioral streams exist in this archive.",
            ],
            "Royer and Pastres (Zenodo 7309038, 696h) is a strict subset of Preore Campaign 1 (Zenodo 5907365), not an independent farm.",
            False,
        ),
    ):
        ds_info = trout_comparison.get(ds_id)
        if not (d_path.exists() and p_path.exists() and ds_info):
            continue
        t_df = pd.read_parquet(d_path)
        _reject_synthetic(t_df, allow_synthetic=allow_synthetic)
        t_preds = pd.read_parquet(p_path)
        t_cfg = _load_yaml(c_path)
        t_bounds = build_boundaries_from_trout_config(t_df, t_cfg)
        p05_info = (ds_info.get("thresholds") or {}).get("p05_dev_val")
        ew_p05_h1 = (((ds_info.get("early_warning") or {}).get("p05_dev_val") or {}).get("horizons") or {}).get("h1") or {}
        best_1h = ((ds_info.get("best_model_by_horizon") or {}).get("1") or {}).get("model_id")

        t_summary = {
            "dataset_id": ds_id,
            "exported_utc": provenance_payload["exported_utc"],
            "oxygen_unit": "mg/L",
            "primary_horizon_h": 1,
            "horizons": ds_info.get("horizons", [1, 3, 6, 12, 24]),
            "models_evaluated": ds_info.get("models_evaluated", list(TROUT_MODELS_EXPORT)),
            "primary_decision": next(
                (c for c in ds_info.get("comparisons", []) if c.get("comparison") == "P_minus_T1_28M" and str(c.get("horizon_h")) == "1"),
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
        )

        _write_json(out_data / ds_id / "summary.json", t_summary)
        _write_json(out_data / ds_id / "metrics.json", t_metrics)
        _write_json(out_data / ds_id / "forecast_series.json", t_series)
        _write_json(out_data / ds_id / "audit.json", t_audit)

        dataset_index.append(
            {
                "id": ds_id,
                "label": label,
                "water_type": "freshwater_raceway",
                "oxygen_unit": "mg/L",
                "source_doi": ds_info.get("source_doi"),
                "primary_horizon_h": 1,
                "best_model_1h": best_1h,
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

    datasets_payload = {
        "exported_utc": provenance_payload["exported_utc"],
        "default_dataset_id": "gifas",
        "overlap_audit": trout_comparison.get("overlap_audit", {}),
        "datasets": dataset_index,
    }
    pilot_payload = _build_pilot_protocol_payload(provenance_payload["exported_utc"])

    _write_json(out_data / "datasets.json", datasets_payload)
    _write_json(out_data / "pilot_protocol.json", pilot_payload)

    return {
        "datasets": [d["id"] for d in dataset_index],
        "figures": copied_figures,
        "manifest_counts": {
            "gifas": provenance_payload["data_manifest_count"],
            "trout": provenance_payload["trout_manifest_count"],
            "vision": provenance_payload["vision_manifest_count"],
            "total": provenance_payload["total_manifest_entries"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export multi dataset Fishstral evaluation JSON files and figures into web/public."
    )
    parser.add_argument("--data", type=Path, default=Path("data/paired.parquet"))
    parser.add_argument("--predictions", type=Path, default=Path("results/predictions.parquet"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--trout-manifest", type=Path, default=Path("data/trout_manifest.csv"))
    parser.add_argument("--vision-manifest", type=Path, default=Path("data/vision_manifest.csv"))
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
        config_path=args.config,
        out_data=args.out_data,
        out_figures=args.out_figures,
        allow_synthetic=args.allow_synthetic,
    )
    print(
        f"Exported datasets={result['datasets']}, figures={len(result['figures'])}, "
        f"manifests={result['manifest_counts']}."
    )


if __name__ == "__main__":
    main()
