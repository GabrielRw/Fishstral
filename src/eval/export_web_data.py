"""Export real Fishstral evaluation outputs and figures for the web app."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.eval.metrics import (
    compute_missing_sonar_diagnostic,
    detect_low_oxygen_episodes,
    filter_valid_observations,
)
from src.eval.splits import assign_split, split_boundaries_from_config, split_boundaries_to_dict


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


def _reject_synthetic(paired_df: pd.DataFrame, allow_synthetic: bool) -> None:
    if allow_synthetic:
        return
    if "is_synthetic" in paired_df.columns:
        if paired_df["is_synthetic"].fillna(False).astype(bool).any():
            raise ValueError(
                "Refusing to export synthetic fixture data into web public assets"
            )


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
    paired_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    decision_summary: dict[str, Any],
) -> dict[str, Any]:
    """Build hourly test split forecast series with predictions and T1/T2 quantiles."""
    p_df = paired_df.copy()
    p_df["time_utc"] = pd.to_datetime(p_df["time_utc"], utc=True)

    pred = preds_df.copy()
    pred["origin_utc"] = pd.to_datetime(pred["origin_utc"], utc=True)
    pred["target_utc"] = pd.to_datetime(pred["target_utc"], utc=True)
    pred["horizon_h"] = pd.to_numeric(pred["horizon_h"], errors="raise").astype(int)

    test_pred = pred.loc[pred["split"].astype(str) == "test"].copy()
    horizons = sorted(test_pred["horizon_h"].unique().tolist())
    primary_h = decision_summary.get("primary_horizon_h")
    if primary_h not in horizons and horizons:
        primary_h = horizons[0]

    unit_vals = p_df["oxygen_unit"].dropna().astype(str).unique().tolist()
    oxygen_unit = unit_vals[0] if unit_vals else ""

    p_lookup = (
        p_df.drop_duplicates(subset=["time_utc"], keep="last")
        .set_index("time_utc")
    )

    series_by_horizon: dict[str, list[dict[str, Any]]] = {}
    canonical_models = ["P", "S", "X", "X+", "X+_lag1", "T0", "T1", "T2", "T2_lag1"]

    for h in horizons:
        h_df = test_pred.loc[test_pred["horizon_h"] == int(h)].copy()
        target_times = sorted(h_df["target_utc"].unique().tolist())
        by_model: dict[str, pd.DataFrame] = {}
        for m in canonical_models:
            m_sub = (
                h_df.loc[h_df["model_id"] == m]
                .drop_duplicates(subset=["target_utc"], keep="last")
                .set_index("target_utc")
            )
            if not m_sub.empty:
                by_model[m] = m_sub

        # Include truth map from prediction rows as fallback.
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
                "has_paired_sonar": bool(sonar_flag_map.get(ts, False)),
            }
            if ts in p_lookup.index:
                pr = p_lookup.loc[ts]
                if row["actual_oxygen"] is None or pd.isna(row["actual_oxygen"]):
                    row["actual_oxygen"] = pr.get("oxygen_value", None)
                row["oxygen_observed"] = bool(pr.get("oxygen_observed", False))
                for col in ("school_depth_m", "depth_spread_m", "upper_share", "sonar_coverage"):
                    if col in pr.index:
                        row[col] = pr.get(col, None)

            for m in canonical_models:
                key = _model_json_key(m)
                if m in by_model and ts in by_model[m].index:
                    row[key] = by_model[m].loc[ts, "point_estimate"]
                else:
                    row[key] = None

            for q_model in ("T1", "T2"):
                if q_model in by_model and ts in by_model[q_model].index:
                    m_row = by_model[q_model].loc[ts]
                    for q_col in ("q05", "q10", "q25", "q50", "q75", "q90", "q95"):
                        row[f"{q_model}_{q_col}"] = m_row.get(q_col, None)
                else:
                    for q_col in ("q05", "q10", "q25", "q50", "q75", "q90", "q95"):
                        row[f"{q_model}_{q_col}"] = None

            rows.append(row)
        series_by_horizon[str(h)] = rows

    primary_series = series_by_horizon.get(str(primary_h), []) if primary_h is not None else []
    return {
        "oxygen_unit": oxygen_unit,
        "primary_horizon_h": primary_h,
        "horizons": horizons,
        "split_boundaries": decision_summary.get("split_boundaries", {}),
        "early_warning_threshold": (decision_summary.get("low_oxygen_threshold") or {}).get("threshold"),
        "series": primary_series,
        "series_by_horizon": series_by_horizon,
    }


def _build_audit_payload(
    paired_df: pd.DataFrame,
    decision_summary: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    work = paired_df.copy()
    work["time_utc"] = pd.to_datetime(work["time_utc"], utc=True)
    work = work.sort_values("time_utc")

    boundaries = split_boundaries_from_config(work, config=config, time_col="time_utc")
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

    threshold = (decision_summary.get("low_oxygen_threshold") or {}).get("threshold")
    episodes = (
        detect_low_oxygen_episodes(obs_df, threshold=float(threshold))
        if threshold is not None
        else []
    )
    missing_diag = decision_summary.get("missing_sonar_diagnostic") or compute_missing_sonar_diagnostic(
        work, low_oxygen_threshold=threshold
    )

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
        "low_oxygen_threshold": decision_summary.get("low_oxygen_threshold"),
        "all_split_episode_count": len(episodes),
        "missing_sonar_diagnostic": missing_diag,
        "quality_flags_counts": flag_counts,
    }


def _build_vision_payload(results_dir: Path) -> dict[str, Any]:
    vision_path = results_dir / "vision_summary.json"
    if not vision_path.exists():
        return {
            "status": "not_available",
            "message": "Vision benchmark summary not yet generated.",
        }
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
) -> dict[str, Any]:
    data_files: list[dict[str, Any]] = []
    if manifest_path.exists():
        data_files = pd.read_csv(manifest_path).to_dict(orient="records")
    vision_files: list[dict[str, Any]] = []
    if vision_manifest_path.exists():
        vision_files = pd.read_csv(vision_manifest_path).to_dict(orient="records")

    model_cfg = config.get("timestral") or config.get("model") or {}
    bench_cfg = config.get("benchmark") or {}
    return {
        "exported_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_manifest_count": len(data_files),
        "data_manifest": data_files,
        "vision_manifest_count": len(vision_files),
        "vision_manifest": vision_files,
        "benchmark_config": {
            "model_repo": model_cfg.get("model_repo") or model_cfg.get("repo_id") or config.get("model_repo"),
            "model_revision_sha": model_cfg.get("revision") or config.get("revision_sha"),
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
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Export all web dashboard JSON bundles and copy report figures."""
    paired_df = pd.read_parquet(data_path)
    _reject_synthetic(paired_df, allow_synthetic=allow_synthetic)
    preds_df = pd.read_parquet(predictions_path)
    config = _load_yaml(config_path)

    decision_summary = _load_json(results_dir / "decision_summary.json")
    metrics_csv = results_dir / "metrics.csv"
    weekly_csv = results_dir / "weekly_metrics.csv"

    metrics_records = pd.read_csv(metrics_csv).to_dict(orient="records") if metrics_csv.exists() else []
    weekly_records = pd.read_csv(weekly_csv).to_dict(orient="records") if weekly_csv.exists() else []

    forecast_series = _build_forecast_series_payload(paired_df, preds_df, decision_summary)
    audit_payload = _build_audit_payload(paired_df, decision_summary, config)
    vision_payload = _build_vision_payload(results_dir)
    provenance_payload = _build_provenance_payload(manifest_path, vision_manifest_path, config)
    copied_figures = _copy_figures(reports_dir / "figures", out_figures)

    primary_h = decision_summary.get("primary_horizon_h")
    best_model = None
    if metrics_records:
        paired_primary = [
            r for r in metrics_records
            if r.get("subset_name") == "paired_sonar"
            and str(r.get("horizon_h")) == str(primary_h)
            and r.get("mae") is not None
            and math.isfinite(float(r.get("mae")))
        ]
        if paired_primary:
            paired_primary.sort(key=lambda r: float(r["mae"]))
            best_model = paired_primary[0]["model_id"]

    summary_payload = {
        "exported_utc": provenance_payload["exported_utc"],
        "oxygen_unit": decision_summary.get("oxygen_unit") or audit_payload["oxygen_unit"],
        "primary_horizon_h": primary_h,
        "horizons": decision_summary.get("horizons") or forecast_series["horizons"],
        "primary_decision": decision_summary.get("primary_decision", {}),
        "best_model_primary_horizon": best_model,
        "split_boundaries": decision_summary.get("split_boundaries") or audit_payload["split_boundaries"],
        "embargo_check": decision_summary.get("embargo_check", {}),
        "low_oxygen_threshold": decision_summary.get("low_oxygen_threshold"),
        "early_warning_episode_count": (decision_summary.get("early_warning") or {}).get("episode_count"),
        "early_warning_scarcity": (decision_summary.get("early_warning") or {}).get("episode_scarcity"),
        "paired_oxygen_and_sonar_hours": audit_payload["paired_oxygen_and_sonar_hours"],
        "observed_oxygen_hours": audit_payload["observed_oxygen_hours"],
        "vision_status": (
            vision_payload.get("status")
            or (vision_payload.get("mistral_vision_api_benchmark") or {}).get("status")
            or "unknown"
        ),
        "figures": copied_figures,
    }

    metrics_payload = {
        "oxygen_unit": summary_payload["oxygen_unit"],
        "horizons": summary_payload["horizons"],
        "metrics": metrics_records,
        "weekly_metrics": weekly_records,
        "comparisons": decision_summary.get("comparisons", []),
        "early_warning": decision_summary.get("early_warning", {}),
    }

    out_data.mkdir(parents=True, exist_ok=True)
    _write_json(out_data / "summary.json", summary_payload)
    _write_json(out_data / "metrics.json", metrics_payload)
    _write_json(out_data / "forecast_series.json", forecast_series)
    _write_json(out_data / "audit.json", audit_payload)
    _write_json(out_data / "vision.json", vision_payload)
    _write_json(out_data / "provenance.json", provenance_payload)

    return {
        "json_files": [
            "summary.json",
            "metrics.json",
            "forecast_series.json",
            "audit.json",
            "vision.json",
            "provenance.json",
        ],
        "figures": copied_figures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export real Fishstral evaluation JSON files and figures into web/public."
    )
    parser.add_argument("--data", type=Path, default=Path("data/paired.parquet"))
    parser.add_argument("--predictions", type=Path, default=Path("results/predictions.parquet"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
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
        vision_manifest_path=args.vision_manifest,
        config_path=args.config,
        out_data=args.out_data,
        out_figures=args.out_figures,
        allow_synthetic=args.allow_synthetic,
    )
    print(
        f"Exported {len(result['json_files'])} JSON files and {len(result['figures'])} figures."
    )


if __name__ == "__main__":
    main()
