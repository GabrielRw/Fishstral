"""FastAPI backend serving real Fishstral evaluation outputs and figures."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import platform
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DATA_DIR = REPO_ROOT / "web" / "public" / "data"
WEB_FIGURES_DIR = REPO_ROOT / "web" / "public" / "figures"
WEB_VIDEOS_DIR = REPO_ROOT / "web" / "public" / "videos"
RESULTS_DIR = REPO_ROOT / "results"
REPORTS_DIR = REPO_ROOT / "reports"
REPORTS_FIGURES_DIR = REPORTS_DIR / "figures"
DATA_DIR = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "configs" / "benchmark.yaml"

SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.png$")
SAFE_VIDEO_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.mp4$")
ALLOWED_DATASETS = {"gifas", "preore", "royer", "preore_20min", "iot_5min"}
DATASET_RESOURCE_FILES = {
    "summary": "summary.json",
    "metrics": "metrics.json",
    "forecast": "forecast_series.json",
    "audit": "audit.json",
}

app = FastAPI(
    title="Fishstral API",
    description="Real evaluation bundles and figures for Fishstral oxygen forecasting.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)


def _clean_value(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_value(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _read_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            return _clean_value(json.load(handle))
    except (OSError, json.JSONDecodeError):
        return None


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            parsed: dict[str, Any] = {}
            for key, value in row.items():
                if value is None or value == "":
                    parsed[key] = None
                    continue
                try:
                    num = float(value)
                    if math.isfinite(num):
                        parsed[key] = int(num) if value.strip().isdigit() else num
                    else:
                        parsed[key] = None
                except ValueError:
                    parsed[key] = value
            rows.append(parsed)
    return rows


def _read_yaml_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        import yaml

        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        return _clean_value(data) if isinstance(data, dict) else {}
    except Exception:
        return {}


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
        "uvicorn",
        "pytest",
    ]
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _available_figures() -> list[str]:
    names: set[str] = set()
    for folder in (REPORTS_FIGURES_DIR, WEB_FIGURES_DIR):
        if folder.is_dir():
            for entry in folder.glob("*.png"):
                if SAFE_FILENAME_RE.match(entry.name):
                    names.add(entry.name)
    return sorted(names)


def _pending_payload(name: str, detail: str) -> dict[str, Any]:
    return {
        "status": "pending",
        "resource": name,
        "message": detail,
    }


def _read_text_if_exists(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _build_live_summary() -> dict[str, Any] | None:
    decision = _read_json(RESULTS_DIR / "decision_summary.json")
    if not isinstance(decision, dict):
        return None
    memo_text = _read_text_if_exists(REPORTS_DIR / "decision_memo.md")
    vision = _read_json(RESULTS_DIR / "vision_summary.json")
    return {
        "source": "live_results",
        "oxygen_unit": decision.get("oxygen_unit", "pct_sat"),
        "primary_horizon_h": decision.get("primary_horizon_h", 1),
        "horizons": decision.get("horizons", [1, 3, 6, 12, 24]),
        "primary_decision": decision.get("primary_decision", {}),
        "split_boundaries": decision.get("split_boundaries", {}),
        "embargo_check": decision.get("embargo_check", {}),
        "low_oxygen_threshold": decision.get("low_oxygen_threshold"),
        "early_warning_episode_count": (decision.get("early_warning") or {}).get("episode_count"),
        "early_warning_scarcity": (decision.get("early_warning") or {}).get("episode_scarcity"),
        "vision_status": (
            vision.get("mistral_vision_api_benchmark", {}).get("status", "available")
            if isinstance(vision, dict)
            else "not_available"
        ),
        "figures": _available_figures(),
        "decision_memo_markdown": memo_text,
    }


def _build_live_metrics() -> dict[str, Any] | None:
    metrics_rows = _read_csv_rows(RESULTS_DIR / "metrics.csv")
    weekly_rows = _read_csv_rows(RESULTS_DIR / "weekly_metrics.csv")
    decision = _read_json(RESULTS_DIR / "decision_summary.json")
    if not metrics_rows and not weekly_rows and not isinstance(decision, dict):
        return None
    dec = decision if isinstance(decision, dict) else {}
    return {
        "source": "live_results",
        "oxygen_unit": dec.get("oxygen_unit", "pct_sat"),
        "horizons": dec.get("horizons", [1, 3, 6, 12, 24]),
        "metrics": metrics_rows,
        "weekly_metrics": weekly_rows,
        "comparisons": dec.get("comparisons", []),
        "early_warning": dec.get("early_warning", {}),
        "missing_sonar_diagnostic": dec.get("missing_sonar_diagnostic"),
    }


def _build_live_vision() -> dict[str, Any] | None:
    vision = _read_json(RESULTS_DIR / "vision_summary.json")
    if not isinstance(vision, dict):
        return None
    activity_rows = _read_csv_rows(RESULTS_DIR / "vision_activity.csv")
    result = dict(vision)
    result["source"] = "live_results"
    if activity_rows:
        result["activity_rows"] = len(activity_rows)
        result["activity_preview"] = activity_rows[:120]
    return result


def _build_live_provenance() -> dict[str, Any]:
    data_manifest = _read_csv_rows(DATA_DIR / "manifest.csv")
    vision_manifest = _read_csv_rows(DATA_DIR / "vision_manifest.csv")
    config = _read_yaml_safe(CONFIG_PATH)
    model_cfg = config.get("timestral") or config.get("model") or {}
    return {
        "source": "live_results",
        "data_manifest_count": len(data_manifest),
        "data_manifest": data_manifest,
        "vision_manifest_count": len(vision_manifest),
        "vision_manifest": vision_manifest,
        "benchmark_config": {
            "model_repo": model_cfg.get("model_repo") or model_cfg.get("repo_id"),
            "model_revision_sha": model_cfg.get("revision") or model_cfg.get("revision_sha"),
            "device": model_cfg.get("device"),
            "context_window": model_cfg.get("context_window"),
            "horizons": (config.get("benchmark") or {}).get("horizons_h") or config.get("horizons"),
            "splits": (config.get("benchmark") or {}).get("split_fractions")
            or config.get("splits"),
            "seeds": (config.get("benchmark") or {}).get("seed") or config.get("seeds"),
        },
        "package_versions": _collect_package_versions(),
    }


def _build_live_audit() -> dict[str, Any] | None:
    decision = _read_json(RESULTS_DIR / "decision_summary.json")
    audit_md = _read_text_if_exists(REPORTS_DIR / "audit.md")
    if not isinstance(decision, dict) and audit_md is None:
        return None
    dec = decision if isinstance(decision, dict) else {}
    return {
        "source": "live_results",
        "oxygen_unit": dec.get("oxygen_unit", "pct_sat"),
        "split_boundaries": dec.get("split_boundaries", {}),
        "low_oxygen_threshold": dec.get("low_oxygen_threshold"),
        "missing_sonar_diagnostic": dec.get("missing_sonar_diagnostic"),
        "audit_markdown": audit_md,
    }


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    """Return API availability and readiness of each exported dataset."""
    dataset_status = {
        ds: {
            res: (WEB_DATA_DIR / ds / filename).is_file()
            for res, filename in DATASET_RESOURCE_FILES.items()
        }
        for ds in sorted(ALLOWED_DATASETS)
    }
    resources = {
        "summary": (WEB_DATA_DIR / "summary.json").is_file()
        or (RESULTS_DIR / "decision_summary.json").is_file(),
        "metrics": (WEB_DATA_DIR / "metrics.json").is_file()
        or (RESULTS_DIR / "metrics.csv").is_file(),
        "forecast": (WEB_DATA_DIR / "forecast_series.json").is_file(),
        "audit": (WEB_DATA_DIR / "audit.json").is_file() or (REPORTS_DIR / "audit.md").is_file(),
        "vision": (WEB_DATA_DIR / "vision.json").is_file()
        or (RESULTS_DIR / "vision_summary.json").is_file(),
        "provenance": (WEB_DATA_DIR / "provenance.json").is_file()
        or (DATA_DIR / "manifest.csv").is_file(),
        "datasets": (WEB_DATA_DIR / "datasets.json").is_file(),
        "pilot_protocol": (WEB_DATA_DIR / "pilot_protocol.json").is_file(),
        "aeration_replay": (WEB_DATA_DIR / "aeration_replay.json").is_file()
        or (RESULTS_DIR / "aeration_replay.json").is_file(),
        "track2_camera": (WEB_DATA_DIR / "track2_camera.json").is_file(),
        "timestral_ops": (WEB_DATA_DIR / "timestral_ops.json").is_file(),
        "conformal_trigger": (WEB_DATA_DIR / "conformal_trigger.json").is_file()
        or (RESULTS_DIR / "conformal_trigger_summary.json").is_file(),
        "yolo_v2": (WEB_DATA_DIR / "yolo_v2.json").is_file()
        or (RESULTS_DIR / "yolo_v2_summary.json").is_file(),
        "safety_supervisor": (WEB_DATA_DIR / "safety_supervisor.json").is_file()
        or (RESULTS_DIR / "safety_supervisor_summary.json").is_file(),
        "virtual_probe": (WEB_DATA_DIR / "virtual_probe.json").is_file()
        or (RESULTS_DIR / "virtual_probe_summary.json").is_file(),
        "mpc_benchmark": (WEB_DATA_DIR / "mpc_benchmark.json").is_file()
        or (RESULTS_DIR / "mpc_benchmark_summary.json").is_file(),
        "external_validation": (WEB_DATA_DIR / "external_validation.json").is_file()
        or (RESULTS_DIR / "external_validation_summary.json").is_file(),
    }
    return {
        "status": "ok",
        "service": "fishstral",
        "resources": resources,
        "dataset_bundles": dataset_status,
        "figures": _available_figures(),
    }


@app.get("/api/datasets")
def get_datasets() -> dict[str, Any]:
    """Return multi dataset index and overlap audit metadata."""
    data = _read_json(WEB_DATA_DIR / "datasets.json")
    if isinstance(data, dict):
        return data
    return _pending_payload(
        "datasets",
        "Multi dataset index has not been exported yet.",
    )


@app.get("/api/datasets/{dataset_id}/{resource}")
def get_dataset_resource(dataset_id: str, resource: str) -> dict[str, Any]:
    """Safely serve exported JSON bundles for all five benchmark datasets."""
    if dataset_id not in ALLOWED_DATASETS:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    filename = DATASET_RESOURCE_FILES.get(resource)
    if filename is None:
        raise HTTPException(status_code=404, detail="Resource not found.")

    base_dir = (WEB_DATA_DIR / dataset_id).resolve()
    candidate = (base_dir / filename).resolve()
    if candidate.parent != base_dir or candidate.name != filename:
        raise HTTPException(status_code=404, detail="Resource not found.")

    data = _read_json(candidate)
    if not isinstance(data, dict):
        raise HTTPException(status_code=404, detail="Exported dataset bundle not found.")

    if resource == "summary":
        memo_text = _read_text_if_exists(REPORTS_DIR / "decision_memo.md")
        if memo_text and "decision_memo_markdown" not in data:
            data["decision_memo_markdown"] = memo_text
    if dataset_id == "gifas" and resource == "audit":
        audit_md = _read_text_if_exists(REPORTS_DIR / "audit.md")
        if audit_md and "audit_markdown" not in data:
            data["audit_markdown"] = audit_md
    return data


@app.get("/api/pilot-protocol")
def get_pilot_protocol() -> dict[str, Any]:
    """Return Dual Track French rainbow trout raceway passive pilot protocol."""
    data = _read_json(WEB_DATA_DIR / "pilot_protocol.json")
    if isinstance(data, dict):
        return data
    return _pending_payload(
        "pilot_protocol",
        "Pilot protocol bundle has not been exported yet.",
    )


@app.get("/api/aeration-replay")
def get_aeration_replay() -> dict[str, Any]:
    """Return offline proactive aeration trigger replay bundle."""
    data = _read_json(WEB_DATA_DIR / "aeration_replay.json")
    if isinstance(data, dict):
        return data
    live = _read_json(RESULTS_DIR / "aeration_replay.json")
    if isinstance(live, dict):
        return live
    return _pending_payload(
        "aeration_replay",
        "Offline aeration replay bundle has not been exported yet.",
    )


@app.get("/api/track2-camera")
def get_track2_camera() -> dict[str, Any]:
    """Return Track 2 camera intelligence bundle covering feeding, continuous tracking, and detector benchmarks."""
    data = _read_json(WEB_DATA_DIR / "track2_camera.json")
    if isinstance(data, dict):
        return data
    return _pending_payload(
        "track2_camera",
        "Track 2 camera intelligence bundle has not been exported yet.",
    )


@app.get("/api/timestral-ops")
def get_timestral_ops() -> dict[str, Any]:
    """Return Timestral Ops evaluation bundle covering event classification, temporal feeding, and offline imputation."""
    data = _read_json(WEB_DATA_DIR / "timestral_ops.json")
    if isinstance(data, dict):
        return data
    return _pending_payload(
        "timestral_ops",
        "Timestral Ops bundle has not been exported yet.",
    )


@app.get("/api/conformal-trigger")
def get_conformal_trigger() -> dict[str, Any]:
    """Return split CQR calibration, blend checks, and offline Pareto trigger frontier."""
    data = _read_json(WEB_DATA_DIR / "conformal_trigger.json")
    if isinstance(data, dict):
        return data
    live = _read_json(RESULTS_DIR / "conformal_trigger_summary.json")
    if isinstance(live, dict):
        return live
    return _pending_payload(
        "conformal_trigger",
        "Conformal trigger frontier bundle has not been exported yet.",
    )


@app.get("/api/yolo-v2")
def get_yolo_v2() -> dict[str, Any]:
    """Return multi source YOLOv8n v2 benchmark and zero leakage audit bundle."""
    data = _read_json(WEB_DATA_DIR / "yolo_v2.json")
    if isinstance(data, dict):
        return data
    live = _read_json(RESULTS_DIR / "yolo_v2_summary.json")
    if isinstance(live, dict):
        return live
    return _pending_payload(
        "yolo_v2",
        "YOLOv8n v2 benchmark bundle has not been exported yet.",
    )


@app.get("/api/safety-supervisor")
def get_safety_supervisor() -> dict[str, Any]:
    """Return the offline replay safety supervisor benchmark and Oman 1 min ops ablation bundle."""
    data = _read_json(WEB_DATA_DIR / "safety_supervisor.json")
    if isinstance(data, dict):
        return data
    live = _read_json(RESULTS_DIR / "safety_supervisor_summary.json")
    if isinstance(live, dict):
        return live
    return _pending_payload(
        "safety_supervisor",
        "Safety supervisor bundle has not been exported yet.",
    )


@app.get("/api/virtual-probe")
def get_virtual_probe() -> dict[str, Any]:
    """Return the physics mass balance virtual third probe, 2oo3 PLC, and Modbus map bundle."""
    data = _read_json(WEB_DATA_DIR / "virtual_probe.json")
    if isinstance(data, dict):
        return data
    live = _read_json(RESULTS_DIR / "virtual_probe_summary.json")
    if isinstance(live, dict):
        return live
    return _pending_payload(
        "virtual_probe",
        "Virtual probe bundle has not been exported yet.",
    )


@app.get("/api/mpc-benchmark")
def get_mpc_benchmark() -> dict[str, Any]:
    """Return the closed loop Industrial PID versus Fishstral Conformal MPC simulation bundle."""
    data = _read_json(WEB_DATA_DIR / "mpc_benchmark.json")
    if isinstance(data, dict):
        return data
    live = _read_json(RESULTS_DIR / "mpc_benchmark_summary.json")
    if isinstance(live, dict):
        return live
    return _pending_payload(
        "mpc_benchmark",
        "MPC benchmark bundle has not been exported yet.",
    )


@app.get("/api/external-validation")
def get_external_validation() -> dict[str, Any]:
    """Return the free public external dataset validation and forensic audit bundle."""
    data = _read_json(WEB_DATA_DIR / "external_validation.json")
    if isinstance(data, dict):
        return data
    live = _read_json(RESULTS_DIR / "external_validation_summary.json")
    if isinstance(live, dict):
        return live
    return _pending_payload(
        "external_validation",
        "External validation bundle has not been exported yet.",
    )


@app.get("/api/summary")
def get_summary() -> dict[str, Any]:
    """Return verdict summary and optional decision memo text."""
    data = _read_json(WEB_DATA_DIR / "summary.json")
    if isinstance(data, dict):
        memo_text = _read_text_if_exists(REPORTS_DIR / "decision_memo.md")
        if memo_text and "decision_memo_markdown" not in data:
            data["decision_memo_markdown"] = memo_text
        return data
    live = _build_live_summary()
    if live is not None:
        return live
    return _pending_payload(
        "summary",
        "Forecast evaluation summary has not been exported yet.",
    )


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    """Return horizon metrics, weekly comparisons, and early warning diagnostics."""
    data = _read_json(WEB_DATA_DIR / "metrics.json")
    if isinstance(data, dict):
        return data
    live = _build_live_metrics()
    if live is not None:
        return live
    return _pending_payload(
        "metrics",
        "Benchmark metrics have not been exported yet.",
    )


@app.get("/api/forecast")
def get_forecast() -> dict[str, Any]:
    """Return test split hourly forecast series and quantile envelopes."""
    data = _read_json(WEB_DATA_DIR / "forecast_series.json")
    if isinstance(data, dict):
        return data
    return _pending_payload(
        "forecast",
        "Forecast series JSON has not been exported yet.",
    )


@app.get("/api/audit")
def get_audit() -> dict[str, Any]:
    """Return GIFAS sensor and sonar data audit bundle."""
    data = _read_json(WEB_DATA_DIR / "audit.json")
    if isinstance(data, dict):
        audit_md = _read_text_if_exists(REPORTS_DIR / "audit.md")
        if audit_md and "audit_markdown" not in data:
            data["audit_markdown"] = audit_md
        return data
    live = _build_live_audit()
    if live is not None:
        return live
    return _pending_payload(
        "audit",
        "Data audit summary has not been generated yet.",
    )


@app.get("/api/vision")
def get_vision() -> dict[str, Any]:
    """Return BoostCompTrack vision benchmark and Mistral model audit."""
    data = _read_json(WEB_DATA_DIR / "vision.json")
    if isinstance(data, dict):
        return data
    live = _build_live_vision()
    if live is not None:
        return live
    return _pending_payload(
        "vision",
        "Vision benchmark summary has not been generated yet.",
    )


@app.get("/api/provenance")
def get_provenance() -> dict[str, Any]:
    """Return file manifests, pinned model config, and package versions."""
    data = _read_json(WEB_DATA_DIR / "provenance.json")
    if isinstance(data, dict):
        return data
    return _build_live_provenance()


@app.get("/api/figures/{name}")
def get_figure(name: str) -> FileResponse:
    """Safely serve PNG figures from reports/figures or web/public/figures."""
    if "/" in name or "\\" in name or ".." in name or not SAFE_FILENAME_RE.match(name):
        raise HTTPException(status_code=400, detail="Invalid figure filename.")
    if Path(name).name != name:
        raise HTTPException(status_code=400, detail="Invalid figure filename.")

    for base_dir in (REPORTS_FIGURES_DIR, WEB_FIGURES_DIR):
        resolved_base = base_dir.resolve()
        candidate = (resolved_base / name).resolve()
        if candidate.parent != resolved_base:
            raise HTTPException(status_code=400, detail="Invalid figure path.")
        if candidate.is_file():
            return FileResponse(candidate, media_type="image/png")

    raise HTTPException(status_code=404, detail="Figure not found.")


@app.get("/api/videos/{name}")
def get_video(name: str) -> FileResponse:
    """Safely serve MP4 demo videos from web/public/videos."""
    if "/" in name or "\\" in name or ".." in name or not SAFE_VIDEO_FILENAME_RE.match(name):
        raise HTTPException(status_code=400, detail="Invalid video filename.")
    if Path(name).name != name:
        raise HTTPException(status_code=400, detail="Invalid video filename.")

    resolved_base = WEB_VIDEOS_DIR.resolve()
    candidate = (resolved_base / name).resolve()
    if candidate.parent != resolved_base:
        raise HTTPException(status_code=400, detail="Invalid video path.")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Video not found.")

    return FileResponse(candidate, media_type="video/mp4")
