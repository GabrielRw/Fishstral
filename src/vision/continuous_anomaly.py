"""Continuous school level tracking and causal anomaly detection pipeline.

Downloads or reads the real continuous 40 second BoostCompTrack underwater
salmon cage video (Zenodo 16880877, Korsneset_Merd07_22228352), runs the
existing fine tuned YOLOv8n detector + ByteTrack + raceway feature extractor
at 5 fps uniform sampling, aggregates per second school signals, fits a
strictly causal anomaly detector on the first half baseline (seconds 0 to 19),
evaluates untouched on the second half normal stream (seconds 20 to 39), and
executes an explicitly labeled offline controlled fault injection sensitivity
check (is_offline_fault_injection: true) starting at second 26.

Never pairs this video with GIFAS or Preore water quality sensor logs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.vision.bytetrack import ByteTrackConfig, ByteTracker
from src.vision.detector_tracker import YOLODetectorConfig, YOLOFishDetector
from src.vision.raceway_features import extract_raceway_features

REPO_ROOT = Path(__file__).resolve().parents[2]
VIDEO_FILENAME = (
    "20240508_121121_1715170281739114875_Korsneset_Merd07_22228352_"
    "B2Ave_cAIge.avi-0000_00h02m40s_00h00m40s_win.avi"
)
VIDEO_PATH = REPO_ROOT / "data" / "raw" / "vision" / "continuous" / VIDEO_FILENAME
VIDEO_URL_WEB = f"https://zenodo.org/records/16880877/files/{VIDEO_FILENAME}?download=1"
VIDEO_URL_API = f"https://zenodo.org/api/records/16880877/files/{VIDEO_FILENAME}/content"
EXPECTED_MD5 = "65768e42ecd754662f1e3451dfdf44da"
DATASET_DOI = "10.5281/zenodo.16880877"
DATASET_LICENSE = "cc-by-4.0"

WEIGHTS_PATH = (
    REPO_ROOT
    / "data"
    / "raw"
    / "vision"
    / "yolo_cs_train"
    / "runs"
    / "salmon_yolov8n"
    / "weights"
    / "best.pt"
)
MANIFEST_CSV = REPO_ROOT / "data" / "continuous_video_manifest.csv"
TRACKS_CSV = REPO_ROOT / "results" / "continuous_tracks.csv"
SUMMARY_JSON = REPO_ROOT / "results" / "anomaly_summary.json"
TIMELINE_FIG = REPO_ROOT / "reports" / "figures" / "continuous_school_timeline.png"
SENSITIVITY_FIG = REPO_ROOT / "reports" / "figures" / "anomaly_sensitivity.png"

SAMPLE_FPS = 5.0
BASELINE_END_SEC = 20  # seconds 0..19 fit, seconds 20..39 untouched evaluation
INJECTION_ONSET_SEC = 26  # seconds 20..25 clean pre injection, 26..39 injected

# Consistent operating parameters validated in results/vision_summary.json
YOLO_IMGSZ = 640
YOLO_CONF_HIGH = 0.35
YOLO_CONF_LOW = 0.10
YOLO_NMS_IOU = 0.50
YOLO_MAX_DET = 300

FEATURE_COLS = [
    "active_tracks_mean",
    "optical_flow_mean_px",
    "optical_flow_p95_px",
    "surface_zone_share",
    "inlet_crowding_index",
    "spatial_entropy",
    "school_dispersion_norm",
]

# Physical minimum scales prevent division blowup when a feature has near zero MAD
FEATURE_MIN_SCALES = {
    "visible_count_mean": 1.0,
    "active_tracks_mean": 1.0,
    "optical_flow_mean_px": 0.5,
    "optical_flow_p95_px": 1.0,
    "surface_zone_share": 0.03,
    "inlet_crowding_index": 0.05,
    "spatial_entropy": 0.02,
    "school_dispersion_norm": 0.005,
}

# Classic Iglewicz and Hoaglin modified z score threshold
MAD_Z_THRESHOLD = 3.5
MAD_SCALE_FACTOR = 1.4826


def compute_hashes(path: Path) -> tuple[str, str, int]:
    md5_h = hashlib.md5()
    sha256_h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            md5_h.update(chunk)
            sha256_h.update(chunk)
            size += len(chunk)
    return md5_h.hexdigest(), sha256_h.hexdigest(), size


def write_video_manifest(
    video_path: Path,
    md5_hex: str,
    sha256_hex: str,
    size_bytes: int,
    native_fps: float,
    native_frames: int,
    width: int,
    height: int,
    duration_s: float,
) -> None:
    MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "file_name",
        "local_path",
        "source_name",
        "source_url",
        "doi",
        "version",
        "retrieved_utc",
        "license",
        "size_bytes",
        "md5",
        "sha256",
        "kind",
        "restrictions",
        "notes",
    ]
    rel_path = str(video_path.relative_to(REPO_ROOT))
    retrieved_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    notes = (
        f"BoostCompTrack continuous 40s underwater salmon cage clip; "
        f"MD5 verified against {EXPECTED_MD5}; "
        f"{width}x{height}, {native_fps:.3f} fps, {native_frames} frames ({duration_s:.2f}s); "
        f"retrieved via Zenodo API content endpoint ({VIDEO_URL_API}); "
        f"never paired with GIFAS or Preore water logs"
    )
    row = {
        "file_name": video_path.name,
        "local_path": rel_path,
        "source_name": "BoostCompTrack continuous Korsneset Merd07 40s clip",
        "source_url": VIDEO_URL_WEB,
        "doi": DATASET_DOI,
        "version": "1",
        "retrieved_utc": retrieved_utc,
        "license": DATASET_LICENSE,
        "size_bytes": size_bytes,
        "md5": md5_hex,
        "sha256": sha256_hex,
        "kind": "video",
        "restrictions": "open access, cc-by-4.0 license, attribution required",
        "notes": notes,
    }
    with MANIFEST_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)


def run_continuous_tracking(video_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS))
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if native_fps <= 0.0:
        cap.release()
        raise RuntimeError(f"Invalid native FPS reported by OpenCV: {native_fps}")

    reported_duration_s = reported_frames / native_fps if reported_frames > 0 else 40.0
    n_target = max(1, int(math.floor(reported_duration_s * SAMPLE_FPS)))
    target_indices: list[tuple[int, float]] = []
    for k in range(n_target):
        t_s = k / SAMPLE_FPS
        frame_idx = int(round(t_s * native_fps))
        if reported_frames > 0:
            frame_idx = min(frame_idx, reported_frames - 1)
        if not target_indices or frame_idx > target_indices[-1][0]:
            target_indices.append((frame_idx, t_s))

    target_map = {idx: t_s for idx, t_s in target_indices}
    max_target_idx = target_indices[-1][0]

    # Configure detector and ByteTrack identically to validated vision_summary.json
    yolo_cfg = YOLODetectorConfig(
        weights_path=str(WEIGHTS_PATH),
        imgsz=YOLO_IMGSZ,
        conf_threshold=YOLO_CONF_HIGH,
        nms_iou_threshold=YOLO_NMS_IOU,
        max_detections_per_frame=YOLO_MAX_DET,
        device="mps",
    )
    bt_cfg = ByteTrackConfig(
        track_high_thresh=YOLO_CONF_HIGH,
        track_low_thresh=YOLO_CONF_LOW,
        new_track_thresh=YOLO_CONF_HIGH,
        match_thresh_high=0.25,
        match_thresh_low=0.15,
        match_thresh_unconfirmed=0.30,
        track_buffer=3,
        min_hits=1,
        fuse_score=True,
    )

    detector = YOLOFishDetector(yolo_cfg)
    tracker = ByteTracker(bt_cfg)

    # Read frame 0 once for model warmup (excluded from timed steady state latency)
    ret0, first_frame = cap.read()
    if not ret0 or first_frame is None:
        cap.release()
        raise RuntimeError(f"Could not decode first frame from {video_path}")
    detector.detect(first_frame, conf_override=bt_cfg.track_low_thresh)

    frame_rows: list[dict[str, Any]] = []
    lat_detect: list[float] = []
    lat_track: list[float] = []
    lat_feat: list[float] = []
    lat_total: list[float] = []
    confirmed_ids: set[int] = set()
    tentative_ids: set[int] = set()

    prev_bgr: np.ndarray | None = None
    decoded_idx = 0
    curr_frame: np.ndarray | None = first_frame
    eof = False

    while not eof and decoded_idx <= max_target_idx:
        if decoded_idx in target_map and curr_frame is not None:
            t_s = target_map[decoded_idx]
            second_idx = int(math.floor(t_s + 1e-9))

            t0 = time.perf_counter()
            boxes, scores, _ = detector.detect(curr_frame, conf_override=bt_cfg.track_low_thresh)
            t1 = time.perf_counter()

            tracks, mean_motion_px = tracker.update(boxes, scores)
            t2 = time.perf_counter()

            for trk in tracks:
                if trk["state"] == "confirmed":
                    confirmed_ids.add(int(trk["track_id"]))
                else:
                    tentative_ids.add(int(trk["track_id"]))
            for t in tracker._unconfirmed_tracks:
                tentative_ids.add(int(t.track_id))

            visible_count = int(np.sum(scores >= bt_cfg.track_high_thresh))
            raw_det_count = int(len(scores))
            active_tracks = len(tracks)

            if active_tracks > 0:
                feat_boxes = np.vstack([t["box_xyxy"] for t in tracks]).astype(np.float32)
            else:
                feat_boxes = np.zeros((0, 4), dtype=np.float32)

            feats = extract_raceway_features(
                boxes_xyxy=feat_boxes,
                curr_bgr=curr_frame,
                prev_bgr=prev_bgr,
                optical_flow_max_dim=640,
            )
            t3 = time.perf_counter()

            det_ms = (t1 - t0) * 1000.0
            trk_ms = (t2 - t1) * 1000.0
            fea_ms = (t3 - t2) * 1000.0
            tot_ms = (t3 - t0) * 1000.0

            lat_detect.append(det_ms)
            lat_track.append(trk_ms)
            lat_feat.append(fea_ms)
            lat_total.append(tot_ms)

            frame_rows.append(
                {
                    "sample_idx": len(frame_rows),
                    "native_frame_idx": decoded_idx,
                    "time_s": round(t_s, 3),
                    "second_idx": second_idx,
                    "visible_count": visible_count,
                    "raw_low_plus_high_count": raw_det_count,
                    "active_tracks": active_tracks,
                    "mean_track_motion_px": mean_motion_px,
                    "optical_flow_mean_px": feats["optical_flow_mean_px"],
                    "optical_flow_p95_px": feats["optical_flow_p95_px"],
                    "surface_zone_share": feats["surface_zone_share"],
                    "inlet_crowding_index": feats["inlet_crowding_index"],
                    "spatial_entropy": feats["spatial_entropy"],
                    "school_dispersion_norm": feats["school_dispersion_norm"],
                    "detect_ms": det_ms,
                    "track_ms": trk_ms,
                    "features_ms": fea_ms,
                    "total_ms": tot_ms,
                }
            )
            prev_bgr = curr_frame.copy()

            if len(frame_rows) % 25 == 0:
                print(
                    f"  processed {len(frame_rows)}/{len(target_indices)} frames "
                    f"(t={t_s:.1f}s, visible={visible_count}, active={active_tracks}, "
                    f"flow={feats['optical_flow_mean_px']}, total={tot_ms:.1f} ms)"
                )

        if decoded_idx >= max_target_idx:
            break
        ret, next_frame = cap.read()
        if not ret or next_frame is None:
            eof = True
        else:
            curr_frame = next_frame
            decoded_idx += 1

    cap.release()

    bt_stats = tracker.get_stats()
    actual_duration_s = (
        (frame_rows[-1]["native_frame_idx"] + 1) / native_fps if frame_rows else reported_duration_s
    )
    active_counts = [r["active_tracks"] for r in frame_rows]
    visible_counts = [r["visible_count"] for r in frame_rows]
    mean_len_frames = float(bt_stats["mean_track_len_frames"])
    max_len_frames = int(bt_stats["max_track_len_frames"])

    def _lat_summary(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"mean": 0.0, "std": 0.0, "median": 0.0, "p95": 0.0}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 2),
            "std": round(float(np.std(arr)), 2),
            "median": round(float(np.median(arr)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
        }

    tracking_summary = {
        "video": {
            "file_name": video_path.name,
            "resolution_width": width,
            "resolution_height": height,
            "native_fps": round(native_fps, 4),
            "reported_native_frames": reported_frames,
            "reported_duration_s": round(reported_duration_s, 3),
            "effective_duration_s": round(actual_duration_s, 3),
            "sample_fps": SAMPLE_FPS,
            "frame_spacing_s": round(1.0 / SAMPLE_FPS, 3),
            "total_frames_processed": len(frame_rows),
        },
        "detector_config": {
            **yolo_cfg.to_dict(),
            "resolved_device": detector.device,
        },
        "bytetrack_config": bt_cfg.to_dict(),
        "tracking_metrics": {
            "visible_count_mean": round(float(np.mean(visible_counts)), 2)
            if visible_counts
            else 0.0,
            "visible_count_max": int(max(visible_counts)) if visible_counts else 0,
            "active_tracks_mean": round(float(np.mean(active_counts)), 2) if active_counts else 0.0,
            "active_tracks_max": int(max(active_counts)) if active_counts else 0,
            "total_tracks_created": int(bt_stats["total_tracks_created"]),
            "total_tracks_removed": int(bt_stats["total_tracks_removed"]),
            "unique_confirmed_tracks": len(confirmed_ids),
            "unique_tentative_tracks": len(tentative_ids - confirmed_ids),
            "mean_track_len_frames": mean_len_frames,
            "max_track_len_frames": max_len_frames,
            "mean_track_duration_s": round(mean_len_frames / SAMPLE_FPS, 3),
            "max_track_duration_s": round(max_len_frames / SAMPLE_FPS, 3),
            "stage1_matches": int(bt_stats["stage1_matches"]),
            "stage2_recoveries": int(bt_stats["stage2_recoveries"]),
            "unconfirmed_matches": int(bt_stats["unconfirmed_matches"]),
            "stage2_recovery_share": round(
                float(bt_stats["stage2_recoveries"])
                / float(max(1, bt_stats["stage1_matches"] + bt_stats["stage2_recoveries"])),
                4,
            ),
        },
        "latency_ms_per_frame": {
            "detect_ms": _lat_summary(lat_detect),
            "track_ms": _lat_summary(lat_track),
            "features_ms": _lat_summary(lat_feat),
            "total_ms": _lat_summary(lat_total),
            "effective_fps": round(1000.0 / float(np.mean(lat_total)), 2) if lat_total else 0.0,
        },
    }
    return frame_rows, tracking_summary


def aggregate_per_second(frame_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_sec: dict[int, list[dict[str, Any]]] = {}
    for r in frame_rows:
        sec = int(r["second_idx"])
        by_sec.setdefault(sec, []).append(r)

    sec_rows: list[dict[str, Any]] = []
    agg_keys = [
        "optical_flow_mean_px",
        "optical_flow_p95_px",
        "surface_zone_share",
        "inlet_crowding_index",
        "spatial_entropy",
        "school_dispersion_norm",
    ]
    for sec in sorted(by_sec.keys()):
        bucket = by_sec[sec]
        rec: dict[str, Any] = {
            "second_idx": sec,
            "time_s": float(sec),
            "n_frames": len(bucket),
            "visible_count_mean": round(float(np.mean([r["visible_count"] for r in bucket])), 4),
            "active_tracks_mean": round(float(np.mean([r["active_tracks"] for r in bucket])), 4),
        }
        for k in agg_keys:
            vals = [float(r[k]) for r in bucket if r[k] is not None]
            rec[k] = round(float(np.mean(vals)), 4) if vals else None
        sec_rows.append(rec)

    # Backfill second 0 flow only if needed by carrying forward? No: frames 1..4 inside second 0
    # already have valid flow values at 5 fps! Assert no NaNs remain.
    for rec in sec_rows:
        for k in agg_keys:
            if rec[k] is None:
                raise ValueError(f"Missing aggregated feature {k} at second {rec['second_idx']}")
    return sec_rows


class CausalSchoolAnomalyDetector:
    """Strictly causal multivariate MAD z score + IsolationForest detector."""

    def __init__(self, feature_cols: list[str], mad_z_threshold: float = MAD_Z_THRESHOLD) -> None:
        self.feature_cols = list(feature_cols)
        self.mad_z_threshold = float(mad_z_threshold)
        self.medians_: np.ndarray | None = None
        self.raw_mads_: np.ndarray | None = None
        self.scales_: np.ndarray | None = None
        self.scaler_: StandardScaler | None = None
        self.isoforest_: IsolationForest | None = None
        self.if_baseline_max_: float = 0.5
        self.if_baseline_median_: float = 0.5
        self.if_threshold_: float = 0.65

    def _rows_to_matrix(self, rows: list[dict[str, Any]]) -> np.ndarray:
        return np.array(
            [[float(r[c]) for c in self.feature_cols] for r in rows],
            dtype=np.float64,
        )

    def fit(self, baseline_rows: list[dict[str, Any]]) -> dict[str, Any]:
        X_base = self._rows_to_matrix(baseline_rows)
        medians = np.median(X_base, axis=0)
        raw_mads = np.median(np.abs(X_base - medians), axis=0) * MAD_SCALE_FACTOR
        stds = np.std(X_base, axis=0)
        floors = np.array(
            [FEATURE_MIN_SCALES.get(c, 0.01) for c in self.feature_cols],
            dtype=np.float64,
        )
        scales = np.maximum(np.maximum(raw_mads, 0.25 * stds), floors)

        self.medians_ = medians
        self.raw_mads_ = raw_mads
        self.scales_ = scales

        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_base)

        self.isoforest_ = IsolationForest(
            n_estimators=200,
            contamination="auto",
            random_state=42,
        )
        self.isoforest_.fit(X_scaled)
        raw_if = -self.isoforest_.score_samples(X_scaled)
        self.if_baseline_median_ = float(np.median(raw_if))
        self.if_baseline_max_ = float(np.max(raw_if))
        if_iqr = float(np.percentile(raw_if, 75) - np.percentile(raw_if, 25))
        # Strictly causal threshold derived solely from baseline distribution
        self.if_threshold_ = float(
            max(self.if_baseline_max_ + 0.05, self.if_baseline_median_ + 3.5 * max(if_iqr, 0.02))
        )

        baseline_params = {}
        for i, col in enumerate(self.feature_cols):
            baseline_params[col] = {
                "median": round(float(medians[i]), 4),
                "raw_mad_scaled": round(float(raw_mads[i]), 4),
                "std": round(float(stds[i]), 4),
                "effective_scale": round(float(scales[i]), 4),
            }
        return {
            "feature_cols": self.feature_cols,
            "baseline_seconds": [
                int(baseline_rows[0]["second_idx"]),
                int(baseline_rows[-1]["second_idx"]),
            ],
            "n_baseline_seconds": len(baseline_rows),
            "mad_z_threshold": self.mad_z_threshold,
            "isoforest_seed": 42,
            "isoforest_n_estimators": 200,
            "isoforest_baseline_median": round(self.if_baseline_median_, 4),
            "isoforest_baseline_max": round(self.if_baseline_max_, 4),
            "isoforest_threshold": round(self.if_threshold_, 4),
            "anomaly_score_definition": (
                "max(mad_max_z / mad_z_threshold, isoforest_score / isoforest_threshold); "
                "alert triggered when anomaly_score >= 1.0"
            ),
            "baseline_feature_stats": baseline_params,
        }

    def score(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        assert self.medians_ is not None and self.scales_ is not None
        assert self.scaler_ is not None and self.isoforest_ is not None
        X = self._rows_to_matrix(rows)
        z_mat = np.abs(X - self.medians_) / self.scales_
        mad_max_z = np.max(z_mat, axis=1)
        dominant_idx = np.argmax(z_mat, axis=1)

        X_scaled = self.scaler_.transform(X)
        raw_if = -self.isoforest_.score_samples(X_scaled)

        out: list[dict[str, Any]] = []
        for i in range(len(rows)):
            mz = float(mad_max_z[i])
            if_s = float(raw_if[i])
            score = float(max(mz / self.mad_z_threshold, if_s / self.if_threshold_))
            alert = int(score >= 1.0)
            out.append(
                {
                    "second_idx": int(rows[i]["second_idx"]),
                    "mad_max_z": round(mz, 4),
                    "dominant_feature": self.feature_cols[int(dominant_idx[i])],
                    "isoforest_score": round(if_s, 4),
                    "anomaly_score": round(score, 4),
                    "alert": alert,
                }
            )
        return out


def inject_fault(
    clean_test_rows: list[dict[str, Any]],
    mode: str,
    onset_sec: int = INJECTION_ONSET_SEC,
) -> list[dict[str, Any]]:
    """Create an offline fault injected copy of the real normal test stream."""
    out = [dict(r) for r in clean_test_rows]
    for r in out:
        sec = int(r["second_idx"])
        if sec < onset_sec:
            continue
        elapsed = sec - onset_sec
        if mode == "sudden_freeze_lethargy":
            r["optical_flow_mean_px"] = round(float(r["optical_flow_mean_px"]) * 0.35, 4)
            r["optical_flow_p95_px"] = round(float(r["optical_flow_p95_px"]) * 0.35, 4)
        elif mode == "panic_burst_shock":
            r["optical_flow_mean_px"] = round(float(r["optical_flow_mean_px"]) * 2.80, 4)
            r["optical_flow_p95_px"] = round(float(r["optical_flow_p95_px"]) * 2.80, 4)
            r["spatial_entropy"] = round(
                float(np.clip(float(r["spatial_entropy"]) * 1.20, 0.0, 1.0)), 4
            )
        elif mode == "surface_crowding_ramp":
            ramp = min(1.0, float(elapsed + 1) / 5.0)
            r["surface_zone_share"] = round(
                float(np.clip(float(r["surface_zone_share"]) + 0.35 * ramp, 0.0, 1.0)),
                4,
            )
        elif mode == "inlet_piling_shift":
            r["inlet_crowding_index"] = round(
                float(np.clip(float(r["inlet_crowding_index"]) + 0.45, -1.0, 1.0)), 4
            )
        else:
            raise ValueError(f"Unknown fault mode: {mode}")
    return out


def plot_timeline(sec_rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t = np.array([r["time_s"] for r in sec_rows], dtype=np.float64)
    vis = np.array([r["visible_count_mean"] for r in sec_rows], dtype=np.float64)
    act = np.array([r["active_tracks_mean"] for r in sec_rows], dtype=np.float64)
    fl_m = np.array([r["optical_flow_mean_px"] for r in sec_rows], dtype=np.float64)
    fl_p = np.array([r["optical_flow_p95_px"] for r in sec_rows], dtype=np.float64)
    surf = np.array([r["surface_zone_share"] for r in sec_rows], dtype=np.float64)
    inlet = np.array([r["inlet_crowding_index"] for r in sec_rows], dtype=np.float64)
    entr = np.array([r["spatial_entropy"] for r in sec_rows], dtype=np.float64)
    disp = np.array([r["school_dispersion_norm"] for r in sec_rows], dtype=np.float64)
    anom = np.array([r["anomaly_score"] for r in sec_rows], dtype=np.float64)
    alerts = np.array([r["baseline_alert"] for r in sec_rows], dtype=int)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(5, 1, figsize=(11.8, 12.2), sharex=True)
    split_x = BASELINE_END_SEC - 0.5

    def _decorate(ax: plt.Axes) -> None:
        ax.axvspan(t[0] - 0.5, split_x, color="#e8f1f5", alpha=0.55, zorder=0)
        ax.axvline(split_x, color="#334155", linestyle="--", linewidth=1.2, zorder=2)
        ax.grid(True, linestyle=":", alpha=0.45)

    # Panel 1: counts
    _decorate(axes[0])
    axes[0].plot(t, vis, color="#0f766e", linewidth=2.0, label="Visible count (conf >= 0.35)")
    axes[0].plot(
        t, act, color="#2563eb", linewidth=1.8, linestyle="--", label="Active ByteTrack tracks"
    )
    axes[0].set_ylabel("Fish count")
    axes[0].set_ylim(0, max(float(np.max(act)), float(np.max(vis))) * 1.15)
    axes[0].legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        frameon=False,
        ncol=2,
        fontsize=8.8,
    )
    axes[0].text(
        9.5,
        axes[0].get_ylim()[1] * 1.06,
        "Baseline fit (0 to 19 s)",
        ha="center",
        va="bottom",
        fontsize=8.6,
        color="#0f172a",
        fontweight="bold",
        transform=axes[0].get_xaxis_transform(),
        clip_on=False,
    )
    axes[0].set_title("")

    # Clear region labels centered above top panel in axes fraction coordinates
    axes[0].texts[0].remove()
    axes[0].text(
        0.245,
        1.20,
        "Causal baseline fit (0 to 19 s)",
        ha="center",
        va="bottom",
        fontsize=8.9,
        color="#1e3a5f",
        fontweight="bold",
        transform=axes[0].transAxes,
    )
    axes[0].text(
        0.755,
        1.20,
        "Untouched normal evaluation (20 to 39 s)",
        ha="center",
        va="bottom",
        fontsize=8.9,
        color="#334155",
        fontweight="bold",
        transform=axes[0].transAxes,
    )

    # Panel 2: optical flow
    _decorate(axes[1])
    axes[1].plot(t, fl_m, color="#d97706", linewidth=2.0, label="Flow mean (px per 0.2 s step)")
    axes[1].plot(
        t,
        fl_p,
        color="#b91c1c",
        linewidth=1.6,
        linestyle="--",
        label="Flow p95 (px per 0.2 s step)",
    )
    axes[1].set_ylabel("Optical flow (px)")
    axes[1].set_ylim(0, float(np.max(fl_p)) * 1.12)
    axes[1].legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        frameon=False,
        ncol=2,
        fontsize=8.8,
    )

    # Panel 3: surface share and entropy
    _decorate(axes[2])
    axes[2].plot(t, surf, color="#0284c7", linewidth=2.0, label="Surface zone share (upper third)")
    axes[2].plot(
        t,
        entr,
        color="#7c3aed",
        linewidth=1.7,
        linestyle="--",
        label="Spatial entropy (3x3 normalized)",
    )
    axes[2].set_ylabel("Share / entropy")
    axes[2].set_ylim(0.25, 1.05)
    axes[2].legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        frameon=False,
        ncol=2,
        fontsize=8.8,
    )

    # Panel 4: inlet crowding and dispersion
    _decorate(axes[3])
    axes[3].plot(
        t, inlet, color="#be185d", linewidth=2.0, label="Inlet crowding index (left vs right)"
    )
    axes[3].axhline(0.0, color="#94a3b8", linewidth=0.9)
    axes[3].set_ylabel("Crowding index")
    axes[3].set_ylim(float(np.min(inlet)) - 0.12, float(np.max(inlet)) + 0.15)
    ax3b = axes[3].twinx()
    ax3b.spines["top"].set_visible(False)
    ax3b.plot(
        t, disp, color="#15803d", linewidth=1.6, linestyle=":", label="Dispersion norm (right axis)"
    )
    ax3b.set_ylabel("Dispersion norm", color="#15803d")
    ax3b.tick_params(axis="y", labelcolor="#15803d")
    lines1, labels1 = axes[3].get_legend_handles_labels()
    lines2, labels2 = ax3b.get_legend_handles_labels()
    axes[3].legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        frameon=False,
        ncol=2,
        fontsize=8.8,
    )

    # Panel 5: anomaly score
    _decorate(axes[4])
    axes[4].plot(t, anom, color="#1e293b", linewidth=2.0, label="Composite anomaly score")
    axes[4].axhline(
        1.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Alert threshold (1.0)"
    )
    alert_idx = np.where(alerts == 1)[0]
    if len(alert_idx) > 0:
        axes[4].scatter(
            t[alert_idx], anom[alert_idx], color="#dc2626", s=38, zorder=4, label="Flagged second"
        )
    axes[4].set_ylabel("Anomaly score")
    axes[4].set_xlabel("Video elapsed time (seconds)")
    axes[4].set_xlim(-0.5, t[-1] + 0.5)
    axes[4].set_ylim(0.5, float(np.max(anom)) * 1.12)
    axes[4].legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        frameon=False,
        ncol=3,
        fontsize=8.8,
    )

    fig.suptitle(
        "Continuous 40 s underwater salmon cage tracking and school signals (Korsneset Merd07, 5 fps)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.075, right=0.925, top=0.905, bottom=0.055, hspace=0.42)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity(
    clean_scores: list[dict[str, Any]],
    fault_curves: dict[str, list[dict[str, Any]]],
    fault_stats: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t = np.array([r["second_idx"] for r in clean_scores], dtype=np.float64)
    clean_y = np.array([r["anomaly_score"] for r in clean_scores], dtype=np.float64)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(11.4, 6.2))

    ax.axvspan(t[0] - 0.5, INJECTION_ONSET_SEC - 0.5, color="#f1f5f9", alpha=0.85, zorder=0)
    ax.axvline(
        INJECTION_ONSET_SEC - 0.5,
        color="#334155",
        linestyle="--",
        linewidth=1.4,
        label="Offline fault onset (26 s)",
    )
    ax.axhline(1.0, color="#dc2626", linestyle=":", linewidth=1.7, label="Alert threshold (1.0)")

    ax.plot(
        t,
        clean_y,
        color="#0f172a",
        linewidth=2.3,
        marker="o",
        markersize=3.6,
        label="Untouched normal baseline (20 to 39 s)",
    )

    palette = {
        "sudden_freeze_lethargy": ("#2563eb", "Sudden freeze lethargy (65% flow drop)"),
        "panic_burst_shock": ("#ea580c", "Panic burst shock (+180% flow, +20% entropy)"),
        "surface_crowding_ramp": ("#059669", "Surface crowding ramp (+0.35 over 5 s)"),
        "inlet_piling_shift": ("#9333ea", "Inlet piling shift (+0.45 crowding index)"),
    }
    for mode, (color, base_label) in palette.items():
        y = np.array([r["anomaly_score"] for r in fault_curves[mode]], dtype=np.float64)
        ch_delay = fault_stats[mode]["injected_channel_delay_s"]
        if ch_delay is None:
            delay_txt = "channel below threshold"
        else:
            delay_txt = f"channel delay {ch_delay} s"
        ax.plot(
            t,
            y,
            color=color,
            linewidth=2.0,
            marker="s",
            markersize=3.2,
            alpha=0.92,
            label=f"{base_label} ({delay_txt})",
        )

    ax.set_title(
        "Offline controlled fault injection sensitivity check\n"
        "(Copies of normal seconds 20 to 39 with perturbations at 26 s; not field hypoxia events)",
        fontsize=11.4,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Video elapsed time (seconds)")
    ax.set_ylabel("Causal composite anomaly score")
    ax.set_xlim(t[0] - 0.5, t[-1] + 0.5)
    ax.set_ylim(0.5, 4.85)
    ax.grid(True, linestyle=":", alpha=0.45)

    ax.text(
        22.5,
        4.62,
        "Clean pre injection\n(20 to 25 s)",
        ha="center",
        va="top",
        fontsize=8.7,
        color="#334155",
        fontweight="bold",
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        ncol=2,
        fontsize=8.7,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _load_sec_rows_from_csv(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            rec: dict[str, Any] = {}
            for k, v in raw.items():
                if k in ("second_idx", "n_frames", "baseline_alert"):
                    rec[k] = int(round(float(v)))
                else:
                    rec[k] = float(v)
            rows.append(rec)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous tracking and anomaly pipeline")
    parser.add_argument(
        "--reanalyze-only",
        action="store_true",
        help="Reuse results/continuous_tracks.csv and tracking metadata to recompute detector diagnostics and figures.",
    )
    args = parser.parse_args()

    if args.reanalyze_only:
        prev = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        md5_hex = prev["dataset"]["md5"]
        sha256_hex = prev["dataset"]["sha256"]
        size_bytes = prev["dataset"]["size_bytes"]
        tracking_summary = {
            "video": prev["video"],
            "detector_config": prev["detector_config"],
            "bytetrack_config": prev["bytetrack_config"],
            "tracking_metrics": prev["tracking_metrics"],
            "latency_ms_per_frame": prev["latency_ms_per_frame"],
        }
        print("[1-2/5] Reusing cached tracking metrics and per second CSV...")
        sec_rows = _load_sec_rows_from_csv(TRACKS_CSV)
    else:
        if not VIDEO_PATH.exists():
            raise FileNotFoundError(
                f"Continuous video not found at {VIDEO_PATH}. Download from {VIDEO_URL_API} first."
            )
        if not WEIGHTS_PATH.exists():
            raise FileNotFoundError(f"YOLOv8n weights not found at {WEIGHTS_PATH}")

        print("[1/5] Verifying MD5 and SHA256 checksums...")
        md5_hex, sha256_hex, size_bytes = compute_hashes(VIDEO_PATH)
        if md5_hex != EXPECTED_MD5:
            raise RuntimeError(f"MD5 mismatch: expected {EXPECTED_MD5}, got {md5_hex}")
        print(f"  OK: {size_bytes} bytes, MD5={md5_hex}, SHA256={sha256_hex}")

        print("[2/5] Running YOLOv8n + ByteTrack + raceway features at 5 fps...")
        frame_rows, tracking_summary = run_continuous_tracking(VIDEO_PATH)

        vid = tracking_summary["video"]
        write_video_manifest(
            video_path=VIDEO_PATH,
            md5_hex=md5_hex,
            sha256_hex=sha256_hex,
            size_bytes=size_bytes,
            native_fps=vid["native_fps"],
            native_frames=vid["reported_native_frames"],
            width=vid["resolution_width"],
            height=vid["resolution_height"],
            duration_s=vid["reported_duration_s"],
        )
        sec_rows = aggregate_per_second(frame_rows)

    print("[3/5] Fitting causal detector on seconds 0 to 19...")
    baseline_rows = [r for r in sec_rows if int(r["second_idx"]) < BASELINE_END_SEC]
    test_rows = [r for r in sec_rows if int(r["second_idx"]) >= BASELINE_END_SEC]

    detector = CausalSchoolAnomalyDetector(FEATURE_COLS, mad_z_threshold=MAD_Z_THRESHOLD)
    detector_meta = detector.fit(baseline_rows)

    all_scores = detector.score(sec_rows)
    score_by_sec = {s["second_idx"]: s for s in all_scores}
    for r in sec_rows:
        s = score_by_sec[int(r["second_idx"])]
        r["mad_max_z"] = s["mad_max_z"]
        r["isoforest_score"] = s["isoforest_score"]
        r["anomaly_score"] = s["anomaly_score"]
        r["baseline_alert"] = s["alert"]

    test_scores = [score_by_sec[int(r["second_idx"])] for r in test_rows]
    n_test_sec = len(test_scores)
    n_base_fa = int(sum(s["alert"] for s in test_scores))
    fa_rate = float(n_base_fa) / float(max(1, n_test_sec))
    fa_per_min = float(n_base_fa) / (float(n_test_sec) / 60.0) if n_test_sec > 0 else 0.0

    mad_only_fa = int(sum(s["mad_max_z"] >= MAD_Z_THRESHOLD for s in test_scores))
    iso_only_fa = int(sum(s["isoforest_score"] >= detector.if_threshold_ for s in test_scores))
    fa_by_feat = dict(Counter(s["dominant_feature"] for s in test_scores if s["alert"] == 1))
    persist2_fa = int(
        sum(
            test_scores[i]["alert"] == 1 and test_scores[i - 1]["alert"] == 1
            for i in range(1, n_test_sec)
        )
    )
    persist3_fa = int(
        sum(
            test_scores[i]["alert"] == 1
            and test_scores[i - 1]["alert"] == 1
            and test_scores[i - 2]["alert"] == 1
            for i in range(2, n_test_sec)
        )
    )

    base_train_scores = [score_by_sec[int(r["second_idx"])] for r in baseline_rows]
    n_fit_alerts = int(sum(s["alert"] for s in base_train_scores))

    baseline_eval = {
        "evaluation_seconds": [int(test_rows[0]["second_idx"]), int(test_rows[-1]["second_idx"])],
        "n_evaluation_seconds": n_test_sec,
        "in_sample_baseline_alerts": n_fit_alerts,
        "false_alarm_count": n_base_fa,
        "false_alarm_rate": round(fa_rate, 4),
        "false_alerts_per_minute": round(fa_per_min, 2),
        "mad_only_false_alarms": mad_only_fa,
        "isoforest_only_false_alarms": iso_only_fa,
        "false_alarms_by_dominant_feature": fa_by_feat,
        "persistence_ablation_post_hoc": {
            "note": "Diagnostic comparison only; primary evaluation uses raw 1 second causal alerts.",
            "consecutive_2s_alerts": persist2_fa,
            "consecutive_2s_rate": round(float(persist2_fa) / float(max(1, n_test_sec)), 4),
            "consecutive_3s_alerts": persist3_fa,
            "consecutive_3s_rate": round(float(persist3_fa) / float(max(1, n_test_sec)), 4),
        },
        "test_mad_max_z_mean": round(float(np.mean([s["mad_max_z"] for s in test_scores])), 4),
        "test_mad_max_z_max": round(float(np.max([s["mad_max_z"] for s in test_scores])), 4),
        "test_isoforest_mean": round(
            float(np.mean([s["isoforest_score"] for s in test_scores])), 4
        ),
        "test_isoforest_max": round(float(np.max([s["isoforest_score"] for s in test_scores])), 4),
        "test_anomaly_score_mean": round(
            float(np.mean([s["anomaly_score"] for s in test_scores])), 4
        ),
        "test_anomaly_score_max": round(
            float(np.max([s["anomaly_score"] for s in test_scores])), 4
        ),
        "flagged_seconds": [s["second_idx"] for s in test_scores if s["alert"] == 1],
    }

    print("[4/5] Running offline controlled fault injection sensitivity check...")
    fault_modes = [
        "sudden_freeze_lethargy",
        "panic_burst_shock",
        "surface_crowding_ramp",
        "inlet_piling_shift",
    ]
    fault_channels = {
        "sudden_freeze_lethargy": ["optical_flow_mean_px", "optical_flow_p95_px"],
        "panic_burst_shock": ["optical_flow_mean_px", "optical_flow_p95_px", "spatial_entropy"],
        "surface_crowding_ramp": ["surface_zone_share"],
        "inlet_piling_shift": ["inlet_crowding_index"],
    }
    fault_specs = {
        "sudden_freeze_lethargy": "65% drop in optical_flow_mean_px and optical_flow_p95_px starting at second 26",
        "panic_burst_shock": "180% increase in optical_flow_mean_px and optical_flow_p95_px plus 20% shift in spatial_entropy (clipped to [0, 1]) starting at second 26",
        "surface_crowding_ramp": "linear 5 second ramp adding up to +0.35 to surface_zone_share (clipped to [0, 1]) over seconds 26 to 30, held through second 39",
        "inlet_piling_shift": "+0.45 step shift in inlet_crowding_index (clipped to [-1, 1]) starting at second 26",
    }
    clean_by_sec = {s["second_idx"]: s for s in test_scores}
    onset_confounded = bool(clean_by_sec[INJECTION_ONSET_SEC]["alert"] == 1)

    fault_results: dict[str, dict[str, Any]] = {}
    fault_curves: dict[str, list[dict[str, Any]]] = {}

    assert detector.medians_ is not None and detector.scales_ is not None
    col_idx_map = {c: i for i, c in enumerate(FEATURE_COLS)}

    for mode in fault_modes:
        injected_rows = inject_fault(test_rows, mode, onset_sec=INJECTION_ONSET_SEC)
        scored = detector.score(injected_rows)
        fault_curves[mode] = scored
        pre = [s for s in scored if s["second_idx"] < INJECTION_ONSET_SEC]
        post = [s for s in scored if s["second_idx"] >= INJECTION_ONSET_SEC]
        pre_fa = int(sum(s["alert"] for s in pre))
        post_hits = [s for s in post if s["alert"] == 1]
        detected = len(post_hits) > 0
        delay_s = int(post_hits[0]["second_idx"] - INJECTION_ONSET_SEC) if detected else None
        post_recall = float(len(post_hits)) / float(max(1, len(post)))

        deltas = [
            float(s["anomaly_score"] - clean_by_sec[s["second_idx"]]["anomaly_score"]) for s in post
        ]

        # Channel specific trigger attribution: first second >= onset where injected feature
        # itself exceeds MAD threshold (and did not merely reflect pre existing clean alert).
        ch_indices = [col_idx_map[c] for c in fault_channels[mode]]
        post_inj_rows = [r for r in injected_rows if int(r["second_idx"]) >= INJECTION_ONSET_SEC]
        X_post_inj = detector._rows_to_matrix(post_inj_rows)
        z_post_inj = np.abs(X_post_inj - detector.medians_) / detector.scales_
        ch_z_max_per_sec = np.max(z_post_inj[:, ch_indices], axis=1)
        ch_hit_offsets = [
            int(post_inj_rows[k]["second_idx"] - INJECTION_ONSET_SEC)
            for k in range(len(post_inj_rows))
            if ch_z_max_per_sec[k] >= MAD_Z_THRESHOLD
        ]

        fault_results[mode] = {
            "is_offline_fault_injection": True,
            "description": fault_specs[mode],
            "injected_channels": fault_channels[mode],
            "onset_second": INJECTION_ONSET_SEC,
            "detected": detected,
            "detection_delay_s": delay_s,
            "confounded_by_baseline_drift_at_onset": onset_confounded,
            "injected_channel_detected": len(ch_hit_offsets) > 0,
            "injected_channel_delay_s": ch_hit_offsets[0] if ch_hit_offsets else None,
            "injected_channel_peak_z": round(float(np.max(ch_z_max_per_sec)), 4),
            "onset_score_delta_vs_normal": round(deltas[0], 4),
            "mean_score_delta_vs_normal": round(float(np.mean(deltas)), 4),
            "max_score_delta_vs_normal": round(float(np.max(deltas)), 4),
            "pre_injection_false_alarms": pre_fa,
            "post_injection_recall": round(post_recall, 4),
            "post_injection_alert_count": len(post_hits),
            "post_injection_seconds": len(post),
            "peak_mad_z": round(float(np.max([s["mad_max_z"] for s in post])), 4),
            "peak_isoforest_score": round(float(np.max([s["isoforest_score"] for s in post])), 4),
            "peak_anomaly_score": round(float(np.max([s["anomaly_score"] for s in post])), 4),
            "first_trigger_dominant_feature": post_hits[0]["dominant_feature"]
            if detected
            else None,
        }

    # Save CSV
    TRACKS_CSV.parent.mkdir(parents=True, exist_ok=True)
    csv_cols = [
        "second_idx",
        "time_s",
        "n_frames",
        "visible_count_mean",
        "active_tracks_mean",
        "optical_flow_mean_px",
        "optical_flow_p95_px",
        "surface_zone_share",
        "inlet_crowding_index",
        "spatial_entropy",
        "school_dispersion_norm",
        "mad_max_z",
        "isoforest_score",
        "anomaly_score",
        "baseline_alert",
    ]
    with TRACKS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols)
        writer.writeheader()
        for r in sec_rows:
            writer.writerow({k: r[k] for k in csv_cols})

    # Save JSON summary
    summary = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": {
            "name": "BoostCompTrack",
            "doi": DATASET_DOI,
            "license": DATASET_LICENSE,
            "clip_file": VIDEO_FILENAME,
            "md5": md5_hex,
            "sha256": sha256_hex,
            "size_bytes": size_bytes,
            "source_url_web": VIDEO_URL_WEB,
            "source_url_api": VIDEO_URL_API,
            "paired_with_gifas": False,
            "paired_with_preore": False,
        },
        **tracking_summary,
        "anomaly_detector": detector_meta,
        "baseline_normal_evaluation": baseline_eval,
        "is_offline_fault_injection": True,
        "offline_fault_injection_note": (
            "Offline sensitivity check computed on independent copies of the untouched "
            "normal baseline signal stream (seconds 20 to 39) with synthetic fault "
            "perturbations injected at second 26. These are NOT field hypoxia events."
        ),
        "offline_fault_injection_results": fault_results,
    }
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("[5/5] Generating figures...")
    plot_timeline(sec_rows, TIMELINE_FIG)
    plot_sensitivity(test_scores, fault_curves, fault_results, SENSITIVITY_FIG)

    print("DONE.")
    print(
        json.dumps(
            {
                "frames_processed": tracking_summary["video"]["total_frames_processed"],
                "active_tracks_mean": tracking_summary["tracking_metrics"]["active_tracks_mean"],
                "unique_confirmed": tracking_summary["tracking_metrics"]["unique_confirmed_tracks"],
                "baseline_fa_count": baseline_eval["false_alarm_count"],
                "baseline_fa_rate": baseline_eval["false_alarm_rate"],
                "baseline_fa_per_min": baseline_eval["false_alerts_per_minute"],
                "fault_delays": {k: v["detection_delay_s"] for k, v in fault_results.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
