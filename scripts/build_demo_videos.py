"""Build compact, web ready real fish demo videos for Fishstral v0.8.0.

Produces two H.264 MP4 files (yuv420p, faststart, no audio) inside
web/public/videos/:
1. boostcomptrack_tracked_40s.mp4: 40.0 s continuous underwater salmon cage
   footage with fine tuned YOLOv8n and two stage ByteTrack bounding boxes.
2. uffia_feeding_comparison.mp4: 16.0 s side by side comparison of UFFIA
   strong feeding frenzy versus no feeding cessation, trimming the initial
   4.0 s title card and fade transition from each source clip.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.vision.bytetrack import ByteTrackConfig, ByteTracker  # noqa: E402
from src.vision.continuous_anomaly import (  # noqa: E402
    SAMPLE_FPS,
    VIDEO_PATH,
    WEIGHTS_PATH,
    YOLO_CONF_HIGH,
    YOLO_CONF_LOW,
    YOLO_IMGSZ,
    YOLO_MAX_DET,
    YOLO_NMS_IOU,
)
from src.vision.detector_tracker import YOLODetectorConfig, YOLOFishDetector  # noqa: E402

FFMPEG_BIN = Path("/opt/homebrew/bin/ffmpeg")
FFPROBE_BIN = Path("/opt/homebrew/bin/ffprobe")

OUT_DIR = REPO_ROOT / "web" / "public" / "videos"
BOOST_OUT = OUT_DIR / "boostcomptrack_tracked_40s.mp4"
UFFIA_OUT = OUT_DIR / "uffia_feeding_comparison.mp4"

FFIA_DIR = REPO_ROOT / "data" / "raw" / "feeding" / "FFIA"
STRONG_PATH = FFIA_DIR / "Strong.mp4"
NONE_PATH = FFIA_DIR / "None.mp4"

# Brand accent #FA500F in OpenCV BGR order
ORANGE_BGR = (15, 80, 250)
DARK_PILL_BGR = (18, 20, 26)
WHITE_BGR = (248, 249, 252)
DIVIDER_BGR = (28, 32, 40)

BOOST_WIDTH = 720
BOOST_MAX_BYTES = int(3.5 * 1024 * 1024)

UFFIA_TRIM_START_S = 4.0
UFFIA_DURATION_S = 16.0
UFFIA_OUT_FPS = 15.0
UFFIA_PANEL_WIDTH = 480
UFFIA_MAX_BYTES = int(2.0 * 1024 * 1024)


def _even_dim(value: float) -> int:
    rounded = max(2, int(round(value)))
    return rounded if rounded % 2 == 0 else rounded - 1


def _draw_track_overlay(
    frame_bgr: np.ndarray,
    tracks: list[dict[str, Any]],
    scale_x: float,
    scale_y: float,
) -> np.ndarray:
    """Draw thin orange bounding boxes and compact track ID labels."""
    annotated = frame_bgr.copy()
    h, w = annotated.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.34
    font_thickness = 1

    # Draw boxes first so label pills stay readable on top
    for trk in tracks:
        x1, y1, x2, y2 = trk["box_xyxy"]
        ix1 = max(0, min(w - 1, int(round(float(x1) * scale_x))))
        iy1 = max(0, min(h - 1, int(round(float(y1) * scale_y))))
        ix2 = max(0, min(w - 1, int(round(float(x2) * scale_x))))
        iy2 = max(0, min(h - 1, int(round(float(y2) * scale_y))))
        cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), ORANGE_BGR, 1, cv2.LINE_AA)

    overlay = annotated.copy()
    label_specs: list[tuple[str, int, int, int, int]] = []
    for trk in tracks:
        tid = int(trk["track_id"])
        x1, y1, _, _ = trk["box_xyxy"]
        ix1 = max(0, min(w - 1, int(round(float(x1) * scale_x))))
        iy1 = max(0, min(h - 1, int(round(float(y1) * scale_y))))
        label = str(tid)
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
        pad_x = 2
        pad_y = 2
        pill_w = tw + pad_x * 2
        pill_h = th + baseline + pad_y * 2
        px1 = max(0, min(w - pill_w, ix1))
        py1 = iy1 - pill_h - 1 if iy1 - pill_h - 1 >= 0 else min(h - pill_h, iy1 + 1)
        px2 = px1 + pill_w
        py2 = py1 + pill_h
        cv2.rectangle(overlay, (px1, py1), (px2, py2), DARK_PILL_BGR, -1)
        label_specs.append((label, px1 + pad_x, py2 - baseline - pad_y, px1, py1))

    cv2.addWeighted(overlay, 0.72, annotated, 0.28, 0.0, annotated)
    for label, tx, ty, _, _ in label_specs:
        cv2.putText(
            annotated, label, (tx, ty), font, font_scale, WHITE_BGR, font_thickness, cv2.LINE_AA
        )

    return annotated


def _draw_top_pill_label(
    canvas: np.ndarray,
    text: str,
    origin_x: int,
    origin_y: int,
    accent_bgr: tuple[int, int, int] | None = None,
) -> None:
    """Draw a subtle dark pill badge with crisp text on top of a video panel."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.50
    font_thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, font_thickness)
    pad_x = 9
    pad_y = 6
    dot_space = 13 if accent_bgr is not None else 0
    pill_w = tw + pad_x * 2 + dot_space
    pill_h = th + baseline + pad_y * 2

    x1 = origin_x
    y1 = origin_y
    x2 = min(canvas.shape[1] - 1, x1 + pill_w)
    y2 = min(canvas.shape[0] - 1, y1 + pill_h)

    roi = canvas[y1:y2, x1:x2]
    pill_bg = np.full_like(roi, DARK_PILL_BGR)
    cv2.addWeighted(pill_bg, 0.86, roi, 0.14, 0.0, roi)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (55, 62, 74), 1, cv2.LINE_AA)

    if accent_bgr is not None:
        dot_x = x1 + pad_x + 3
        dot_y = y1 + pill_h // 2
        cv2.circle(canvas, (dot_x, dot_y), 4, accent_bgr, -1, cv2.LINE_AA)

    text_x = x1 + pad_x + dot_space
    text_y = y1 + pad_y + th
    cv2.putText(
        canvas, text, (text_x, text_y), font, font_scale, WHITE_BGR, font_thickness, cv2.LINE_AA
    )


def _encode_frames_ffmpeg(
    frames: list[np.ndarray],
    out_path: Path,
    fps: float,
    crf: int,
    max_bytes: int,
) -> tuple[int, int]:
    """Encode BGR frames to H.264 MP4 via ffmpeg, stepping CRF up if over max_bytes."""
    if not frames:
        raise ValueError("Cannot encode empty frame list.")
    h, w = frames[0].shape[:2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = b"".join(frame.tobytes() for frame in frames)

    current_crf = crf
    while current_crf <= 38:
        cmd = [
            str(FFMPEG_BIN),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            "-crf",
            str(current_crf),
            str(out_path),
        ]
        subprocess.run(cmd, input=raw_bytes, check=True)
        size = out_path.stat().st_size
        if size <= max_bytes:
            return size, current_crf
        print(
            f"  Size {size} bytes exceeds limit {max_bytes}; retrying at CRF {current_crf + 2}..."
        )
        current_crf += 2

    raise RuntimeError(f"Failed to encode {out_path} below {max_bytes} bytes even at CRF 38.")


def _probe_video(path: Path) -> dict[str, Any]:
    cmd = [
        str(FFPROBE_BIN),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames,duration",
        "-show_entries",
        "format=duration,size",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def build_boostcomptrack_video(out_path: Path, crf: int = 28) -> dict[str, Any]:
    """Run YOLOv8n and two stage ByteTrack on BoostCompTrack and encode 40.0 s MP4."""
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(f"Source video missing: {VIDEO_PATH}")
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"YOLOv8n weights missing: {WEIGHTS_PATH}")

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open {VIDEO_PATH}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS))
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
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

    target_set = {idx for idx, _ in target_indices}
    max_target_idx = target_indices[-1][0]

    out_w = _even_dim(BOOST_WIDTH)
    out_h = _even_dim(src_h * (out_w / float(src_w)))
    scale_x = out_w / float(src_w)
    scale_y = out_h / float(src_h)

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

    ret0, first_frame = cap.read()
    if not ret0 or first_frame is None:
        cap.release()
        raise RuntimeError(f"Could not read frame 0 from {VIDEO_PATH}")
    detector.detect(first_frame, conf_override=bt_cfg.track_low_thresh)

    rendered_frames: list[np.ndarray] = []
    confirmed_ids: set[int] = set()
    track_counts: list[int] = []
    decoded_idx = 0
    curr_frame: np.ndarray | None = first_frame
    eof = False

    while not eof and decoded_idx <= max_target_idx:
        if decoded_idx in target_set and curr_frame is not None:
            boxes, scores, _ = detector.detect(curr_frame, conf_override=bt_cfg.track_low_thresh)
            tracks, _ = tracker.update(boxes, scores)
            confirmed_tracks = [t for t in tracks if t.get("state") == "confirmed"]
            for t in confirmed_tracks:
                confirmed_ids.add(int(t["track_id"]))
            track_counts.append(len(confirmed_tracks))
            resized = cv2.resize(curr_frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            annotated = _draw_track_overlay(resized, confirmed_tracks, scale_x, scale_y)
            rendered_frames.append(annotated)

        decoded_idx += 1
        if decoded_idx <= max_target_idx:
            ret, nxt = cap.read()
            if not ret or nxt is None:
                eof = True
            else:
                curr_frame = nxt

    cap.release()
    size_bytes, used_crf = _encode_frames_ffmpeg(
        rendered_frames,
        out_path=out_path,
        fps=SAMPLE_FPS,
        crf=crf,
        max_bytes=BOOST_MAX_BYTES,
    )
    probe = _probe_video(out_path)
    return {
        "output_path": str(out_path),
        "frames_encoded": len(rendered_frames),
        "resolution": f"{out_w}x{out_h}",
        "fps": SAMPLE_FPS,
        "crf_used": used_crf,
        "size_bytes": size_bytes,
        "unique_confirmed_tracks": len(confirmed_ids),
        "mean_active_tracks": round(float(np.mean(track_counts)), 2) if track_counts else 0.0,
        "ffprobe": probe,
    }


def _read_clip_segment(
    video_path: Path,
    start_s: float,
    duration_s: float,
    out_fps: float,
    panel_w: int,
) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    panel_h = _even_dim(src_h * (panel_w / float(src_w)))
    n_out = int(round(duration_s * out_fps))
    target_indices = [int(round((start_s + i / out_fps) * native_fps)) for i in range(n_out)]
    start_idx = target_indices[0]
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

    frames: list[np.ndarray] = []
    curr_idx = start_idx
    last_frame: np.ndarray | None = None
    for target in target_indices:
        while curr_idx <= target:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            last_frame = fr
            curr_idx += 1
        if last_frame is None:
            cap.release()
            raise RuntimeError(f"Failed to decode frames from {video_path} at {start_s}s.")
        frames.append(cv2.resize(last_frame, (panel_w, panel_h), interpolation=cv2.INTER_AREA))

    cap.release()
    return frames


def build_uffia_comparison_video(out_path: Path, crf: int = 28) -> dict[str, Any]:
    """Build side by side Strong feeding versus No feeding UFFIA demo clip."""
    if not STRONG_PATH.is_file():
        raise FileNotFoundError(f"Source video missing: {STRONG_PATH}")
    if not NONE_PATH.is_file():
        raise FileNotFoundError(f"Source video missing: {NONE_PATH}")

    left_frames = _read_clip_segment(
        STRONG_PATH, UFFIA_TRIM_START_S, UFFIA_DURATION_S, UFFIA_OUT_FPS, UFFIA_PANEL_WIDTH
    )
    right_frames = _read_clip_segment(
        NONE_PATH, UFFIA_TRIM_START_S, UFFIA_DURATION_S, UFFIA_OUT_FPS, UFFIA_PANEL_WIDTH
    )
    n_frames = min(len(left_frames), len(right_frames))
    panel_h, panel_w = left_frames[0].shape[:2]
    total_w = panel_w * 2

    combined_frames: list[np.ndarray] = []
    for idx in range(n_frames):
        canvas = np.zeros((panel_h, total_w, 3), dtype=np.uint8)
        canvas[:, :panel_w] = left_frames[idx]
        canvas[:, panel_w:] = right_frames[idx]
        cv2.line(canvas, (panel_w, 0), (panel_w, panel_h), DIVIDER_BGR, 2)
        _draw_top_pill_label(canvas, "Strong feeding frenzy", 4, 4, accent_bgr=ORANGE_BGR)
        _draw_top_pill_label(
            canvas, "No feeding / cessation", panel_w + 4, 4, accent_bgr=(150, 160, 175)
        )
        combined_frames.append(canvas)

    size_bytes, used_crf = _encode_frames_ffmpeg(
        combined_frames,
        out_path=out_path,
        fps=UFFIA_OUT_FPS,
        crf=crf,
        max_bytes=UFFIA_MAX_BYTES,
    )
    probe = _probe_video(out_path)
    return {
        "output_path": str(out_path),
        "frames_encoded": len(combined_frames),
        "resolution": f"{total_w}x{panel_h}",
        "fps": UFFIA_OUT_FPS,
        "crf_used": used_crf,
        "size_bytes": size_bytes,
        "ffprobe": probe,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build web ready Fishstral demo MP4 videos.")
    parser.add_argument(
        "--boost-crf", type=int, default=28, help="Initial CRF for BoostCompTrack clip."
    )
    parser.add_argument(
        "--uffia-crf", type=int, default=28, help="Initial CRF for UFFIA comparison clip."
    )
    parser.add_argument("--only", choices=("all", "boost", "uffia"), default="all")
    args = parser.parse_args()

    if not FFMPEG_BIN.is_file() or not FFPROBE_BIN.is_file():
        raise FileNotFoundError("Expected Homebrew ffmpeg and ffprobe under /opt/homebrew/bin/.")

    results: dict[str, Any] = {}
    if args.only in ("all", "boost"):
        print("Building boostcomptrack_tracked_40s.mp4 ...")
        results["boostcomptrack"] = build_boostcomptrack_video(BOOST_OUT, crf=args.boost_crf)
    if args.only in ("all", "uffia"):
        print("Building uffia_feeding_comparison.mp4 ...")
        results["uffia_comparison"] = build_uffia_comparison_video(UFFIA_OUT, crf=args.uffia_crf)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
