"""Two stage ByteTrack multi object tracker for underwater fish detection.

Implements standard ByteTrack association using an 8D constant velocity
Kalman filter ([cx, cy, w, h, vx, vy, vw, vh]) and Hungarian optimal
assignment:

Stage 1: Match active confirmed and lost tracks against high confidence
    detections (score >= track_high_thresh).
Stage 2: Match remaining unmatched confirmed tracks against low confidence
    detections (track_low_thresh <= score < track_high_thresh) to recover
    briefly occluded or blurred fish without introducing false births.
Unconfirmed step: Match tentative tracks against remaining high confidence
    detections; unmatched tentative tracks are immediately removed.
Track birth: Spawn new tracks only from remaining high confidence detections
    with score >= new_track_thresh.
Track lifecycle: tentative -> confirmed -> lost -> removed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class ByteTrackConfig:
    track_high_thresh: float = 0.45
    track_low_thresh: float = 0.10
    new_track_thresh: float = 0.50
    match_thresh_high: float = 0.25
    match_thresh_low: float = 0.15
    match_thresh_unconfirmed: float = 0.30
    track_buffer: int = 3
    min_hits: int = 1
    fuse_score: bool = True
    process_noise: float = 1e-2
    measurement_noise: float = 1e-1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xa1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    ya1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xa2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    ya2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def _xyxy_to_cxcywh(box: np.ndarray) -> np.ndarray:
    w = max(1.0, float(box[2] - box[0]))
    h = max(1.0, float(box[3] - box[1]))
    cx = float(box[0]) + w * 0.5
    cy = float(box[1]) + h * 0.5
    return np.array([cx, cy, w, h], dtype=np.float32)


def _cxcywh_to_xyxy(state: np.ndarray) -> np.ndarray:
    cx = float(state[0])
    cy = float(state[1])
    w = max(1.0, float(state[2]))
    h = max(1.0, float(state[3]))
    return np.array(
        [cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5],
        dtype=np.float32,
    )


def _linear_assign_iou(
    iou_mat: np.ndarray,
    iou_thresh: float,
    det_scores: np.ndarray | None = None,
    fuse_score: bool = False,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    n_trk, n_det = iou_mat.shape
    if n_trk == 0 or n_det == 0:
        return [], list(range(n_trk)), list(range(n_det))

    if fuse_score and det_scores is not None:
        scores_row = np.clip(det_scores.reshape(1, -1), 0.0, 1.0)
        sim_mat = iou_mat * scores_row
        cost_mat = 1.0 - sim_mat
    else:
        cost_mat = 1.0 - iou_mat

    row_ind, col_ind = linear_sum_assignment(cost_mat)
    matched: list[tuple[int, int]] = []
    matched_trk: set[int] = set()
    matched_det: set[int] = set()
    for r, c in zip(row_ind, col_ind):
        if iou_mat[r, c] >= iou_thresh:
            matched.append((int(r), int(c)))
            matched_trk.add(int(r))
            matched_det.add(int(c))

    unmatched_trk = [i for i in range(n_trk) if i not in matched_trk]
    unmatched_det = [i for i in range(n_det) if i not in matched_det]
    return matched, unmatched_trk, unmatched_det


class _STrack:
    """Single ByteTrack tracklet with explicit lifecycle state."""

    def __init__(
        self,
        track_id: int,
        box_xyxy: np.ndarray,
        score: float,
        cfg: ByteTrackConfig,
    ) -> None:
        self.track_id = track_id
        self.kf = cv2.KalmanFilter(8, 4)
        self.kf.transitionMatrix = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.kf.transitionMatrix[i, i + 4] = 1.0
        self.kf.measurementMatrix = np.zeros((4, 8), dtype=np.float32)
        for i in range(4):
            self.kf.measurementMatrix[i, i] = 1.0
        self.kf.processNoiseCov = np.eye(8, dtype=np.float32) * cfg.process_noise
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * cfg.measurement_noise
        self.kf.errorCovPost = np.eye(8, dtype=np.float32)

        meas = _xyxy_to_cxcywh(box_xyxy)
        self.kf.statePost = np.array(
            [meas[0], meas[1], meas[2], meas[3], 0.0, 0.0, 0.0, 0.0],
            dtype=np.float32,
        ).reshape(8, 1)

        self.last_center = meas[:2].copy()
        self.last_box = box_xyxy.astype(np.float32).copy()
        self.last_score = float(score)
        self.last_displacement_px: float | None = None
        self.last_stage: str = "birth"
        self.age = 0
        self.hits = 1
        self.time_since_update = 0
        self.state = "confirmed" if cfg.min_hits <= 1 else "tentative"
        self.predicted_box = self.last_box.copy()

    def predict(self) -> np.ndarray:
        pred = self.kf.predict().reshape(-1)
        self.age += 1
        self.time_since_update += 1
        self.predicted_box = _cxcywh_to_xyxy(pred[:4])
        return self.predicted_box

    def update(
        self,
        box_xyxy: np.ndarray,
        score: float,
        cfg: ByteTrackConfig,
        stage: str,
    ) -> None:
        meas = _xyxy_to_cxcywh(box_xyxy)
        self.last_displacement_px = float(np.linalg.norm(meas[:2] - self.last_center))
        self.last_center = meas[:2].copy()
        self.last_box = box_xyxy.astype(np.float32).copy()
        self.last_score = float(score)
        self.last_stage = stage
        self.kf.correct(meas.reshape(4, 1))
        self.hits += 1
        self.time_since_update = 0
        if self.hits >= cfg.min_hits:
            self.state = "confirmed"
        else:
            self.state = "tentative"

    def mark_lost(self) -> None:
        self.state = "lost"

    def mark_removed(self) -> None:
        self.state = "removed"


class ByteTracker:
    """Two stage ByteTrack multi object tracker."""

    def __init__(self, config: ByteTrackConfig | None = None) -> None:
        self.config = config or ByteTrackConfig()
        self.reset()

    def reset(self) -> None:
        self._next_id = 1
        self._tracked_tracks: list[_STrack] = []
        self._lost_tracks: list[_STrack] = []
        self._unconfirmed_tracks: list[_STrack] = []
        self.total_tracks_created = 0
        self.total_tracks_removed = 0
        self.stage1_matches = 0
        self.stage2_recoveries = 0
        self.unconfirmed_matches = 0
        self.track_lengths: dict[int, int] = {}

    def update(
        self,
        detections_xyxy: np.ndarray,
        scores: np.ndarray,
    ) -> tuple[list[dict[str, Any]], float | None]:
        """Advance ByteTrack by one frame.

        Args:
            detections_xyxy: (N, 4) float32 bounding boxes in pixel coordinates.
            scores: (N,) float32 confidence scores in [0, 1].

        Returns:
            outputs: list of active confirmed tracks updated on this frame.
            mean_motion_px: mean center displacement across matched tracks, or None.
        """
        cfg = self.config
        det_boxes = np.asarray(detections_xyxy, dtype=np.float32).reshape(-1, 4)
        det_scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        if len(det_boxes) != len(det_scores):
            raise ValueError("detections_xyxy and scores must have the same length")

        high_mask = det_scores >= cfg.track_high_thresh
        low_mask = (det_scores >= cfg.track_low_thresh) & (~high_mask)

        high_boxes = det_boxes[high_mask]
        high_scores = det_scores[high_mask]
        low_boxes = det_boxes[low_mask]
        low_scores = det_scores[low_mask]

        # Predict forward for all live track pools
        track_pool = self._tracked_tracks + self._lost_tracks
        for trk in track_pool:
            trk.predict()
        for trk in self._unconfirmed_tracks:
            trk.predict()

        # Stage 1: match confirmed + lost tracks against high confidence detections
        if track_pool and len(high_boxes) > 0:
            pred_pool = np.vstack([t.predicted_box for t in track_pool])
            iou_s1 = _compute_iou_matrix(pred_pool, high_boxes)
            matches_s1, unmatched_pool_idx, unmatched_high_idx = _linear_assign_iou(
                iou_s1,
                iou_thresh=cfg.match_thresh_high,
                det_scores=high_scores,
                fuse_score=cfg.fuse_score,
            )
        else:
            matches_s1 = []
            unmatched_pool_idx = list(range(len(track_pool)))
            unmatched_high_idx = list(range(len(high_boxes)))

        new_tracked: list[_STrack] = []
        new_lost: list[_STrack] = []
        displacements: list[float] = []

        for t_idx, d_idx in matches_s1:
            trk = track_pool[t_idx]
            trk.update(high_boxes[d_idx], float(high_scores[d_idx]), cfg, stage="stage1_high")
            self.track_lengths[trk.track_id] = trk.hits
            self.stage1_matches += 1
            if trk.last_displacement_px is not None:
                displacements.append(trk.last_displacement_px)
            new_tracked.append(trk)

        # Stage 2: match remaining confirmed tracks against low confidence detections
        r_tracked = [
            track_pool[i]
            for i in unmatched_pool_idx
            if track_pool[i].state == "confirmed"
        ]
        r_already_lost = [
            track_pool[i]
            for i in unmatched_pool_idx
            if track_pool[i].state == "lost"
        ]

        if r_tracked and len(low_boxes) > 0:
            pred_r = np.vstack([t.predicted_box for t in r_tracked])
            iou_s2 = _compute_iou_matrix(pred_r, low_boxes)
            matches_s2, unmatched_r_idx, _ = _linear_assign_iou(
                iou_s2,
                iou_thresh=cfg.match_thresh_low,
                det_scores=None,
                fuse_score=False,
            )
        else:
            matches_s2 = []
            unmatched_r_idx = list(range(len(r_tracked)))

        for t_idx, d_idx in matches_s2:
            trk = r_tracked[t_idx]
            trk.update(low_boxes[d_idx], float(low_scores[d_idx]), cfg, stage="stage2_low")
            self.track_lengths[trk.track_id] = trk.hits
            self.stage2_recoveries += 1
            if trk.last_displacement_px is not None:
                displacements.append(trk.last_displacement_px)
            new_tracked.append(trk)

        for t_idx in unmatched_r_idx:
            trk = r_tracked[t_idx]
            trk.mark_lost()
            new_lost.append(trk)

        new_lost.extend(r_already_lost)

        # Unconfirmed association: tentative tracks vs remaining high conf detections
        rem_high_boxes = (
            high_boxes[unmatched_high_idx]
            if unmatched_high_idx
            else np.zeros((0, 4), dtype=np.float32)
        )
        rem_high_scores = (
            high_scores[unmatched_high_idx]
            if unmatched_high_idx
            else np.zeros((0,), dtype=np.float32)
        )

        if self._unconfirmed_tracks and len(rem_high_boxes) > 0:
            pred_unc = np.vstack([t.predicted_box for t in self._unconfirmed_tracks])
            iou_unc = _compute_iou_matrix(pred_unc, rem_high_boxes)
            matches_unc, unmatched_unc_idx, unmatched_rem_high_idx = _linear_assign_iou(
                iou_unc,
                iou_thresh=cfg.match_thresh_unconfirmed,
                det_scores=rem_high_scores,
                fuse_score=cfg.fuse_score,
            )
        else:
            matches_unc = []
            unmatched_unc_idx = list(range(len(self._unconfirmed_tracks)))
            unmatched_rem_high_idx = list(range(len(rem_high_boxes)))

        new_unconfirmed: list[_STrack] = []
        for t_idx, d_idx in matches_unc:
            trk = self._unconfirmed_tracks[t_idx]
            trk.update(
                rem_high_boxes[d_idx],
                float(rem_high_scores[d_idx]),
                cfg,
                stage="unconfirmed_high",
            )
            self.track_lengths[trk.track_id] = trk.hits
            self.unconfirmed_matches += 1
            if trk.last_displacement_px is not None:
                displacements.append(trk.last_displacement_px)
            if trk.state == "confirmed":
                new_tracked.append(trk)
            else:
                new_unconfirmed.append(trk)

        for t_idx in unmatched_unc_idx:
            self._unconfirmed_tracks[t_idx].mark_removed()
            self.total_tracks_removed += 1

        # Track birth from remaining unmatched high confidence detections
        for d_idx in unmatched_rem_high_idx:
            score = float(rem_high_scores[d_idx])
            if score < cfg.new_track_thresh:
                continue
            trk = _STrack(self._next_id, rem_high_boxes[d_idx], score, cfg)
            self.track_lengths[self._next_id] = 1
            self._next_id += 1
            self.total_tracks_created += 1
            if trk.state == "confirmed":
                new_tracked.append(trk)
            else:
                new_unconfirmed.append(trk)

        # Remove lost tracks exceeding track_buffer
        kept_lost: list[_STrack] = []
        for trk in new_lost:
            if trk.time_since_update <= cfg.track_buffer:
                kept_lost.append(trk)
            else:
                trk.mark_removed()
                self.total_tracks_removed += 1

        self._tracked_tracks = new_tracked
        self._lost_tracks = kept_lost
        self._unconfirmed_tracks = new_unconfirmed

        outputs: list[dict[str, Any]] = []
        for trk in self._tracked_tracks:
            if trk.time_since_update == 0 and trk.state == "confirmed":
                outputs.append(
                    {
                        "track_id": trk.track_id,
                        "box_xyxy": trk.last_box.copy(),
                        "score": trk.last_score,
                        "state": trk.state,
                        "hits": trk.hits,
                        "displacement_px": trk.last_displacement_px,
                        "association_stage": trk.last_stage,
                    }
                )
        mean_motion = float(np.mean(displacements)) if displacements else None
        return outputs, mean_motion

    def get_stats(self) -> dict[str, Any]:
        lengths = list(self.track_lengths.values())
        return {
            "total_tracks_created": self.total_tracks_created,
            "total_tracks_removed": self.total_tracks_removed,
            "stage1_matches": self.stage1_matches,
            "stage2_recoveries": self.stage2_recoveries,
            "unconfirmed_matches": self.unconfirmed_matches,
            "mean_track_len_frames": round(float(np.mean(lengths)), 2) if lengths else 0.0,
            "max_track_len_frames": int(max(lengths)) if lengths else 0,
        }
