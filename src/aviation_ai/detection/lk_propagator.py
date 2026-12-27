"""Lightweight multi-object Sparse Lucas-Kanade Optical Flow box propagator."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from .anomaly_classifier import DetectionBox
from .slicing import clamp_box


@dataclass
class _LKTrackState:
    box: DetectionBox
    points: np.ndarray  # shape (N, 1, 2) float32
    misses: int = 0


class SparseLKPropagator:
    """
    Propagates multi-object bounding boxes between YOLO keyframes using pyramidal
    Lucas-Kanade optical flow (`cv2.calcOpticalFlowPyrLK`), falling back to a 4x4
    interior grid when a box lacks corner texture, with 3-miss drop and scene-change reset.
    """

    def __init__(
        self,
        win_size: tuple[int, int] = (15, 15),
        max_level: int = 2,
        min_points: int = 3,
        max_misses: int = 3,
        scene_change_mad_thr: float = 35.0,
    ) -> None:
        self._win_size = win_size
        self._max_level = max(0, int(max_level))
        self._min_points = max(1, int(min_points))
        self._max_misses = max(1, int(max_misses))
        self._scene_change_mad_thr = float(scene_change_mad_thr)
        self._lk_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        self._prev_gray: np.ndarray | None = None
        self._tracks: list[_LKTrackState] = []

    @property
    def is_initialized(self) -> bool:
        return self._prev_gray is not None

    @property
    def has_active_tracks(self) -> bool:
        return self._prev_gray is not None and len(self._tracks) > 0

    def reset(self) -> None:
        self._prev_gray = None
        self._tracks.clear()

    @staticmethod
    def _to_gray(frame_bgr: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr

    def is_scene_change(self, frame_bgr: np.ndarray) -> bool:
        """Return True if frame luminance jumped sharply (triggers immediate YOLO refresh)."""
        if self._prev_gray is None:
            return False
        curr_gray = self._to_gray(frame_bgr)
        if curr_gray.shape != self._prev_gray.shape:
            self.reset()
            return True
        mad = float(np.mean(cv2.absdiff(curr_gray, self._prev_gray)))
        if mad >= self._scene_change_mad_thr:
            self.reset()
            return True
        return False

    def _extract_box_points(self, gray: np.ndarray, box: DetectionBox) -> np.ndarray:
        h, w = gray.shape[:2]
        x1 = max(0, min(w - 1, int(round(box.x1))))
        y1 = max(0, min(h - 1, int(round(box.y1))))
        x2 = max(x1 + 1, min(w, int(round(box.x2))))
        y2 = max(y1 + 1, min(h, int(round(box.y2))))
        roi = gray[y1:y2, x1:x2]

        pts: np.ndarray | None = None
        if roi.size >= 16:
            corners = cv2.goodFeaturesToTrack(
                roi,
                maxCorners=16,
                qualityLevel=0.05,
                minDistance=3,
                blockSize=3,
            )
            if corners is not None and len(corners) >= self._min_points:
                pts = corners.astype(np.float32)
                pts[:, 0, 0] += float(x1)
                pts[:, 0, 1] += float(y1)

        if pts is None:
            # 4x4 interior grid fallback for small / low-texture aerial boxes
            xs = np.linspace(x1 + 0.15 * (x2 - x1), x2 - 0.15 * (x2 - x1), 4, dtype=np.float32)
            ys = np.linspace(y1 + 0.15 * (y2 - y1), y2 - 0.15 * (y2 - y1), 4, dtype=np.float32)
            gx, gy = np.meshgrid(xs, ys)
            pts = np.stack([gx.ravel(), gy.ravel()], axis=-1).reshape(-1, 1, 2)

        return pts

    def sync_from_detections(self, frame_bgr: np.ndarray, boxes: list[DetectionBox]) -> None:
        """Seed LK keypoints from fresh YOLO + ByteTrack keyframe detections."""
        gray = self._to_gray(frame_bgr)
        self._prev_gray = gray
        self._tracks = [
            _LKTrackState(box=b, points=self._extract_box_points(gray, b), misses=0)
            for b in boxes
        ]

    def propagate(self, frame_bgr: np.ndarray) -> list[DetectionBox]:
        """Track keypoints via PyrLK and shift each box by its median displacement."""
        if self._prev_gray is None or not self._tracks:
            return []

        curr_gray = self._to_gray(frame_bgr)
        h, w = curr_gray.shape[:2]
        if curr_gray.shape != self._prev_gray.shape:
            self.reset()
            return []

        # Batch all active keypoints into a single calcOpticalFlowPyrLK call for speed
        counts = [len(t.points) for t in self._tracks]
        all_prev = np.concatenate([t.points for t in self._tracks], axis=0)
        all_next, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            curr_gray,
            all_prev,
            None,
            winSize=self._win_size,
            maxLevel=self._max_level,
            criteria=self._lk_criteria,
        )

        next_tracks: list[_LKTrackState] = []
        out_boxes: list[DetectionBox] = []
        offset = 0
        for trk, cnt in zip(self._tracks, counts):
            p_prev = all_prev[offset : offset + cnt]
            p_next = all_next[offset : offset + cnt] if all_next is not None else None
            st = status[offset : offset + cnt].ravel() if status is not None else np.zeros(cnt, dtype=np.uint8)
            offset += cnt

            valid_mask = st == 1
            if p_next is not None and int(np.sum(valid_mask)) >= self._min_points:
                good_prev = p_prev[valid_mask, 0, :]
                good_next = p_next[valid_mask, 0, :]
                deltas = good_next - good_prev
                dx = float(np.median(deltas[:, 0]))
                dy = float(np.median(deltas[:, 1]))

                clamped = clamp_box(
                    [trk.box.x1 + dx, trk.box.y1 + dy, trk.box.x2 + dx, trk.box.y2 + dy],
                    width=w,
                    height=h,
                )
                if clamped is not None:
                    shifted = DetectionBox(
                        x1=clamped[0],
                        y1=clamped[1],
                        x2=clamped[2],
                        y2=clamped[3],
                        conf=trk.box.conf,
                        label=trk.box.label,
                        track_id=trk.box.track_id,
                        cls_id=trk.box.cls_id,
                    )
                    surviving_pts = good_next.reshape(-1, 1, 2).astype(np.float32)
                    next_tracks.append(_LKTrackState(box=shifted, points=surviving_pts, misses=0))
                    out_boxes.append(shifted)
                    continue

            # Missed frame: keep up to max_misses before dropping
            new_misses = trk.misses + 1
            if new_misses < self._max_misses:
                next_tracks.append(
                    _LKTrackState(
                        box=trk.box,
                        points=self._extract_box_points(curr_gray, trk.box),
                        misses=new_misses,
                    )
                )
                out_boxes.append(trk.box)

        self._prev_gray = curr_gray
        self._tracks = next_tracks
        return out_boxes
