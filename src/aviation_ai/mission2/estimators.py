"""
Mission 2 Visual Odometry Backends (2 solutions to benchmark head-to-head):
  - M2-A (Flagship): HybridMaskedVO — static-masked feature matching + Essential/Homography
    + optional DepthAnything-V2 metric altitude tracker, paired with OnlineHealthCalibrator.
  - M2-B (Benchmark): ORBSLAM3Adapter — clean wrapper around ORB-SLAM3 monocular pose outputs
    for FDR comparison tables against M2-A.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Sequence

import cv2
import numpy as np


class VisualOdometryBackend(ABC):
    """Unified interface for Mission 2 monocular VO backends."""

    @abstractmethod
    def reset(self) -> None:
        """Reset internal VO pose state at session start."""

    @abstractmethod
    def step(
        self,
        frame_bgr: np.ndarray,
        dynamic_boxes: Sequence[Sequence[float]] = (),
    ) -> tuple[np.ndarray, bool]:
        """
        Estimate cumulative uncalibrated camera displacement (x, y, z) relative to frame 0.
        Returns (xyz_position, tracking_ok).
        """


class HybridMaskedVO(VisualOdometryBackend):
    """
    Solution M2-A baseline: Static-masked optical flow / keypoint VO with pluggable
    learned matcher (SuperPoint+LightGlue) and monocular depth altitude estimator.
    """

    def __init__(
        self,
        camera_k: np.ndarray | None = None,
        min_inliers: int = 12,
        learned_matcher: Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
        depth_estimator: Callable[[np.ndarray], float] | None = None,
    ):
        self.camera_k = camera_k
        self.min_inliers = int(min_inliers)
        self.learned_matcher = learned_matcher
        self.depth_estimator = depth_estimator

        self._prev_gray: np.ndarray | None = None
        self._pos = np.zeros(3, dtype=np.float64)
        self._rot = np.eye(3, dtype=np.float64)
        self._prev_depth_scale: float | None = None

    def reset(self) -> None:
        self._prev_gray = None
        self._pos = np.zeros(3, dtype=np.float64)
        self._rot = np.eye(3, dtype=np.float64)
        self._prev_depth_scale = None

    @staticmethod
    def _default_k(width: int, height: int) -> np.ndarray:
        f = 0.85 * float(max(width, height))
        return np.array(
            [[f, 0.0, width * 0.5], [0.0, f, height * 0.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @staticmethod
    def _build_static_mask(shape: tuple[int, int], dynamic_boxes: Sequence[Sequence[float]]) -> np.ndarray:
        h, w = shape
        mask = np.full((h, w), 255, dtype=np.uint8)
        for box in dynamic_boxes:
            x1 = max(0, int(box[0]) - 6)
            y1 = max(0, int(box[1]) - 6)
            x2 = min(w, int(box[2]) + 6)
            y2 = min(h, int(box[3]) + 6)
            mask[y1:y2, x1:x2] = 0
        return mask

    def step(
        self,
        frame_bgr: np.ndarray,
        dynamic_boxes: Sequence[Sequence[float]] = (),
    ) -> tuple[np.ndarray, bool]:
        if frame_bgr is None or frame_bgr.size == 0:
            return self._pos.copy(), False

        curr_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        h, w = curr_gray.shape[:2]

        if self._prev_gray is None:
            self._prev_gray = curr_gray
            if self.depth_estimator is not None:
                self._prev_depth_scale = float(self.depth_estimator(frame_bgr))
            return self._pos.copy(), True

        mask = self._build_static_mask((h, w), dynamic_boxes)
        if self.learned_matcher is not None:
            good0, good1 = self.learned_matcher(self._prev_gray, curr_gray, mask)
        else:
            pts0 = cv2.goodFeaturesToTrack(
                self._prev_gray, maxCorners=400, qualityLevel=0.01, minDistance=14, mask=mask
            )
            if pts0 is None or len(pts0) < self.min_inliers:
                self._prev_gray = curr_gray
                return self._pos.copy(), False
            pts1, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, curr_gray, pts0, None, winSize=(21, 21), maxLevel=3
            )
            if pts1 is None or status is None:
                self._prev_gray = curr_gray
                return self._pos.copy(), False
            valid = status.ravel() == 1
            good0 = pts0[valid].reshape(-1, 2)
            good1 = pts1[valid].reshape(-1, 2)

        if len(good0) < self.min_inliers:
            self._prev_gray = curr_gray
            return self._pos.copy(), False

        # Median flow magnitude check: pure stationary or near-static frame
        flow_vecs = good1 - good0
        median_flow = np.median(flow_vecs, axis=0)
        flow_norm = float(np.linalg.norm(median_flow))

        k_mat = self.camera_k if self.camera_k is not None else self._default_k(w, h)
        if flow_norm < 0.05:
            self._prev_gray = curr_gray
            return self._pos.copy(), True

        e_mat, e_mask = cv2.findEssentialMat(good0, good1, k_mat, method=cv2.RANSAC, prob=0.999, threshold=1.5)
        if e_mat is None or e_mask is None or int(e_mask.sum()) < self.min_inliers:
            # Planar nadir fallback: normalized pixel displacement scaled by focal length
            dx = -float(median_flow[0]) / k_mat[0, 0]
            dy = -float(median_flow[1]) / k_mat[1, 1]
            self._pos += self._rot @ np.array([dx, dy, 0.0], dtype=np.float64)
            self._prev_gray = curr_gray
            return self._pos.copy(), True

        inliers, r_rel, t_rel, _ = cv2.recoverPose(e_mat, good0, good1, k_mat, mask=e_mask)
        if inliers < self.min_inliers:
            self._prev_gray = curr_gray
            return self._pos.copy(), False

        # Scale unit translation proportional to normalized apparent pixel displacement
        # (Sim(3) OnlineHealthCalibrator subsequently recovers exact metric scale from healthy frames)
        step_scale = flow_norm / float(max(w, h)) * 10.0
        step_vec = self._rot @ (t_rel.reshape(3) * step_scale)
        self._pos += step_vec
        self._rot = r_rel @ self._rot

        if self.depth_estimator is not None:
            curr_depth = float(self.depth_estimator(frame_bgr))
            if self._prev_depth_scale is not None:
                self._pos[2] += (curr_depth - self._prev_depth_scale)
            self._prev_depth_scale = curr_depth

        self._prev_gray = curr_gray
        return self._pos.copy(), True


class ORBSLAM3Adapter(VisualOdometryBackend):
    """
    Solution M2-B adapter wrapping an external ORB-SLAM3 runner/trajectory callback
    with Mission 1 dynamic masking support for head-to-head FDR benchmarking against M2-A.
    """

    def __init__(self, slam_step_fn: Callable[[np.ndarray, Sequence[Sequence[float]]], tuple[np.ndarray, bool]] | None = None):
        self.slam_step_fn = slam_step_fn
        self._last_pos = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        self._last_pos = np.zeros(3, dtype=np.float64)

    def step(
        self,
        frame_bgr: np.ndarray,
        dynamic_boxes: Sequence[Sequence[float]] = (),
    ) -> tuple[np.ndarray, bool]:
        if self.slam_step_fn is None:
            return self._last_pos.copy(), False
        pos, ok = self.slam_step_fn(frame_bgr, dynamic_boxes)
        pos_arr = np.asarray(pos, dtype=np.float64).reshape(3)
        if ok:
            self._last_pos = pos_arr.copy()
        return self._last_pos.copy(), bool(ok)
