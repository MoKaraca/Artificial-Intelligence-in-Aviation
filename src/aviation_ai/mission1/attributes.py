"""
Mission 1 attribute inference:
  1. EgoCompensatedMotionEstimator:
       Scale-normalized causal tracker + interior LK optical flow vs. local background ring /
       homography / Server-or-VO pose ego-compensation fallback to classify Vehicle `motion_status`
       ("0" stationary, "1" moving, "-1" non-vehicle) across changing altitudes, first-frame
       entries, and "Above Sea" sessions.
  2. LandingSuitabilityJudge:
       Three-gate cascade for FCP/FAL `landing_status`:
         - Gate 1 (Spec Fig. 9): Frame-border containment check -> "0"
         - Gate 2 (Spec Fig. 11): 1.20x expanded parallax safety circle vs Human/Vehicle -> "0"
         - Gate 3 (Spec Fig. 10): Thermal/shadow-hardened pad crop classifier + tracked-pad
           temporal smoothing (with RGB/monochrome deterministic fallback) -> "0"
"""

from __future__ import annotations

import collections
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from aviation_ai.evaluation.scorer import compute_iou_matrix


def _box_center(box: Sequence[float]) -> np.ndarray:
    return np.array([(box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5], dtype=np.float64)


def _circle_intersects_box(cx: float, cy: float, radius: float, box: Sequence[float]) -> bool:
    x1, y1, x2, y2 = box
    closest_x = min(max(cx, x1), x2)
    closest_y = min(max(cy, y1), y2)
    dx = cx - closest_x
    dy = cy - closest_y
    return (dx * dx + dy * dy) <= (radius * radius)


def compute_ego_pixel_shift_from_pose(
    prev_xyz: Sequence[float] | None,
    curr_xyz: Sequence[float] | None,
    altitude_m: float = 50.0,
    camera_k: np.ndarray | None = None,
    frame_shape: tuple[int, int] = (1080, 1920),
) -> tuple[float, float] | None:
    """
    Convert 3D aircraft displacement `(curr_xyz - prev_xyz)` into expected 2D background
    pixel displacement `(dx_px, dy_px)` for over-sea/snow fallback when homography fails.
    """
    if prev_xyz is None or curr_xyz is None:
        return None
    dx_m = float(curr_xyz[0]) - float(prev_xyz[0])
    dy_m = float(curr_xyz[1]) - float(prev_xyz[1])
    h, w = frame_shape
    f = float(camera_k[0, 0]) if camera_k is not None else (0.85 * float(max(w, h)))
    z_eff = max(5.0, float(altitude_m))
    return (-f * dx_m / z_eff, -f * dy_m / z_eff)


class EgoCompensatedMotionEstimator:
    """
    Causal multi-frame tracker + scale-normalized interior LK flow that disentangles
    camera ego-motion from true object motion across take-off/landing altitude changes.
    """

    def __init__(
        self,
        window_size: int = 5,
        stationary_px_per_frame: float = 2.5,
        moving_px_per_frame: float = 4.5,
        stationary_box_frac: float = 0.045,
        moving_box_frac: float = 0.085,
        iou_match_thr: float = 0.20,
        max_center_dist_px: float = 85.0,
    ):
        self.window_size = int(window_size)
        self.stationary_px = float(stationary_px_per_frame)
        self.moving_px = float(moving_px_per_frame)
        self.stationary_box_frac = float(stationary_box_frac)
        self.moving_box_frac = float(moving_box_frac)
        self.iou_match_thr = float(iou_match_thr)
        self.max_center_dist_px = float(max_center_dist_px)

        self._prev_gray: np.ndarray | None = None
        self._next_track_id = 1
        # track_id -> deque of (frame_idx, box_xyxy, residual_step_px, norm_step)
        self._tracks: dict[int, collections.deque[tuple[int, list[float], float, float]]] = {}
        self._active_boxes: dict[int, list[float]] = {}
        self._frame_idx = 0
        self.last_homography: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray = None
        self._tracks.clear()
        self._active_boxes.clear()
        self._frame_idx = 0
        self._next_track_id = 1
        self.last_homography = None

    @staticmethod
    def estimate_background_homography(
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        dynamic_boxes: Sequence[Sequence[float]],
    ) -> np.ndarray | None:
        """Compute static-background 3x3 homography H (prev -> curr), masking Vehicles/Humans."""
        h, w = prev_gray.shape[:2]
        mask = np.full((h, w), 255, dtype=np.uint8)
        for box in dynamic_boxes:
            x1 = max(0, int(box[0]) - 4)
            y1 = max(0, int(box[1]) - 4)
            x2 = min(w, int(box[2]) + 4)
            y2 = min(h, int(box[3]) + 4)
            mask[y1:y2, x1:x2] = 0

        pts0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=250, qualityLevel=0.01, minDistance=12, mask=mask)
        if pts0 is None or len(pts0) < 12:
            return None

        pts1, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts0, None, winSize=(21, 21), maxLevel=3)
        if pts1 is None or status is None:
            return None

        good0 = pts0[status.ravel() == 1]
        good1 = pts1[status.ravel() == 1]
        if len(good0) < 10:
            return None

        homography, inliers = cv2.findHomography(good0, good1, cv2.RANSAC, 3.0)
        if homography is None or inliers is None or int(inliers.sum()) < 8:
            return None
        return homography

    @staticmethod
    def _project_point(homography: np.ndarray, pt: np.ndarray) -> np.ndarray:
        vec = np.array([pt[0], pt[1], 1.0], dtype=np.float64)
        proj = homography @ vec
        if abs(proj[2]) < 1e-8:
            return pt
        return proj[:2] / proj[2]

    def _estimate_interior_flow_residual(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        box: Sequence[float],
        homography: np.ndarray | None,
        ego_shift_xy: tuple[float, float] | None,
        all_dynamic_boxes: Sequence[Sequence[float]],
    ) -> float | None:
        """
        Estimate per-frame pixel displacement of a vehicle in frame `t` using LK optical flow
        inside the inner 60% of `box` minus local static-ring / homography / pose background flow.
        Solves newly-entering vehicles on their very first detected frame (`t >= 1`).
        """
        h, w = curr_gray.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in box]
        bw, bh = x2 - x1, y2 - y1
        if bw < 6.0 or bh < 6.0:
            return None

        # Determine background displacement vector (prev -> curr) at box location
        bg_flow: np.ndarray | None = None
        if homography is not None:
            try:
                h_inv = np.linalg.inv(homography)
                c_curr = _box_center(box)
                c_prev_exp = self._project_point(h_inv, c_curr)
                bg_flow = c_curr - c_prev_exp
            except np.linalg.LinAlgError:
                bg_flow = None

        if bg_flow is None:
            # Try local static background ring (1.4x .. 2.4x around box) masking dynamic objects
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            rw, rh = max(24.0, bw * 1.4), max(24.0, bh * 1.4)
            rx1 = max(0, int(cx - rw))
            ry1 = max(0, int(cy - rh))
            rx2 = min(w, int(cx + rw))
            ry2 = min(h, int(cy + rh))
            if (rx2 - rx1) >= 24 and (ry2 - ry1) >= 24:
                ring_mask = np.zeros((h, w), dtype=np.uint8)
                ring_mask[ry1:ry2, rx1:rx2] = 255
                for db in all_dynamic_boxes:
                    dx1 = max(0, int(db[0]) - 4)
                    dy1 = max(0, int(db[1]) - 4)
                    dx2 = min(w, int(db[2]) + 4)
                    dy2 = min(h, int(db[3]) + 4)
                    ring_mask[dy1:dy2, dx1:dx2] = 0
                bg_pts0 = cv2.goodFeaturesToTrack(
                    prev_gray, maxCorners=40, qualityLevel=0.01, minDistance=6, mask=ring_mask
                )
                if bg_pts0 is not None and len(bg_pts0) >= 6:
                    bg_pts1, st, _ = cv2.calcOpticalFlowPyrLK(
                        prev_gray, curr_gray, bg_pts0, None, winSize=(15, 15), maxLevel=2
                    )
                    if bg_pts1 is not None and st is not None and int(st.sum()) >= 6:
                        ok = st.ravel() == 1
                        bg_flow = np.median((bg_pts1[ok] - bg_pts0[ok]).reshape(-1, 2), axis=0).astype(np.float64)

        if bg_flow is None and ego_shift_xy is not None:
            bg_flow = np.array([float(ego_shift_xy[0]), float(ego_shift_xy[1])], dtype=np.float64)

        if bg_flow is None:
            return None

        # Track 5x5 dense interior points back from curr_gray -> prev_gray, then negate flow
        ix1 = np.clip(x1 + 0.2 * bw, 1.0, w - 2.0)
        ix2 = np.clip(x2 - 0.2 * bw, ix1 + 1.0, w - 1.0)
        iy1 = np.clip(y1 + 0.2 * bh, 1.0, h - 2.0)
        iy2 = np.clip(y2 - 0.2 * bh, iy1 + 1.0, h - 1.0)
        gx, gy = np.meshgrid(np.linspace(ix1, ix2, 5), np.linspace(iy1, iy2, 5))
        pts_curr = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32).reshape(-1, 1, 2)

        pts_prev, status, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray, prev_gray, pts_curr, None, winSize=(15, 15), maxLevel=3
        )
        if pts_prev is None or status is None or int(status.sum()) < 5:
            return None
        valid = status.ravel() == 1
        fg_flow = (pts_curr[valid] - pts_prev[valid]).reshape(-1, 2).astype(np.float64)
        residuals = np.linalg.norm(fg_flow - bg_flow[None, :], axis=1)
        return float(np.median(residuals))

    def update(
        self,
        frame_bgr: np.ndarray | None,
        detections: Sequence[Mapping[str, Any]],
        homography_prev_to_curr: np.ndarray | None = None,
        camera_ego_shift_xy: tuple[float, float] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Update tracks with current frame detections and annotate `motion_status`:
          - "0" (Stationary) or "1" (Moving) for Vehicle (cls == 0)
          - "-1" for all other classes
        """
        curr_gray = None
        if frame_bgr is not None and frame_bgr.size > 0:
            curr_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr

        dynamic_boxes = [d["box"] for d in detections if int(d["cls"]) in (0, 1)]
        homography = homography_prev_to_curr
        if homography is None and self._prev_gray is not None and curr_gray is not None:
            homography = self.estimate_background_homography(self._prev_gray, curr_gray, dynamic_boxes)
        self.last_homography = homography

        veh_indices = [i for i, d in enumerate(detections) if int(d["cls"]) == 0]
        matched_tids: dict[int, int] = {}

        if veh_indices and self._active_boxes:
            prev_tids = list(self._active_boxes.keys())
            prev_boxes = np.asarray([self._active_boxes[tid] for tid in prev_tids], dtype=np.float64)
            warped_prev_boxes = prev_boxes.copy()
            if homography is not None:
                for row_i in range(len(prev_boxes)):
                    c_old = _box_center(prev_boxes[row_i])
                    c_new = self._project_point(homography, c_old)
                    shift = c_new - c_old
                    warped_prev_boxes[row_i, [0, 2]] += shift[0]
                    warped_prev_boxes[row_i, [1, 3]] += shift[1]
            elif camera_ego_shift_xy is not None:
                warped_prev_boxes[:, [0, 2]] += float(camera_ego_shift_xy[0])
                warped_prev_boxes[:, [1, 3]] += float(camera_ego_shift_xy[1])

            curr_boxes = np.asarray([detections[idx]["box"] for idx in veh_indices], dtype=np.float64)
            ious = compute_iou_matrix(curr_boxes, warped_prev_boxes)

            used_prev: set[int] = set()
            pairs = []
            for ci in range(len(veh_indices)):
                for pi in range(len(prev_tids)):
                    c_curr = _box_center(curr_boxes[ci])
                    c_pred = _box_center(warped_prev_boxes[pi])
                    dist = float(np.linalg.norm(c_curr - c_pred))
                    iou_val = float(ious[ci, pi])
                    if iou_val >= self.iou_match_thr or dist <= self.max_center_dist_px:
                        score = iou_val * 100.0 - dist * 0.05
                        pairs.append((score, ci, pi, dist))
            pairs.sort(key=lambda x: x[0], reverse=True)

            used_curr: set[int] = set()
            for _, ci, pi, _ in pairs:
                if ci in used_curr or pi in used_prev:
                    continue
                used_curr.add(ci)
                used_prev.add(pi)
                tid = prev_tids[pi]
                matched_tids[veh_indices[ci]] = tid

        new_active: dict[int, list[float]] = {}
        annotated: list[dict[str, Any]] = [dict(d) for d in detections]

        for det_idx, det in enumerate(annotated):
            cls_id = int(det["cls"])
            if cls_id != 0:
                det["motion_status"] = "-1"
                continue

            box = [float(v) for v in det["box"]]
            box_scale = max(16.0, box[2] - box[0], box[3] - box[1])
            c_curr = _box_center(box)

            if det_idx in matched_tids:
                tid = matched_tids[det_idx]
                _, prev_box, _, _ = self._tracks[tid][-1]
                c_prev = _box_center(prev_box)
                if homography is not None:
                    c_expected = self._project_point(homography, c_prev)
                elif camera_ego_shift_xy is not None:
                    c_expected = c_prev + np.array(
                        [float(camera_ego_shift_xy[0]), float(camera_ego_shift_xy[1])], dtype=np.float64
                    )
                else:
                    c_expected = c_prev
                residual = float(np.linalg.norm(c_curr - c_expected))
                norm_step = residual / box_scale
                self._tracks[tid].append((self._frame_idx, box, residual, norm_step))
            else:
                tid = self._next_track_id
                self._next_track_id += 1
                self._tracks[tid] = collections.deque(maxlen=self.window_size)
                # Newly-entering vehicle at t >= 1: use interior LK optical flow vs background
                first_res = None
                if self._prev_gray is not None and curr_gray is not None:
                    first_res = self._estimate_interior_flow_residual(
                        self._prev_gray,
                        curr_gray,
                        box,
                        homography,
                        camera_ego_shift_xy,
                        dynamic_boxes,
                    )
                if first_res is not None:
                    self._tracks[tid].append((self._frame_idx, box, first_res, first_res / box_scale))
                else:
                    self._tracks[tid].append((self._frame_idx, box, 0.0, 0.0))

            new_active[tid] = box
            hist = list(self._tracks[tid])
            if len(hist) == 1:
                # Only trust non-zero interior flow on frame-1 entry (t >= 1)
                if self._prev_gray is not None and hist[0][2] > 0.0:
                    norm_steps = [hist[0][3]]
                else:
                    norm_steps = []
            else:
                # Drop t=0 synthetic 0.0 entry if track originated without frame-1 flow
                steps_src = hist[1:] if (hist[0][2] == 0.0 and len(hist) > 1) else hist
                norm_steps = [entry[3] for entry in steps_src]

            if not norm_steps:
                motion_str = "0"
            else:
                median_norm = float(np.median(norm_steps))
                if median_norm >= self.moving_box_frac:
                    motion_str = "1"
                elif median_norm < self.stationary_box_frac:
                    motion_str = "0"
                else:
                    mid_norm = 0.5 * (self.stationary_box_frac + self.moving_box_frac)
                    motion_str = "1" if float(np.mean(norm_steps)) >= mid_norm else "0"

            det["track_id"] = tid
            det["motion_status"] = motion_str

        stale = [
            tid for tid, q in self._tracks.items()
            if (self._frame_idx - q[-1][0]) > self.window_size
        ]
        for tid in stale:
            del self._tracks[tid]

        self._active_boxes = new_active
        self._prev_gray = curr_gray
        self._frame_idx += 1
        return annotated


class LandingSuitabilityJudge:
    """
    Three-gate cascade determining `landing_status` for FCP (2) and FAL (3):
      - Gate 1 (Spec Fig. 9): Pad partially outside image boundaries -> "0"
      - Gate 2 (Spec Fig. 11): Human/Vehicle overlapping 1.20x expanded safety circle -> "0"
      - Gate 3 (Spec Fig. 10): Learned thermal/shadow-hardened pad crop classifier (with
        tracked-pad temporal probability smoothing) or RGB/monochrome deterministic check -> "0"
    """

    def __init__(
        self,
        border_margin_px: int = 4,
        aspect_ratio_min: float = 0.72,
        parallax_safety_scale: float = 1.20,
        obstacle_prob_threshold: float = 0.50,
        crop_classifier: Callable[[np.ndarray], float] | None = None,
        interior_anomaly_frac_threshold: float = 0.025,
        enable_temporal_smoothing: bool = True,
        smooth_window: int = 3,
    ):
        self.border_margin_px = int(border_margin_px)
        self.aspect_ratio_min = float(aspect_ratio_min)
        self.parallax_safety_scale = float(parallax_safety_scale)
        self.obstacle_prob_threshold = float(obstacle_prob_threshold)
        self.crop_classifier = crop_classifier
        self.interior_anomaly_frac_threshold = float(interior_anomaly_frac_threshold)
        self.enable_temporal_smoothing = bool(enable_temporal_smoothing)
        self.smooth_window = max(1, int(smooth_window))
        self._pad_tracks: list[dict[str, Any]] = []

    def reset(self) -> None:
        self._pad_tracks.clear()

    def _is_border_clipped(self, box: Sequence[float], width: int, height: int) -> bool:
        x1, y1, x2, y2 = box
        if (
            x1 <= self.border_margin_px
            or y1 <= self.border_margin_px
            or x2 >= (width - self.border_margin_px)
            or y2 >= (height - self.border_margin_px)
        ):
            return True
        bw = max(1e-6, x2 - x1)
        bh = max(1e-6, y2 - y1)
        ratio = min(bw, bh) / max(bw, bh)
        near_edge = x1 <= 12 or y1 <= 12 or x2 >= (width - 12) or y2 >= (height - 12)
        return near_edge and (ratio < self.aspect_ratio_min)

    def _has_parallax_proximity_obstacle(
        self,
        pad_box: Sequence[float],
        obstacle_boxes: Sequence[Sequence[float]],
    ) -> bool:
        x1, y1, x2, y2 = pad_box
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        radius = 0.5 * max(x2 - x1, y2 - y1) * self.parallax_safety_scale
        return any(_circle_intersects_box(cx, cy, radius, ob) for ob in obstacle_boxes)

    def _smooth_pad_probability(self, pad_box: Sequence[float], raw_prob: float) -> float:
        if not self.enable_temporal_smoothing or self.smooth_window <= 1:
            return raw_prob
        pb = np.asarray([pad_box], dtype=np.float64)
        best_idx = -1
        best_iou = 0.35
        for idx, tr in enumerate(self._pad_tracks):
            iou = float(compute_iou_matrix(pb, np.asarray([tr["box"]], dtype=np.float64))[0, 0])
            if iou >= best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx != -1:
            tr = self._pad_tracks[best_idx]
            tr["box"] = [float(v) for v in pad_box]
            tr["probs"].append(raw_prob)
            tr["age"] = 0
            return float(np.median(list(tr["probs"])))
        q: collections.deque[float] = collections.deque([raw_prob], maxlen=self.smooth_window)
        self._pad_tracks.append({"box": [float(v) for v in pad_box], "probs": q, "age": 0})
        return raw_prob

    @staticmethod
    def _monochrome_anomaly_frac(crop: np.ndarray, inside_mask: np.ndarray) -> float:
        """
        Thermal/monochrome fallback: models clean bimodal pad (pad surface + thin emblem letters)
        via 2-center 1D intensity clustering AND checks morphological opening of the minority
        mode to catch solid hot/cold foreign blobs even when matching emblem brightness.
        """
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        vals = gray[inside_mask].astype(np.float32)
        if len(vals) < 25:
            return 0.0
        c1 = float(np.percentile(vals, 25))
        c2 = float(np.percentile(vals, 85))
        for _ in range(6):
            d1 = np.abs(vals - c1)
            d2 = np.abs(vals - c2)
            assign1 = d1 <= d2
            if np.any(assign1):
                c1 = float(np.mean(vals[assign1]))
            if np.any(~assign1):
                c2 = float(np.mean(vals[~assign1]))
        resid = np.minimum(np.abs(vals - c1), np.abs(vals - c2))
        mad = float(np.median(resid))
        thr = max(28.0, 4.5 * mad)
        off_mode_frac = float(np.mean(resid > thr))

        # Catch solid foreign blobs whose intensity matches the emblem (eroding thin letter strokes)
        ch, cw = gray.shape[:2]
        minor_center = c2 if np.sum(np.abs(vals - c2) < np.abs(vals - c1)) < (len(vals) * 0.5) else c1
        major_center = c1 if minor_center == c2 else c2
        if abs(minor_center - major_center) > 25.0:
            minor_mask = ((np.abs(gray.astype(np.float32) - minor_center) < np.abs(gray.astype(np.float32) - major_center)) & inside_mask).astype(np.uint8)
            k = max(5, min(ch, cw) // 14) | 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            opened = cv2.morphologyEx(minor_mask, cv2.MORPH_OPEN, kernel)
            blob_frac = float(np.sum(opened > 0)) / float(max(1, int(inside_mask.sum())))
        else:
            blob_frac = 0.0

        return max(off_mode_frac, blob_frac)

    def _has_interior_foreign_obstacle(self, frame_bgr: np.ndarray | None, pad_box: Sequence[float]) -> bool:
        if frame_bgr is None or frame_bgr.size == 0:
            return False
        h, w = frame_bgr.shape[:2]
        x1 = max(0, int(round(pad_box[0])))
        y1 = max(0, int(round(pad_box[1])))
        x2 = min(w, int(round(pad_box[2])))
        y2 = min(h, int(round(pad_box[3])))
        if (x2 - x1) < 16 or (y2 - y1) < 16:
            return False

        crop = frame_bgr[y1:y2, x1:x2]
        if self.crop_classifier is not None:
            raw_prob = float(self.crop_classifier(crop))
            eff_prob = self._smooth_pad_probability(pad_box, raw_prob)
            return eff_prob >= self.obstacle_prob_threshold

        ch, cw = crop.shape[:2]
        yy, xx = np.ogrid[:ch, :cw]
        cy, cx = ch * 0.5, cw * 0.5
        r_limit = min(ch, cw) * 0.36
        inside_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (r_limit ** 2)
        if int(inside_mask.sum()) < 25:
            return False

        is_monochrome = (crop.ndim == 2) or (
            float(np.mean(np.abs(crop[:, :, 0].astype(np.int16) - crop[:, :, 2].astype(np.int16)))) < 4.0
        )
        if is_monochrome:
            frac = self._monochrome_anomaly_frac(crop, inside_mask)
            return frac >= self.interior_anomaly_frac_threshold

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        pixels_bgr = crop[inside_mask].astype(np.float32)
        pixels_hsv = hsv[inside_mask].astype(np.float32)

        non_white = ~((pixels_hsv[:, 1] < 55.0) & (pixels_hsv[:, 2] > 180.0))
        ref_pool = pixels_bgr[non_white] if int(non_white.sum()) >= 15 else pixels_bgr
        dominant_bgr = np.median(ref_pool, axis=0)

        color_dist = np.linalg.norm(pixels_bgr - dominant_bgr[None, :], axis=1)
        is_white_emblem = (pixels_hsv[:, 1] < 60.0) & (pixels_hsv[:, 2] > 175.0)
        anomalous = (color_dist > 55.0) & (~is_white_emblem)
        frac = float(np.mean(anomalous))
        return frac >= self.interior_anomaly_frac_threshold

    def evaluate(
        self,
        frame_bgr: np.ndarray | None,
        detections: Sequence[Mapping[str, Any]],
        frame_shape: tuple[int, int] | None = None,
    ) -> list[dict[str, Any]]:
        """Annotate `landing_status` on detections (`"-1"` for non-pads, `"0"`/`"1"` for FCP/FAL)."""
        if frame_shape is not None:
            height, width = int(frame_shape[0]), int(frame_shape[1])
        elif frame_bgr is not None:
            height, width = frame_bgr.shape[:2]
        else:
            raise ValueError("Either frame_bgr or frame_shape must be provided.")

        for tr in self._pad_tracks:
            tr["age"] += 1
        self._pad_tracks = [tr for tr in self._pad_tracks if tr["age"] <= 4]

        obstacle_boxes = [d["box"] for d in detections if int(d["cls"]) in (0, 1)]
        annotated: list[dict[str, Any]] = []

        for det in detections:
            out = dict(det)
            cls_id = int(out["cls"])
            if cls_id not in (2, 3):
                out["landing_status"] = "-1"
                annotated.append(out)
                continue

            box = out["box"]
            if self._is_border_clipped(box, width=width, height=height):
                out["landing_status"] = "0"
                out["landing_reason"] = "border_clipped"
            elif self._has_parallax_proximity_obstacle(box, obstacle_boxes):
                out["landing_status"] = "0"
                out["landing_reason"] = "object_proximity_or_overlap"
            elif self._has_interior_foreign_obstacle(frame_bgr, box):
                out["landing_status"] = "0"
                out["landing_reason"] = "interior_foreign_object"
            else:
                out["landing_status"] = "1"
                out["landing_reason"] = "clear"

            annotated.append(out)

        return annotated
