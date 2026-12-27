"""
Sequential resident inference client connecting Mission 1 + Mission 2 + Mission 3
with CorruptFrameDetector, LatencyGovernor, IdempotentFrameLedger, and Schemas.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np
import torch

from aviation_ai.mission1.attributes import (
    EgoCompensatedMotionEstimator,
    LandingSuitabilityJudge,
    compute_ego_pixel_shift_from_pose,
)
from aviation_ai.mission1.pad_classifier import PadObstacleClassifier
from aviation_ai.mission1.postprocess import CausalTrackletFilter, weighted_boxes_fusion_and_dedup
from aviation_ai.mission2.estimators import VisualOdometryBackend
from aviation_ai.mission2.kalman_calibrator import OnlineHealthCalibrator
from aviation_ai.mission3.matcher import BaseMission3Matcher
from aviation_ai.server.resilience import (
    CorruptFrameDetector,
    IdempotentFrameLedger,
    LatencyGovernor,
)
from aviation_ai.server.schemas import format_frame_prediction, parse_server_frame_entry

DEFAULT_PAD_CLF_PATH = Path(__file__).resolve().parents[3] / "runs" / "pad_classifier" / "best_pad_classifier.pt"


class CompetitionServerClient:
    """
    Maintains resident M1/M2/M3 models in memory and processes frames strictly one-at-a-time.
    """

    def __init__(
        self,
        user_url: str,
        detector_fn: Callable[[np.ndarray, dict[str, Any]], Sequence[Mapping[str, Any]]],
        vo_backend: VisualOdometryBackend,
        m3_matcher: BaseMission3Matcher | None = None,
        ledger: IdempotentFrameLedger | None = None,
        total_frames: int = 2250,
        session_budget_s: float = 3600.0,
        cls_url_prefix: str | None = None,
        pad_classifier: Callable[[np.ndarray], float] | str | Path | None = None,
        tracklet_filter: CausalTrackletFilter | None = None,
        blackout_max_coast_frames: int = 0,
        default_altitude_m: float = 50.0,
    ):
        self.user_url = user_url
        self.detector_fn = detector_fn
        self.vo_backend = vo_backend
        self.m3_matcher = m3_matcher
        self.ledger = ledger or IdempotentFrameLedger(":memory:")
        self.cls_url_prefix = cls_url_prefix
        self.tracklet_filter = tracklet_filter
        self.blackout_max_coast_frames = max(0, int(blackout_max_coast_frames))
        self.default_altitude_m = float(default_altitude_m)

        resolved_pad_clf = self._resolve_pad_classifier(pad_classifier)
        self.motion_estimator = EgoCompensatedMotionEstimator()
        self.landing_judge = LandingSuitabilityJudge(crop_classifier=resolved_pad_clf)
        self.calibrator = OnlineHealthCalibrator()
        self.corrupt_detector = CorruptFrameDetector()
        self.governor = LatencyGovernor(total_frames=total_frames, session_budget_s=session_budget_s)

        self._m3_base_stride = m3_matcher.search_stride if m3_matcher is not None else 2
        self._pred_id = 1
        self._last_valid_m1: list[dict[str, Any]] = []
        self._last_valid_m3: list[dict[str, Any]] = []
        self._prev_gray: np.ndarray | None = None
        self._consecutive_blackouts: int = 0
        self._prev_pose_xyz: np.ndarray | None = None
        self._last_pose_delta_xyz: np.ndarray | None = None

    @staticmethod
    def _resolve_pad_classifier(
        pad_classifier: Callable[[np.ndarray], float] | str | Path | None,
    ) -> Callable[[np.ndarray], float] | None:
        if callable(pad_classifier):
            return pad_classifier
        ckpt_path: Path | None = None
        if isinstance(pad_classifier, (str, Path)):
            ckpt_path = Path(pad_classifier)
        elif DEFAULT_PAD_CLF_PATH.is_file():
            ckpt_path = DEFAULT_PAD_CLF_PATH
        if ckpt_path is not None and ckpt_path.is_file():
            device = "0" if torch.cuda.is_available() else "cpu"
            return PadObstacleClassifier.load(ckpt_path, device=device)
        return None

    @staticmethod
    def _shift_detections(
        dets: Sequence[Mapping[str, Any]],
        shift_xy: tuple[float, float] | None,
    ) -> list[dict[str, Any]]:
        if shift_xy is None:
            return [dict(d) for d in dets]
        dx, dy = float(shift_xy[0]), float(shift_xy[1])
        out: list[dict[str, Any]] = []
        for d in dets:
            item = dict(d)
            b = item["box"]
            item["box"] = [float(b[0]) + dx, float(b[1]) + dy, float(b[2]) + dx, float(b[3]) + dy]
            out.append(item)
        return out

    def process_one_frame(
        self,
        frame_meta: Mapping[str, Any],
        frame_bgr: np.ndarray | None,
        frames_done: int = 0,
    ) -> dict[str, Any]:
        meta = parse_server_frame_entry(frame_meta)
        policy = self.governor.get_policy(frames_done=frames_done)
        health_report = self.corrupt_detector.inspect(frame_bgr)

        if health_report.status == "BLACK_OR_LOST":
            self._consecutive_blackouts += 1
            pos_xyz = self.calibrator.step(
                raw_vo_xyz=None,
                health_status=meta["health_status"],
                server_gt_xyz=meta["gt_xyz"],
                visual_ok=False,
            )
            if self._consecutive_blackouts <= self.blackout_max_coast_frames:
                ego_shift = compute_ego_pixel_shift_from_pose(
                    self._prev_pose_xyz,
                    np.asarray(pos_xyz, dtype=np.float64),
                    altitude_m=self.default_altitude_m,
                )
                m1_final = self._shift_detections(self._last_valid_m1, ego_shift)
                m3_final = self._shift_detections(self._last_valid_m3, ego_shift)
            else:
                m1_final = []
                m3_final = []
        elif health_report.status == "FROZEN_DUPLICATE":
            self._consecutive_blackouts = 0
            m1_final = list(self._last_valid_m1)
            m3_final = list(self._last_valid_m3)
            pos_xyz = self.calibrator.step(
                raw_vo_xyz=None,
                health_status=meta["health_status"],
                server_gt_xyz=meta["gt_xyz"],
                visual_ok=False,
            )
        else:
            self._consecutive_blackouts = 0
            img = health_report.cleaned_frame
            assert img is not None
            h, w = img.shape[:2]
            curr_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

            raw_m1 = self.detector_fn(img, policy)
            if getattr(self.detector_fn, "already_fused", False):
                fused_m1 = [dict(d) for d in raw_m1]
            else:
                fused_m1 = weighted_boxes_fusion_and_dedup(raw_m1, frame_shape=(h, w))

            # Estimate shared static-background homography once for TrackletFilter + MotionEstimator
            dyn_boxes = [d["box"] for d in fused_m1 if int(d["cls"]) in (0, 1)]
            homography = (
                EgoCompensatedMotionEstimator.estimate_background_homography(
                    self._prev_gray, curr_gray, dyn_boxes
                )
                if self._prev_gray is not None
                else None
            )

            if self.tracklet_filter is not None:
                fused_m1 = self.tracklet_filter.update(
                    fused_m1,
                    homography_prev_to_curr=homography,
                    frame_shape=(h, w),
                    diff_mad=health_report.diff_mad,
                )

            # Compute pose-based ego shift fallback for "Above Sea"/snow when homography is None
            ego_shift_xy: tuple[float, float] | None = None
            if meta["gt_xyz"] is not None and self._prev_pose_xyz is not None:
                ego_shift_xy = compute_ego_pixel_shift_from_pose(
                    self._prev_pose_xyz,
                    meta["gt_xyz"],
                    altitude_m=self.default_altitude_m,
                    frame_shape=(h, w),
                )
            elif self._last_pose_delta_xyz is not None and self._prev_pose_xyz is not None:
                ego_shift_xy = compute_ego_pixel_shift_from_pose(
                    np.zeros(3, dtype=np.float64),
                    self._last_pose_delta_xyz,
                    altitude_m=self.default_altitude_m,
                    frame_shape=(h, w),
                )

            m1_motion = self.motion_estimator.update(
                img,
                fused_m1,
                homography_prev_to_curr=homography,
                camera_ego_shift_xy=ego_shift_xy,
            )
            m1_final = self.landing_judge.evaluate(img, m1_motion)
            self._last_valid_m1 = m1_final
            self._prev_gray = curr_gray

            dynamic_boxes = [d["box"] for d in m1_final if int(d["cls"]) in (0, 1)]
            raw_vo_xyz, vo_ok = self.vo_backend.step(img, dynamic_boxes=dynamic_boxes)
            pos_xyz = self.calibrator.step(
                raw_vo_xyz=raw_vo_xyz,
                health_status=meta["health_status"],
                server_gt_xyz=meta["gt_xyz"],
                visual_ok=vo_ok,
            )
            pos_arr = np.asarray(pos_xyz, dtype=np.float64)
            if self._prev_pose_xyz is not None:
                self._last_pose_delta_xyz = pos_arr - self._prev_pose_xyz
            self._prev_pose_xyz = pos_arr

            if self.m3_matcher is not None:
                if policy["mode"] == "FULL":
                    self.m3_matcher.search_stride = self._m3_base_stride
                else:
                    self.m3_matcher.search_stride = max(self._m3_base_stride, int(policy["m3_search_stride"]))
                m3_final = self.m3_matcher.match_frame(img)
                self._last_valid_m3 = m3_final
            else:
                m3_final = []

        payload = format_frame_prediction(
            prediction_id=self._pred_id,
            user_url=self.user_url,
            frame_url=str(meta["url"]),
            detected_objects=m1_final,
            translation_xyz=pos_xyz,
            detected_undefined_objects=m3_final,
            cls_url_prefix=self.cls_url_prefix,
        )
        self._pred_id += 1
        return payload

    def run_mock_session(self, session) -> dict[str, Any]:
        """Execute sequential session against MockCompetitionSession with idempotent ledger."""
        self.governor.reset()
        self.corrupt_detector.reset()
        self.motion_estimator.reset()
        self.landing_judge.reset()
        self.vo_backend.reset()
        self.calibrator.reset()
        if self.tracklet_filter is not None:
            self.tracklet_filter.reset()
        self._prev_gray = None
        self._consecutive_blackouts = 0
        self._prev_pose_xyz = None
        self._last_pose_delta_xyz = None
        self._last_valid_m1 = []
        self._last_valid_m3 = []

        if self.m3_matcher is not None:
            self.m3_matcher.reset_session()
            refs = session.get_references()
            if refs:
                self.m3_matcher.register_references(refs)

        idx = 0
        while True:
            nxt = session.get_next_frame()
            if nxt is None:
                break
            meta, img = nxt
            frame_key = str(meta["url"])
            if self.ledger.has_sent(frame_key):
                break

            payload = self.process_one_frame(meta, img, frames_done=idx)
            payload_json = json.dumps(payload, sort_keys=True)
            if self.ledger.mark_in_flight(frame_key, payload_json):
                resp = session.submit_result(payload)
                if resp.get("accepted"):
                    self.ledger.mark_sent(frame_key)
            idx += 1

        return session.score_session()
