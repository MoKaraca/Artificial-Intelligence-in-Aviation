"""
Local Mock Competition Server simulating Spec §8 sequential frame polling,
health_status=1 -> 0 GPS drops, and corrupt frames, followed by exact Spec §9 scoring.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

import numpy as np

from aviation_ai.evaluation.scorer import (
    evaluate_mission1,
    evaluate_mission2,
    evaluate_mission3,
)
from aviation_ai.server.schemas import parse_server_frame_entry


class MockCompetitionSession:
    """
    Simulates TEKNOFEST server stateful sequential frame distribution + rate-limit rule:
      - Client fetches one frame metadata dict at a time.
      - Duplicate submissions for the same frame URL are flagged as protocol violations.
      - Scores Mission 1, Mission 2, and Mission 3 at session end using Spec §9.
    """

    def __init__(self, frames: Sequence[Mapping[str, Any]], references: Mapping[Any, np.ndarray] | None = None):
        self._frames = list(frames)
        self._references = dict(references or {})
        self._cursor = 0
        self._submitted: dict[str, dict[str, Any]] = {}
        self.duplicate_violations = 0

    def get_references(self) -> dict[Any, np.ndarray]:
        return dict(self._references)

    def get_next_frame(self) -> tuple[dict[str, Any], np.ndarray] | None:
        if self._cursor >= len(self._frames):
            return None
        item = self._frames[self._cursor]
        meta = {
            "url": item["url"],
            "image_url": item.get("image_url", item["url"]),
            "video_name": item.get("video_name", "mock_session"),
            "session": item.get("session", "mock_session/1"),
            "translation_x": item.get("translation_x", "NaN"),
            "translation_y": item.get("translation_y", "NaN"),
            "translation_z": item.get("translation_z", "NaN"),
            "health_status": item.get("health_status", 0),
        }
        return meta, item["image"]

    def submit_result(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        frame_url = str(payload["frame"])
        if frame_url in self._submitted:
            # Spec §2.1.3: first result kept, extra submissions risk rate-limit penalty
            self.duplicate_violations += 1
            return {"accepted": False, "reason": "duplicate_frame_submission"}

        self._submitted[frame_url] = copy.deepcopy(dict(payload))
        self._cursor += 1
        return {"accepted": True, "frames_completed": self._cursor, "total": len(self._frames)}

    def score_session(self) -> dict[str, Any]:
        m1_preds: dict[str, list[dict[str, Any]]] = {}
        m1_gts: dict[str, list[dict[str, Any]]] = {}
        m3_preds: dict[str, list[dict[str, Any]]] = {}
        m3_gts: dict[str, list[dict[str, Any]]] = {}
        pred_xyz: list[list[float]] = []
        gt_xyz: list[list[float]] = []

        for item in self._frames:
            furl = str(item["url"])
            sub = self._submitted.get(furl, {})
            m1_preds[furl] = list(sub.get("detected_objects", []))
            m1_gts[furl] = list(item.get("gt_objects", []))
            m3_preds[furl] = list(sub.get("detected_undefined_objects", []))
            m3_gts[furl] = list(item.get("gt_undefined_objects", []))

            trans_list = sub.get("detected_translations", [])
            if trans_list:
                t0 = trans_list[0]
                pred_xyz.append([float(t0["translation_x"]), float(t0["translation_y"]), float(t0["translation_z"])])
            else:
                pred_xyz.append([0.0, 0.0, 0.0])

            gt_p = item.get("gt_xyz", [0.0, 0.0, 0.0])
            gt_xyz.append([float(gt_p[0]), float(gt_p[1]), float(gt_p[2])])

        m1_res = evaluate_mission1(m1_preds, m1_gts)
        m2_res = evaluate_mission2(pred_xyz, gt_xyz)
        m3_res = evaluate_mission3(
            m3_preds, m3_gts, object_ids=list(self._references.keys()) if self._references else None
        )
        return {
            "submitted_frames": len(self._submitted),
            "expected_frames": len(self._frames),
            "duplicate_violations": self.duplicate_violations,
            "mission1": m1_res,
            "mission2": m2_res,
            "mission3": m3_res,
        }
