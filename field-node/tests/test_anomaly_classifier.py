"""Unit tests for ground projection, DBSCAN clustering, PCA classification, and JPEG crops."""

import base64
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.anomaly_classifier import (  # noqa: E402
    CollisionChainAnomalyTracker,
    DetectionBox,
    annotate_frame,
    classify_clusters,
    encode_snapshot_b64,
)
from app.config import parse_cli_overrides  # noqa: E402
from app.detector import SimDetector  # noqa: E402
from app.main import apply_anomaly_config_update  # noqa: E402


def test_linear_queue_classified_low_risk():
    # 9 people lined up horizontally (~1m apart on ground at 10m alt, 1280px width)
    boxes = [
        DetectionBox(260 + i * 75, 340, 284 + i * 75, 376, 0.92)
        for i in range(9)
    ]
    clusters = classify_clusters(boxes, img_w=1280, img_h=720, alt_m=10.0, eps_m=2.0)
    assert len(clusters) == 1
    assert clusters[0].classification == "Normal Queue Formation"
    assert clusters[0].risk_level == "low"
    assert clusters[0].aspect_ratio >= 2.2


def test_dense_irregular_crowd_classified_high_risk():
    # Tight 2D grid of 12 people (~0.5m spacing) -> low AR, high density
    boxes = []
    for r in range(3):
        for c in range(4):
            cx = 600 + c * 32
            cy = 320 + r * 32
            boxes.append(DetectionBox(cx - 10, cy - 14, cx + 10, cy + 14, 0.9))

    clusters = classify_clusters(boxes, img_w=1280, img_h=720, alt_m=10.0, eps_m=2.0)
    assert len(clusters) == 1
    assert clusters[0].classification == "Irregular Crowd / Stampede Risk"
    assert clusters[0].risk_level == "high"
    assert clusters[0].person_count == 12


def test_encode_snapshot_produces_valid_jpeg():
    frame = np.full((720, 1280, 3), (30, 40, 50), dtype=np.uint8)
    b64 = encode_snapshot_b64(frame, (100, 120, 300, 320))
    assert len(b64) > 200
    raw = base64.b64decode(b64, validate=True)
    assert raw.startswith(b"\xff\xd8")
    assert raw.endswith(b"\xff\xd9")


def test_sim_detector_assigns_deterministic_track_ids_and_annotates_trails():
    frame = np.full((720, 1280, 3), (20, 20, 20), dtype=np.uint8)
    det = SimDetector()
    boxes0 = det.detect(frame, frame_idx=0)
    boxes1 = det.detect(frame, frame_idx=1)
    assert all(b.track_id is not None for b in boxes0)
    assert [b.track_id for b in boxes0] == [b.track_id for b in boxes1]

    history = {
        b0.track_id: [b0.center_px, b1.center_px]
        for b0, b1 in zip(boxes0, boxes1)
        if b0.track_id is not None
    }
    annotated = annotate_frame(
        frame,
        boxes1,
        [],
        {"mode": "AUTO", "baro_alt_m": 10.0},
        fps=30.0,
        track_history=history,
    )
    assert annotated.shape == frame.shape
    assert not np.array_equal(annotated, frame)


def _make_chain_boxes(count: int, step_px: float = 20.0, start_tid: int = 1) -> list[DetectionBox]:
    """Create overlapping horizontal chain of human boxes (width 24px -> step<=24 touches)."""
    return [
        DetectionBox(
            100.0 + i * step_px,
            200.0,
            124.0 + i * step_px,
            240.0,
            0.85,
            label="human",
            track_id=start_tid + i,
            cls_id=1,
        )
        for i in range(count)
    ]


def test_colliding_chain_triggers_only_after_persist_duration():
    tracker = CollisionChainAnomalyTracker(min_people=5, persist_s=5.0, grace_s=1.0, box_expand=1.0)
    chain = _make_chain_boxes(5, step_px=20.0)  # A does not touch E directly, connected via B-C-D

    assert tracker.update(chain, 1920, 1080, 0.0) == []
    assert tracker.update(chain, 1920, 1080, 4.9) == []

    res = tracker.update(chain, 1920, 1080, 5.0)
    assert len(res) == 1
    assert res[0].person_count == 5
    assert res[0].member_indices == (0, 1, 2, 3, 4)
    assert res[0].duration_s == 5.0
    assert res[0].risk_level == "high"
    assert res[0].classification == "Colliding Group Anomaly"


def test_colliding_chain_respects_configurable_min_people_and_strict_gap():
    tracker5 = CollisionChainAnomalyTracker(min_people=5, persist_s=5.0, grace_s=1.0, box_expand=1.0)
    chain4 = _make_chain_boxes(4, step_px=20.0)
    for t in (0.0, 3.0, 6.0, 10.0):
        assert tracker5.update(chain4, 1920, 1080, t) == []

    # 2px gap between boxes (width 24, step 26) -> strict expand=1.0 keeps them separate
    separate5 = _make_chain_boxes(5, step_px=26.0)
    for t in (0.0, 3.0, 6.0, 10.0):
        assert tracker5.update(separate5, 1920, 1080, t) == []

    # Configurable lower threshold (min_people=3) triggers on 3 colliding people
    tracker3 = CollisionChainAnomalyTracker(min_people=3, persist_s=5.0, grace_s=1.0, box_expand=1.0)
    chain3 = _make_chain_boxes(3, step_px=20.0)
    assert tracker3.update(chain3, 1920, 1080, 0.0) == []
    assert len(tracker3.update(chain3, 1920, 1080, 5.0)) == 1


def test_colliding_chain_grace_window_tolerates_brief_flicker_and_resets_after_break():
    tracker = CollisionChainAnomalyTracker(
        min_people=5, persist_s=5.0, grace_s=1.0, box_expand=1.0, hold_s=0.0
    )
    chain5 = _make_chain_boxes(5, step_px=20.0)
    chain4 = chain5[:4]

    assert tracker.update(chain5, 1920, 1080, 0.0) == []
    assert tracker.update(chain5, 1920, 1080, 4.0) == []
    # Brief 0.4s flicker (< grace_s=1.0) holds timer
    assert tracker.update(chain4, 1920, 1080, 4.4) == []
    assert len(tracker.update(chain5, 1920, 1080, 5.0)) == 1

    # Real break longer than grace_s=1.0 resets the timer (with hold_s=0.0)
    assert tracker.update(chain4, 1920, 1080, 6.2) == []
    assert tracker.update(chain5, 1920, 1080, 6.5) == []  # restarts at 6.5s
    assert tracker.update(chain5, 1920, 1080, 11.0) == []
    assert len(tracker.update(chain5, 1920, 1080, 11.5)) == 1


def test_confirmed_anomaly_tracked_hold_follows_members_and_expires():
    tracker = CollisionChainAnomalyTracker(
        min_people=5, persist_s=5.0, grace_s=1.0, box_expand=1.0, hold_s=2.0
    )
    chain5 = _make_chain_boxes(5, step_px=20.0, start_tid=1)

    assert tracker.update(chain5, 1920, 1080, 0.0) == []
    confirmed0 = tracker.update(chain5, 1920, 1080, 5.0)
    assert len(confirmed0) == 1
    assert confirmed0[0].group_id == 1
    orig_bbox = confirmed0[0].bbox_xyxy

    # At t=6.0s (1.0s <= hold_s=2.0), surviving tracked members shift right -> blue box MUST follow
    shifted4 = [
        DetectionBox(b.x1 + 30.0, b.y1 + 10.0, b.x2 + 30.0, b.y2 + 10.0, b.conf, label=b.label, track_id=b.track_id, cls_id=1)
        for b in chain5[:4]
    ]
    held = tracker.update(shifted4, 1920, 1080, 6.0)
    assert len(held) == 1
    assert held[0].group_id == 1
    assert held[0].bbox_xyxy != orig_bbox
    assert held[0].bbox_xyxy[0] == int(shifted4[0].x1)
    assert held[0].bbox_xyxy[1] == int(shifted4[0].y1)
    assert held[0].member_indices == (0, 1, 2, 3)
    assert held[0].person_count == 5
    last_tracked_bbox = held[0].bbox_xyxy

    # At t=6.8s (1.8s <= hold_s=2.0), temporary full occlusion retains the last tracked bbox
    occluded = tracker.update([], 1920, 1080, 6.8)
    assert len(occluded) == 1
    assert occluded[0].group_id == 1
    assert occluded[0].bbox_xyxy == last_tracked_bbox
    assert occluded[0].member_indices == ()

    # At t=7.2s (2.2s > hold_s=2.0 since last_seen_s=5.0), anomaly clears cleanly
    assert tracker.update([], 1920, 1080, 7.2) == []


def test_colliding_chain_runtime_update_config_and_ws_helper():
    tracker = CollisionChainAnomalyTracker(min_people=5, persist_s=2.0, grace_s=1.0, hold_s=2.0)
    runtime_anomaly = {
        "enabled": True,
        "min_people": 5,
        "persist_s": 2.0,
        "hold_s": 2.0,
        "box_expand": 1.0,
        "color_bgr": (235, 100, 30),
    }

    # Reject invalid min_people < 2 without mutating state
    ok_bad, reason_bad, snap_bad = apply_anomaly_config_update(
        {"min_people": 1}, runtime_anomaly, tracker
    )
    assert ok_bad is False
    assert "min_people" in reason_bad
    assert snap_bad["min_people"] == 5

    # Accept valid live update: lower threshold to 3 humans
    ok_good, _, snap_good = apply_anomaly_config_update(
        {"min_people": 3, "hold_s": 2.0, "color_bgr": [235, 100, 30]},
        runtime_anomaly,
        tracker,
    )
    assert ok_good is True
    assert snap_good["min_people"] == 3
    assert snap_good["color_bgr"] == [235, 100, 30]
    assert tracker.get_config()["min_people"] == 3

    chain3 = _make_chain_boxes(3, step_px=20.0)
    assert tracker.update(chain3, 1280, 720, 0.0) == []
    res = tracker.update(chain3, 1280, 720, 2.0)
    assert len(res) == 1
    assert res[0].group_id == 1
    assert res[0].person_count == 3


def test_confirmed_anomaly_hold_refreshes_on_recollision():
    tracker = CollisionChainAnomalyTracker(
        min_people=5, persist_s=5.0, grace_s=1.0, box_expand=1.0, hold_s=4.0
    )
    chain5 = _make_chain_boxes(5, step_px=20.0, start_tid=1)

    assert tracker.update(chain5, 1920, 1080, 0.0) == []
    assert len(tracker.update(chain5, 1920, 1080, 5.0)) == 1
    assert len(tracker.update([], 1920, 1080, 7.0)) == 1
    # Re-colliding at t=8.0s refreshes last_seen_s to 8.0s
    assert len(tracker.update(chain5, 1920, 1080, 8.0)) == 1
    assert len(tracker.update([], 1920, 1080, 11.0)) == 1  # 3.0s <= 4.0s
    assert tracker.update([], 1920, 1080, 12.2) == []      # 4.2s > 4.0s


def test_annotate_frame_replaces_anomaly_members_while_keeping_separate_humans():
    tracker = CollisionChainAnomalyTracker(min_people=5, persist_s=5.0, grace_s=1.0, box_expand=1.0)
    chain5 = _make_chain_boxes(5, step_px=20.0, start_tid=1)
    separate = DetectionBox(900.0, 500.0, 930.0, 550.0, 0.88, label="human", track_id=99, cls_id=1)
    boxes = chain5 + [separate]

    assert tracker.update(boxes, 1280, 720, 0.0) == []
    clusters = tracker.update(boxes, 1280, 720, 5.0)
    assert len(clusters) == 1 and clusters[0].member_indices == (0, 1, 2, 3, 4)

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    out = annotate_frame(
        frame,
        boxes,
        clusters,
        {"mode": "SIM", "baro_alt_m": 10.0},
        fps=30.0,
        hide_anomaly_members=True,
    )
    # Non-member human at (900..930, 500..550) should be drawn (deep crimson -> red channel > 0)
    assert out[500, 915, 2] > 100
    # Internal edge of middle member box (idx 2: x=140..164) should NOT have individual border drawn at y=200..240
    # Wait: member union spans x=100..204, y=200..240, so interior vertical borders of box 1/2 at y=220, x=140 remain black
    assert np.all(out[220, 140] == 0)
    # Confirmed anomaly box outer border should use default blue BGR (235, 100, 30)
    assert out[200, 150, 0] > 200
    assert out[200, 150, 2] < 80


def test_anomaly_cli_overrides():
    overrides = parse_cli_overrides(
        [
            "--anomaly-mode",
            "dbscan",
            "--anomaly-min-people",
            "6",
            "--anomaly-persist-s",
            "3.5",
            "--anomaly-grace-s",
            "0.5",
            "--anomaly-hold-s",
            "4.5",
            "--anomaly-box-expand",
            "1.25",
            "--anomaly-time-source",
            "wall",
        ]
    )
    assert overrides["anomaly_mode"] == "dbscan"
    assert overrides["anomaly_min_people"] == 6
    assert overrides["anomaly_persist_s"] == 3.5
    assert overrides["anomaly_grace_s"] == 0.5
    assert overrides["anomaly_hold_s"] == 4.5
    assert overrides["anomaly_box_expand"] == 1.25
    assert overrides["anomaly_time_source"] == "wall"
