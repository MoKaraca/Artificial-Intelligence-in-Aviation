"""Unit tests for adaptive SAHI slicing, WBF fusion, dedup, rider rule, and debug seams."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.anomaly_classifier import DetectionBox, _format_box_tag, annotate_frame  # noqa: E402
from app.config import parse_cli_overrides  # noqa: E402
from app.slicing import (  # noqa: E402
    compute_adaptive_slices,
    generate_slices_1080p,
    suppress_cross_class_riders,
    wbf_and_dedup,
)


def test_adaptive_slicing_1080p_and_4k():
    slices_1080p = compute_adaptive_slices(1920, 1080)
    assert slices_1080p == [(0, 0, 1080, 1080), (840, 0, 1920, 1080)]

    slices_720p = generate_slices_1080p(1280, 720)
    assert slices_720p == [(0, 0, 1080, 720), (200, 0, 1280, 720)]

    tiles_4k = compute_adaptive_slices(3840, 2160)
    assert len(tiles_4k) == 6
    assert tiles_4k[0][0] == 0 and tiles_4k[0][1] == 0
    assert tiles_4k[-1][2] == 3840 and tiles_4k[-1][3] == 2160


def test_wbf_merges_seam_duplicates_with_confidence_weights():
    # Two boxes for the same human on the x=840..1080 overlap seam (IoU > 0.58)
    b1 = [950.0, 400.0, 974.0, 430.0]  # score 0.80
    b2 = [952.0, 402.0, 976.0, 432.0]  # score 0.40
    fused = wbf_and_dedup(
        [
            {"cls": 1, "score": 0.40, "box": b2},
            {"cls": 1, "score": 0.80, "box": b1},
        ],
        frame_shape=(1080, 1920),
    )
    assert len(fused) == 1
    assert abs(fused[0]["score"] - 0.80) < 1e-6
    expected_x1 = (950.0 * 0.80 + 952.0 * 0.40) / 1.20
    assert abs(fused[0]["box"][0] - expected_x1) < 1e-4

    # Three boxes where b3 pulls cluster 2 within IoU >= 0.58 of cluster 1 -> consolidates to 1 box
    drifted = wbf_and_dedup(
        [
            {"cls": 1, "score": 0.50, "box": [900.0, 900.0, 920.0, 926.0]},
            {"cls": 1, "score": 0.48, "box": [905.5, 900.0, 925.5, 926.0]},  # IoU ~0.57 < 0.58 initially
            {"cls": 1, "score": 0.47, "box": [901.0, 900.0, 921.0, 926.0]},  # merges with 1st or 2nd
        ],
        frame_shape=(1080, 1920),
    )
    assert len(drifted) == 1


def test_containment_removes_edge_sliver_without_suppressing_adjacent_vehicles():
    # Higher-conf vehicle + nested sliver at slice boundary + distinct adjacent vehicle
    fused = wbf_and_dedup(
        [
            {"cls": 0, "score": 0.88, "box": [100.0, 200.0, 220.0, 280.0]},
            {"cls": 0, "score": 0.42, "box": [190.0, 204.0, 218.0, 276.0]},  # 100% contained sliver
            {"cls": 0, "score": 0.79, "box": [222.0, 200.0, 340.0, 280.0]},  # adjacent parked car
        ],
        frame_shape=(1080, 1920),
    )
    assert len(fused) == 2
    assert fused[0]["box"][0] < 110.0
    assert fused[1]["box"][0] > 215.0


def test_cross_class_rider_suppression_and_large_vehicle_exception():
    # Small two-wheeler (<= 3.5% frame area) containing a rider (>= 0.70 containment) -> merge
    # Large bus (> 3.5% frame area) near/overlapping pedestrian -> keep both
    dets = [
        {"cls": 0, "score": 0.85, "box": [400.0, 400.0, 460.0, 450.0]},  # 3000 px^2 (< 72576)
        {"cls": 1, "score": 0.72, "box": [410.0, 392.0, 445.0, 444.0]},  # rider mostly inside bike
        {"cls": 0, "score": 0.90, "box": [800.0, 300.0, 1200.0, 550.0]},  # 100000 px^2 (> 72576)
        {"cls": 1, "score": 0.68, "box": [820.0, 320.0, 845.0, 370.0]},  # person near bus
    ]
    out = suppress_cross_class_riders(dets, frame_shape=(1080, 1920))
    assert len(out) == 3
    small_veh = [d for d in out if d["cls"] == 0 and d["box"][0] < 500.0][0]
    assert small_veh["box"][1] == 392.0  # expanded upward to include rider head


def test_post_fusion_per_class_thresholds_and_clamping():
    fused = wbf_and_dedup(
        [
            {"cls": 0, "score": 0.28, "box": [10.0, 10.0, 80.0, 60.0]},      # below 0.30 -> drop
            {"cls": 1, "score": 0.27, "box": [-5.0, 10.0, 30.0, 50.0]},     # >= 0.25 -> keep & clamp
            {"cls": 2, "score": 0.34, "box": [100.0, 100.0, 200.0, 200.0]}, # below 0.35 -> drop
            {"cls": 3, "score": 0.36, "box": [1890.0, 1040.0, 1940.0, 1100.0]}, # >= 0.35 -> clamp
        ],
        frame_shape=(1080, 1920),
    )
    assert len(fused) == 2
    assert {d["cls"] for d in fused} == {1, 3}
    for d in fused:
        x1, y1, x2, y2 = d["box"]
        assert 0.0 <= x1 < x2 <= 1920.0
        assert 0.0 <= y1 < y2 <= 1080.0


def test_cli_overrides_and_debug_seam_overlay():
    overrides = parse_cli_overrides(
        [
            "--no-use-slicing",
            "--no-include-full-frame",
            "--debug-slice-overlay",
            "--target-classes",
            "0,1",
            "--detect-interval",
            "3",
        ]
    )
    assert overrides["use_slicing"] is False
    assert overrides["include_full_frame"] is False
    assert overrides["debug_slice_overlay"] is True
    assert overrides["target_classes"] == (0, 1)
    assert overrides["detect_interval"] == 3

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    boxes = [DetectionBox(950.0, 500.0, 975.0, 535.0, 0.85, label="human", track_id=7, cls_id=1)]
    out = annotate_frame(
        frame,
        boxes,
        [],
        {"mode": "AUTO", "baro_alt_m": 10.0},
        fps=18.5,
        slice_rects=[(0, 0, 1080, 1080), (840, 0, 1920, 1080)],
        inference_ms=142.0,
    )
    assert out.shape == frame.shape
    # Seam line drawn at x=840 and x=1080
    assert out[:, 840].sum() > 0
    assert out[:, 1080].sum() > 0


def test_sparse_lk_propagator_shifts_box_and_detects_scene_change():
    import cv2
    from app.lk_propagator import SparseLKPropagator

    rng = np.random.default_rng(42)
    f0 = np.full((360, 640, 3), 20, dtype=np.uint8)
    # Draw a textured target patch at (100..160, 100..160)
    patch = rng.integers(60, 240, size=(60, 60, 3), dtype=np.uint8)
    f0[100:160, 100:160] = patch

    # Shift target by (+8, +4) in frame 1
    f1 = np.full((360, 640, 3), 20, dtype=np.uint8)
    f1[104:164, 108:168] = patch

    lk = SparseLKPropagator(min_points=3, max_misses=3, scene_change_mad_thr=35.0)
    b0 = DetectionBox(100.0, 100.0, 160.0, 160.0, 0.9, label="human", track_id=1, cls_id=1)
    lk.sync_from_detections(f0, [b0])
    assert lk.has_active_tracks
    assert not lk.is_scene_change(f1)

    shifted = lk.propagate(f1)
    assert len(shifted) == 1
    assert abs(shifted[0].x1 - 108.0) <= 2.5
    assert abs(shifted[0].y1 - 104.0) <= 2.5
    assert shifted[0].track_id == 1

    # Sudden white flash triggers scene-change reset
    f_flash = np.full((360, 640, 3), 230, dtype=np.uint8)
    assert lk.is_scene_change(f_flash) is True
    assert not lk.has_active_tracks

    # Low-texture box uses 4x4 grid fallback cleanly without crashing
    flat0 = np.full((240, 320, 3), 120, dtype=np.uint8)
    cv2.rectangle(flat0, (50, 50), (90, 90), (125, 125, 125), -1)
    lk.sync_from_detections(flat0, [DetectionBox(50.0, 50.0, 90.0, 90.0, 0.8, label="human", track_id=2, cls_id=1)])
    out_flat = lk.propagate(flat0)
    assert len(out_flat) == 1


def test_human_only_label_conf_pill_and_no_trails():
    box = DetectionBox(200.0, 200.0, 240.0, 260.0, 0.85, label="human", track_id=14, cls_id=1)
    assert _format_box_tag(box, show_track_ids=False) == "human"
    assert _format_box_tag(box, show_track_ids=True) == "#14"

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = annotate_frame(
        frame,
        [box],
        [],
        {"mode": "AUTO", "baro_alt_m": 10.0},
        fps=25.0,
        track_history=None,
        show_track_ids=False,
        show_conf=True,
    )
    # Confidence pill drawn right next to x2 (x=242..285, y=200..220)
    assert out[202:218, 244:275].sum() > 0
    # Zero trail drawn behind/below the object when track_history=None
    assert out[270:400, 100:250].sum() == 0

    # Right-edge box shifts confidence pill to the left of x1 instead of clipping
    edge_box = DetectionBox(600.0, 200.0, 636.0, 260.0, 0.77, label="human", track_id=3, cls_id=1)
    out_edge = annotate_frame(
        frame,
        [edge_box],
        [],
        {"mode": "AUTO", "baro_alt_m": 10.0},
        fps=25.0,
        track_history=None,
        show_track_ids=False,
        show_conf=True,
    )
    assert out_edge[202:218, 555:596].sum() > 0

