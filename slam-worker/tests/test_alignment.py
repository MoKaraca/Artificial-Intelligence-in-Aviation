"""Unit tests for Sim(3) Umeyama alignment and ATE/RPE trajectory scoring."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.alignment import align_and_score_trajectory, umeyama_sim3  # noqa: E402


def test_umeyama_sim3_recovers_exact_transform():
    rng = np.random.default_rng(42)
    src = rng.uniform(-10.0, 10.0, size=(20, 3))
    theta = 0.65
    rot_true = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    scale_true = 2.4
    trans_true = np.array([3.5, -1.2, 4.0])
    dst = scale_true * (src @ rot_true.T) + trans_true

    s, r, t = umeyama_sim3(src, dst)
    reconstructed = s * (src @ r.T) + t
    rmse = float(np.sqrt(np.mean(np.sum((reconstructed - dst) ** 2, axis=1))))

    assert abs(s - scale_true) < 1e-4
    assert rmse < 1e-4


def test_align_and_score_trajectory_produces_valid_gps_and_metrics():
    # Straight north/east walk in SLAM arbitrary units vs GPS coordinates
    obs = []
    for i in range(10):
        obs.append(
            {
                "capture_ts_ns": 1796000000000 + i * 200_000_000,
                "slam_x": float(i) * 0.4,
                "slam_y": float(i) * 0.3,
                "slam_z": 0.0,
                "gps_lat": 41.0255 + i * 0.00002,
                "gps_lon": 28.8895 + i * 0.00003,
                "gps_alt_m": 9.8,
                "tracking_state": "OK",
            }
        )

    aligned, ate_rmse, rpe_rmse = align_and_score_trajectory(obs)
    assert len(aligned) == 10
    assert ate_rmse is not None and ate_rmse < 0.05
    assert rpe_rmse is not None and rpe_rmse < 0.05
    assert 40.9 < aligned[-1]["lat"] < 41.1
    assert 28.7 < aligned[-1]["lon"] < 29.0
    assert all(p["ate_m"] >= 0.0 for p in aligned)


def test_static_gps_preserves_visible_slam_trajectory_from_origin():
    # Identical GPS at every frame (stationary/static telemetry) + moving SLAM poses
    obs = [
        {
            "capture_ts_ns": 1796000000000 + i * 200_000_000,
            "slam_x": float(i) * 0.5,
            "slam_y": 0.0,
            "slam_z": float(i) * 0.3,
            "gps_lat": 41.0255,
            "gps_lon": 28.8895,
            "gps_alt_m": 10.0,
            "tracking_state": "OK",
        }
        for i in range(8)
    ]

    aligned, ate_rmse, _rpe = align_and_score_trajectory(obs)
    assert len(aligned) == 8
    assert aligned[0]["lat"] == 41.0255
    assert aligned[0]["lon"] == 28.8895
    # Must span several real meters rather than collapsing to 1e-4 scale
    assert abs(aligned[-1]["x"]) > 5.0
    assert abs(aligned[-1]["y"]) > 3.0
    assert aligned[-1]["lat"] > aligned[0]["lat"]
    assert aligned[-1]["lon"] > aligned[0]["lon"]
    assert ate_rmse is not None


def test_zero_gps_falls_back_to_default_origin():
    obs = [
        {
            "capture_ts_ns": 1796000000000 + i * 200_000_000,
            "slam_x": float(i) * 0.2,
            "slam_y": 0.0,
            "slam_z": float(i) * 0.2,
            "gps_lat": 0.0,
            "gps_lon": 0.0,
            "gps_alt_m": 0.0,
            "tracking_state": "OK",
        }
        for i in range(5)
    ]
    aligned, _ate, _rpe = align_and_score_trajectory(
        obs, default_origin_lat=41.0255, default_origin_lon=28.8895, default_origin_alt_m=10.0
    )
    assert aligned[0]["lat"] == 41.0255
    assert aligned[0]["lon"] == 28.8895
    assert aligned[-1]["lat"] > 41.0255


def test_gps_cutoff_dead_reckoning_ignores_post_cutoff_gps_completely():
    base_ts = 1796000000000
    cutoff_ts = base_ts + 5 * 200_000_000
    obs_a = []
    obs_b = []
    for i in range(12):
        ts = base_ts + i * 200_000_000
        lat = 41.0255 + i * 0.00003
        lon = 28.8895 + i * 0.00004
        alt = 9.8
        row_a = {
            "capture_ts_ns": ts,
            "slam_x": float(i) * 0.5,
            "slam_y": float(i) * 0.25,
            "slam_z": 0.0,
            "gps_lat": lat,
            "gps_lon": lon,
            "gps_alt_m": alt,
            "tracking_state": "OK",
        }
        row_b = dict(row_a)
        if ts > cutoff_ts:
            # Wildly perturb post-cutoff GPS — must have ZERO effect on SLAM position output
            row_b["gps_lat"] = lat + 5.0
            row_b["gps_lon"] = lon - 4.0
            row_b["gps_alt_m"] = alt + 500.0
        obs_a.append(row_a)
        obs_b.append(row_b)

    aligned_a, _ate_a, _rpe_a = align_and_score_trajectory(obs_a, gps_cutoff_ts_ns=cutoff_ts)
    aligned_b, _ate_b, _rpe_b = align_and_score_trajectory(obs_b, gps_cutoff_ts_ns=cutoff_ts)

    assert len(aligned_a) == len(aligned_b) == 12
    for pa, pb in zip(aligned_a, aligned_b):
        assert pa["lat"] == pb["lat"]
        assert pa["lon"] == pb["lon"]
        assert pa["x"] == pb["x"]
        assert pa["y"] == pb["y"]
        assert pa["z"] == pb["z"]


def test_lost_frames_do_not_snap_back_to_origin():
    base_ts = 1796000000000
    obs = []
    for i in range(10):
        is_lost = i in (5, 6)
        obs.append(
            {
                "capture_ts_ns": base_ts + i * 200_000_000,
                "slam_x": 0.0 if is_lost else float(i) * 0.5,
                "slam_y": 0.0 if is_lost else float(i) * 0.3,
                "slam_z": 0.0,
                "gps_lat": 41.0255 + i * 0.00002,
                "gps_lon": 28.8895 + i * 0.00003,
                "gps_alt_m": 10.0,
                "tracking_state": "LOST" if is_lost else "OK",
            }
        )

    aligned, _ate, _rpe = align_and_score_trajectory(obs)
    # LOST frames 5 and 6 must hold frame 4's aligned position instead of snapping to origin
    for idx in (5, 6):
        assert aligned[idx]["lat"] == aligned[4]["lat"]
        assert aligned[idx]["lon"] == aligned[4]["lon"]
        assert aligned[idx]["x"] == aligned[4]["x"]
        assert aligned[idx]["y"] == aligned[4]["y"]
        assert aligned[idx]["z"] == aligned[4]["z"]


def test_locked_transform_survives_rolling_history_past_cutoff():
    base_ts = 1796000000000
    cutoff_ts = base_ts + 5 * 200_000_000
    full_obs = [
        {
            "capture_ts_ns": base_ts + i * 200_000_000,
            "slam_x": float(i) * 0.5,
            "slam_y": float(i) * 0.25,
            "slam_z": 0.0,
            "gps_lat": 41.0255 + i * 0.00003,
            "gps_lon": 28.8895 + i * 0.00004,
            "gps_alt_m": 9.8,
            "tracking_state": "OK",
        }
        for i in range(15)
    ]

    captured = []
    aligned_full, _ate, _rpe = align_and_score_trajectory(
        full_obs, gps_cutoff_ts_ns=cutoff_ts, out_transform=captured
    )
    assert len(captured) == 1

    # Simulate rolling history dropping ALL pre-cutoff frames
    post_only = full_obs[8:]
    aligned_rolled, _ate2, _rpe2 = align_and_score_trajectory(
        post_only, gps_cutoff_ts_ns=cutoff_ts, locked_transform=captured[0]
    )
    assert len(aligned_rolled) == len(post_only)
    for p_full, p_roll in zip(aligned_full[8:], aligned_rolled):
        assert p_full["lat"] == p_roll["lat"]
        assert p_full["lon"] == p_roll["lon"]
        assert p_full["x"] == p_roll["x"]
        assert p_full["y"] == p_roll["y"]


def test_nadir_camera_maps_neg_y_to_north_and_neg_z_to_up():
    base_ts = 1796000000000
    obs = [
        {
            "capture_ts_ns": base_ts + i * 100_000_000,
            "slam_x": float(i) * 0.1,
            "slam_y": -float(i) * 0.2,  # forward/North in ORB-SLAM3 nadir camera frame
            "slam_z": 0.02 if i % 2 else -0.02,  # small altitude jitter
            "gps_lat": 41.0255,
            "gps_lon": 28.8895,
            "gps_alt_m": 10.0,
            "tracking_state": "OK",
        }
        for i in range(6)
    ]

    aligned, _ate, _rpe = align_and_score_trajectory(obs, camera_mount="nadir")
    # Scale == ref_alt (10.0 m): last frame has dx=+0.5*10=+5.0m East, dy=-(-1.0)*10=+10.0m North
    assert abs(aligned[-1]["x"] - 5.0) < 1e-3
    assert abs(aligned[-1]["y"] - 10.0) < 1e-3
    assert aligned[-1]["lat"] > aligned[0]["lat"]
    assert aligned[-1]["lon"] > aligned[0]["lon"]
    assert 9.0 <= aligned[-1]["z"] <= 11.0


def test_atlas_submap_reset_stitches_seamlessly_without_teleport():
    base_ts = 1796000000000
    obs = [
        # Sub-map 1: move from (0,0) -> (10,5) m in nadir frame (alt=10m -> 1 unit = 10m)
        {"capture_ts_ns": base_ts + 0, "slam_x": 0.0, "slam_y": 0.0, "slam_z": 0.0, "gps_lat": 41.0255, "gps_lon": 28.8895, "gps_alt_m": 10.0, "tracking_state": "OK"},
        {"capture_ts_ns": base_ts + 100, "slam_x": 0.5, "slam_y": -0.25, "slam_z": 0.0, "gps_lat": 41.0255, "gps_lon": 28.8895, "gps_alt_m": 10.0, "tracking_state": "OK"},
        {"capture_ts_ns": base_ts + 200, "slam_x": 1.0, "slam_y": -0.5, "slam_z": 0.0, "gps_lat": 41.0255, "gps_lon": 28.8895, "gps_alt_m": 10.0, "tracking_state": "OK"},
        # Tracking lost & ORB-SLAM3 re-initializes fresh Atlas sub-map at local (0,0,0)
        {"capture_ts_ns": base_ts + 300, "slam_x": 0.0, "slam_y": 0.0, "slam_z": 0.0, "gps_lat": 41.0255, "gps_lon": 28.8895, "gps_alt_m": 10.0, "tracking_state": "LOST"},
        {"capture_ts_ns": base_ts + 400, "slam_x": 0.0, "slam_y": 0.0, "slam_z": 0.0, "gps_lat": 41.0255, "gps_lon": 28.8895, "gps_alt_m": 10.0, "tracking_state": "INIT"},
        # Sub-map 2 starts at (0,0) and moves (+2m East, +3m North)
        {"capture_ts_ns": base_ts + 500, "slam_x": 0.0, "slam_y": 0.0, "slam_z": 0.0, "gps_lat": 41.0255, "gps_lon": 28.8895, "gps_alt_m": 10.0, "tracking_state": "OK"},
        {"capture_ts_ns": base_ts + 600, "slam_x": 0.2, "slam_y": -0.3, "slam_z": 0.0, "gps_lat": 41.0255, "gps_lon": 28.8895, "gps_alt_m": 10.0, "tracking_state": "OK"},
    ]

    aligned, _ate, _rpe = align_and_score_trajectory(obs, camera_mount="nadir")
    # Recovery frame (idx 5) must stitch seamlessly at (10, 5) with ZERO teleportation
    assert abs(aligned[5]["x"] - 10.0) < 0.01
    assert abs(aligned[5]["y"] - 5.0) < 0.01
    # Final pose must continue to (12, 8)
    assert abs(aligned[6]["x"] - 12.0) < 0.01
    assert abs(aligned[6]["y"] - 8.0) < 0.01
