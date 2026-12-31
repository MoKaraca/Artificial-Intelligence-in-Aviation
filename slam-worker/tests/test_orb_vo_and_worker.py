"""Unit tests for camera.yaml loading, ORB visual odometry tracking, and chunk processing."""

import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.camera_model import load_camera_model  # noqa: E402
from app.orb_vo import OrbVoTracker, PersistentOrbSlam3Session  # noqa: E402
from app.worker import StateStore, discover_pending_chunks, process_chunk  # noqa: E402


def _make_textured_canvas(w: int = 960, h: int = 720) -> np.ndarray:
    rng = np.random.default_rng(7)
    canvas = np.full((h, w, 3), (28, 32, 40), dtype=np.uint8)
    for _ in range(320):
        x = int(rng.integers(20, w - 20))
        y = int(rng.integers(20, h - 20))
        r = int(rng.integers(4, 16))
        col = tuple(int(c) for c in rng.integers(80, 250, size=3))
        cv2.circle(canvas, (x, y), r, col, -1)
        cv2.rectangle(canvas, (x - r, y - r), (x + r, y + r), (245, 245, 245), 1)
    return canvas


def test_load_camera_model_parses_yaml_header():
    yaml_path = Path(__file__).resolve().parents[1] / "config" / "camera.yaml"
    cam = load_camera_model(yaml_path)
    assert cam.width == 640
    assert cam.height == 360
    assert cam.fx > 300.0
    scaled = cam.scaled_to(640, 360)
    assert abs(scaled.cx - 320.0) < 1e-3


def test_orb_vo_tracks_scrolling_textured_chunk(tmp_path: Path):
    chunks_dir = tmp_path / "chunks" / "sess-01"
    chunks_dir.mkdir(parents=True)
    video_path = chunks_dir / "chunk_00000.mp4"
    sidecar_path = chunks_dir / "chunk_00000.jsonl"

    canvas = _make_textured_canvas(960, 720)
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (640, 480),
    )
    sidecar_lines = []
    for i in range(16):
        dx = i * 8
        dy = i * 4
        crop = canvas[dy : dy + 480, dx : dx + 640]
        writer.write(crop)
        sidecar_lines.append(
            json.dumps(
                {
                    "frame_idx": i,
                    "capture_ts_ns": 1796000000000 + i * 100_000_000,
                    "lat": 41.0255 + i * 0.00001,
                    "lon": 28.8895 + i * 0.000015,
                    "baro_alt_m": 9.8,
                }
            )
        )
    writer.release()
    sidecar_path.write_text("\n".join(sidecar_lines) + "\n", encoding="utf-8")

    cam = load_camera_model(Path(__file__).resolve().parents[1] / "config" / "camera.yaml")
    tracker = OrbVoTracker(cam)
    state = StateStore(tmp_path / "sqlite" / "state.json")

    pending = discover_pending_chunks(tmp_path / "chunks", state)
    assert len(pending) == 1

    history = []
    poses, ate_rmse, rpe_rmse = process_chunk(
        video_path=video_path,
        sidecar_path=sidecar_path,
        tracker=tracker,
        session_history=history,
        frame_stride=1,
    )
    assert len(poses) == 16
    ok_states = [p for p in poses if p["tracking_state"] == "OK"]
    assert len(ok_states) >= 10
    assert ate_rmse is not None
    assert rpe_rmse is not None

    state.mark_done("sess-01", "00000", video_path)
    assert discover_pending_chunks(tmp_path / "chunks", state) == []

    # Overwriting chunk_00000.mp4 with new content must trigger reprocessing
    video_path.write_bytes(video_path.read_bytes() + b"\x00\x01\x02\x03")
    pending_after = discover_pending_chunks(tmp_path / "chunks", state)
    assert len(pending_after) == 1
    assert pending_after[0][1] == "00000"


def test_persistent_orbslam3_protocol_and_newest_session_priority(tmp_path: Path):
    # 1. Mock C++ mono_stream_runner speaking @@READY / @@POSE / @@END_CHUNK
    mock_bin = tmp_path / "mock_runner.py"
    mock_bin.write_text(
        """import sys
print("@@READY", flush=True)
for line in sys.stdin:
    parts = line.strip().split()
    if not parts:
        continue
    if parts[0] == "QUIT":
        break
    if parts[0] == "CHUNK":
        print("@@POSE 1796000000000 0.0 0.0 0.0 INIT", flush=True)
        print("@@POSE 1796000100000 0.5 0.2 0.0 OK", flush=True)
        print("@@POSE 1796000200000 1.1 0.4 0.0 OK", flush=True)
        print("@@END_CHUNK", flush=True)
""",
        encoding="utf-8",
    )

    sess_old = tmp_path / "chunks" / "bench-old"
    sess_old.mkdir(parents=True)
    (sess_old / "chunk_00000.mp4").write_bytes(b"mp4")
    (sess_old / "chunk_00000.jsonl").write_text('{"capture_ts_ns": 1}\n', encoding="utf-8")
    time.sleep(0.03)

    sess_new = tmp_path / "chunks" / "flight-new"
    sess_new.mkdir(parents=True)
    sidecar = sess_new / "chunk_00000.jsonl"
    video = sess_new / "chunk_00000.mp4"
    video.write_bytes(b"mp4")
    sidecar.write_text(
        "\n".join(
            [
                json.dumps({"capture_ts_ns": 1796000000000, "lat": 41.0255, "lon": 28.8895, "baro_alt_m": 9.5}),
                json.dumps({"capture_ts_ns": 1796000100000, "lat": 41.02552, "lon": 28.88952, "baro_alt_m": 9.5}),
                json.dumps({"capture_ts_ns": 1796000200000, "lat": 41.02554, "lon": 28.88954, "baro_alt_m": 9.5}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    state = StateStore(tmp_path / "sqlite" / "state.json")
    pending = discover_pending_chunks(tmp_path / "chunks", state)
    assert pending[0][0] == "flight-new"

    cpp_sess = PersistentOrbSlam3Session(
        vocab_path=mock_bin,
        camera_yaml=mock_bin,
        bin_path=Path(sys.executable),
    )
    try:
        history = []
        poses, ate, _rpe = process_chunk(
            video_path=video,
            sidecar_path=sidecar,
            tracker=None,
            session_history=history,
            orbslam3_session=cpp_sess,
        )
        assert len(poses) == 3
        assert poses[1]["tracking_state"] == "OK"
        assert ate is not None
    finally:
        cpp_sess.close()


def test_process_chunk_min_ts_ns_and_custom_origin(tmp_path: Path):
    mock_bin = tmp_path / "mock_runner_reset.py"
    mock_bin.write_text(
        """import sys
print("@@READY", flush=True)
for line in sys.stdin:
    parts = line.strip().split()
    if not parts:
        continue
    if parts[0] == "QUIT":
        break
    if parts[0] == "CHUNK":
        print("@@POSE 1796000000000 0.0 0.0 0.0 OK", flush=True)
        print("@@POSE 1796000100000 0.1 0.0 0.0 OK", flush=True)
        print("@@POSE 1796000200000 0.2 0.0 0.0 OK", flush=True)
        print("@@END_CHUNK", flush=True)
""",
        encoding="utf-8",
    )
    video = tmp_path / "chunk_00005.mp4"
    sidecar = tmp_path / "chunk_00005.jsonl"
    video.write_bytes(b"mp4")
    sidecar.write_text(
        "\n".join(
            [
                json.dumps({"capture_ts_ns": 1796000000000, "lat": 41.0255, "lon": 28.8895, "baro_alt_m": 0.0}),
                json.dumps({"capture_ts_ns": 1796000100000, "lat": 41.0300, "lon": 28.8950, "baro_alt_m": 12.0}),
                json.dumps({"capture_ts_ns": 1796000200000, "lat": 41.0300, "lon": 28.8950, "baro_alt_m": 12.0}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cpp_sess = PersistentOrbSlam3Session(vocab_path=mock_bin, camera_yaml=mock_bin, bin_path=Path(sys.executable))
    try:
        poses, _ate, _rpe = process_chunk(
            video_path=video,
            sidecar_path=sidecar,
            tracker=None,
            session_history=[],
            orbslam3_session=cpp_sess,
            session_origin=(41.0300, 28.8950, 12.0),
            min_ts_ns=1796000100000,
        )
        assert len(poses) == 2
        assert poses[0]["capture_ts_ns"] == 1796000100000
        assert abs(poses[0]["lat"] - 41.0300) < 1e-4
        assert abs(poses[0]["lon"] - 28.8950) < 1e-4
    finally:
        cpp_sess.close()
