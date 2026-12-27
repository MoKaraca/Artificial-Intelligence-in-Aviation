"""Unit tests for 3-stage async I/O pipeline and empty-frame LK detect_interval handling."""

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.anomaly_classifier import DetectionBox  # noqa: E402
from app.chunk_uploader import AsyncChunkSpooler  # noqa: E402
from app.config import load_config, parse_cli_overrides  # noqa: E402
from app.detector import AsyncDetectorWrapper, BaseDetector, YoloDetector  # noqa: E402
from app.lk_propagator import SparseLKPropagator  # noqa: E402
from app.slicing import DEFAULT_CLASS_CONF_THRESHOLDS, SPEC_CLASS_NAMES  # noqa: E402
from app.video_ingest import (  # noqa: E402
    BaseVideoSource,
    FfmpegRtspVideoSource,
    PrefetchVideoSource,
    create_video_source,
    make_no_signal_frame,
)


class _CountingVideoSource(BaseVideoSource):
    def __init__(self, total: int = 12) -> None:
        self._idx = 0
        self._total = total
        self.closed = False

    def read(self) -> np.ndarray:
        frame = np.full((64, 64, 3), self._idx % 255, dtype=np.uint8)
        self._idx += 1
        return frame

    def close(self) -> None:
        self.closed = True


def test_prefetch_video_source_preserves_order_and_closes():
    inner = _CountingVideoSource()
    prefetch = PrefetchVideoSource(inner, queue_size=2, drop_oldest=False)
    try:
        vals = [int(prefetch.read()[0, 0, 0]) for _ in range(8)]
        assert vals == list(range(8))
    finally:
        prefetch.close()
    assert inner.closed is True


def test_async_chunk_spooler_flushes_on_close(tmp_path: Path):
    spooler = AsyncChunkSpooler(
        spool_dir=tmp_path,
        session_id="async-sess",
        fps=5,
        width=160,
        height=120,
        chunk_duration_s=1.0,  # 5 frames per chunk
        queue_size=32,
    )
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    telem = {"lat": 41.0255, "lon": 28.8895, "baro_alt_m": 8.0}
    for idx in range(5):
        spooler.add_frame(frame, idx, 1800000000000 + idx * 1000, telem)

    # Give background writer thread a moment, then close and check output
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not spooler.flush_ready_pairs():
        time.sleep(0.02)
    spooler.close()

    pairs = spooler.flush_ready_pairs()
    assert len(pairs) == 1
    video_path, sidecar_path, seq = pairs[0]
    assert seq == 0
    assert video_path.is_file() and video_path.stat().st_size > 100
    lines = [json.loads(line) for line in sidecar_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 5


class _DummyBoxTensor:
    def __init__(self, rows: list[list[float]], confs: list[float], clss: list[int]) -> None:
        import torch

        self.xyxy = torch.tensor(rows, dtype=torch.float32)
        self.conf = torch.tensor(confs, dtype=torch.float32)
        self.cls = torch.tensor(clss, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])


class _DummyResult:
    def __init__(self, boxes: _DummyBoxTensor | None = None) -> None:
        self.boxes = boxes


class _FakeModel:
    def __init__(self) -> None:
        self.calls = 0

    def predict(self, **kwargs: Any) -> list[_DummyResult]:
        self.calls += 1
        return [_DummyResult(None)]


def test_empty_frame_does_not_bypass_detect_interval_and_scene_change_triggers():
    import torch

    det = YoloDetector.__new__(YoloDetector)
    det._torch = torch
    det._last_keyframe_idx = None
    det._conf = 0.35
    det._imgsz = 64
    det._use_slicing = False
    det._include_full_frame = False
    det._slice_size = 64
    det._slice_overlap = 16
    det._tile_overlap_4k = 0.2
    det._conf_floor = 0.15
    det._iou_nms = 0.65
    det._wbf_iou_thr = 0.58
    det._containment_thr = 0.85
    det._suppress_riders = True
    det._class_conf_thresholds = dict(DEFAULT_CLASS_CONF_THRESHOLDS)
    det._target_classes = None
    det._detect_interval = 3
    det._max_tile_batch = 2
    det._secondary_weight = 1.0
    det._lk = SparseLKPropagator()
    det._tracker = None
    det._device = "cpu"
    det._model = _FakeModel()
    det._weights_ext = "pt"
    det._precision_kwargs = {}
    det._primary_engine_batch = None
    det._secondary_model = None
    det._secondary_weights_ext = ""
    det._secondary_precision_kwargs = {}
    det._class_names = dict(SPEC_CLASS_NAMES)
    det._post_tracker = None

    dark_frame = np.full((120, 160, 3), 20, dtype=np.uint8)
    bright_frame = np.full((120, 160, 3), 200, dtype=np.uint8)

    # Frame 0 -> keyframe inference runs, returns 0 boxes, initializes LK prev_gray
    assert det.detect(dark_frame, 0) == []
    assert det._model.calls == 1
    assert det._lk.is_initialized is True

    # Frames 1 & 2 -> same dark scene, must NOT bypass detect_interval=3
    assert det.detect(dark_frame, 1) == []
    assert det.detect(dark_frame, 2) == []
    assert det._model.calls == 1

    # Frame 3 -> keyframe runs
    assert det.detect(dark_frame, 3) == []
    assert det._model.calls == 2

    # Frame 4 -> sharp luminance jump triggers scene-change immediate refresh!
    assert det.detect(bright_frame, 4) == []
    assert det._model.calls == 3


def test_cli_override_no_chunk_recording():
    overrides = parse_cli_overrides(["--no-chunk-recording"])
    assert overrides["chunk_recording_enabled"] is False


def test_cli_overrides_rtsp_and_async_detector():
    overrides = parse_cli_overrides(["--rtsp-transport", "udp", "--no-async-detector"])
    assert overrides["rtsp_transport"] == "udp"
    assert overrides["async_detector"] == "false"
    overrides_on = parse_cli_overrides(["--async-detector"])
    assert overrides_on["async_detector"] == "true"


def test_ffmpeg_rtsp_build_cmd_low_latency_flags():
    src = FfmpegRtspVideoSource(
        "rtsp://192.168.144.25:8554/main.264",
        width=1280,
        height=720,
        transport="auto",
        hwaccel="none",
    )
    cmd_udp = src._build_cmd("udp")
    assert "-fflags" in cmd_udp and "nobuffer+discardcorrupt" in cmd_udp
    assert "-flags" in cmd_udp and "low_delay" in cmd_udp
    assert "-max_delay" in cmd_udp and cmd_udp[cmd_udp.index("-max_delay") + 1] == "0"
    assert cmd_udp[cmd_udp.index("-rtsp_transport") + 1] == "udp"
    assert cmd_udp[cmd_udp.index("-timeout") + 1] == "3000000"
    assert "-hwaccel" not in cmd_udp
    assert "bgr24" in cmd_udp

    src_cuda = FfmpegRtspVideoSource(
        "rtsp://192.168.144.25:8554/main.264",
        width=1280,
        height=720,
        transport="tcp",
        hwaccel="cuda",
    )
    cmd_tcp = src_cuda._build_cmd("tcp")
    assert cmd_tcp[cmd_tcp.index("-rtsp_transport") + 1] == "tcp"
    assert cmd_tcp[cmd_tcp.index("-hwaccel") + 1] == "cuda"


def test_create_video_source_rtsp_uses_ffmpeg_1slot_mailbox(monkeypatch):
    monkeypatch.setenv("VIDEO_SOURCE", "rtsp://192.168.144.25:8554/main.264")
    monkeypatch.setenv("VIDEO_WIDTH", "1280")
    monkeypatch.setenv("VIDEO_HEIGHT", "720")
    monkeypatch.setenv("RTSP_TRANSPORT", "tcp")
    monkeypatch.setenv("RTSP_HWACCEL", "none")
    monkeypatch.setattr("app.video_ingest.shutil.which", lambda name: "/usr/bin/ffmpeg")
    cfg = load_config()
    src = create_video_source(cfg)
    try:
        assert isinstance(src, PrefetchVideoSource)
        assert isinstance(src._inner, FfmpegRtspVideoSource)
        assert src._drop_oldest is True
        assert src._queue.maxsize == 1
        assert src._inner.active_transport == "tcp"
    finally:
        src.close()


class _SlowMockDetector(BaseDetector):
    device_label = "SlowMock"

    def __init__(self, sleep_s: float = 0.08) -> None:
        super().__init__()
        self._sleep_s = sleep_s
        self.calls = 0

    def detect(self, frame_bgr: np.ndarray, frame_idx: int) -> list[DetectionBox]:
        self.calls += 1
        time.sleep(self._sleep_s)
        self.last_inference_ms = self._sleep_s * 1000.0
        return [DetectionBox(20.0, 20.0, 60.0, 60.0, 0.92, label="person", track_id=7, cls_id=1)]


def test_async_detector_wrapper_nonblocking_and_lk_propagation():
    import cv2

    inner = _SlowMockDetector(sleep_s=0.08)
    wrapper = AsyncDetectorWrapper(inner)
    try:
        base = np.full((120, 160, 3), 25, dtype=np.uint8)
        cv2.rectangle(base, (30, 30), (50, 50), (220, 220, 220), -1)

        # First call must return immediately without waiting for 80ms detector
        t0 = time.perf_counter()
        out0 = wrapper.detect(base, 0)
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.03
        assert out0 == []

        # Wait for worker to complete frame 0
        deadline = time.monotonic() + 1.0
        boxes = []
        while time.monotonic() < deadline:
            boxes = wrapper.detect(base, 1)
            if boxes:
                break
            time.sleep(0.01)

        assert len(boxes) == 1
        assert boxes[0].track_id == 7
        assert wrapper.last_inference_ms >= 70.0
        assert inner.calls >= 1

        # Shifted frame should propagate box quickly via LK while worker is busy
        shifted = np.roll(base, shift=4, axis=1)
        t1 = time.perf_counter()
        prop_boxes = wrapper.detect(shifted, 2)
        assert (time.perf_counter() - t1) < 0.03
        assert len(prop_boxes) == 1
        assert prop_boxes[0].track_id == 7
    finally:
        wrapper.close()


def test_no_signal_frame_is_dark_not_synthetic():
    frame = make_no_signal_frame(640, 360, "rtsp://example/live")
    assert frame.shape == (360, 640, 3)
    assert frame.dtype == np.uint8
    # Background corners must match clean dark (14, 16, 22) placeholder, not synthetic grid
    assert tuple(int(c) for c in frame[0, 0]) == (14, 16, 22)
    assert float(np.mean(frame)) < 25.0
