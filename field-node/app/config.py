"""Environment-driven configuration for the BLM3010 Stage 4 field compute node."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .slicing import (
    DEFAULT_CLASS_CONF_THRESHOLDS,
    parse_class_conf_thresholds,
    parse_target_classes,
)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw not in (None, "") else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw in (None, ""):
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _parse_bgr_color(
    raw: str | None,
    default: tuple[int, int, int] = (235, 100, 30),
) -> tuple[int, int, int]:
    """Parse 'B,G,R' color string clamped to 0..255."""
    if not raw or not raw.strip():
        return default
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        return default
    try:
        b, g, r = (max(0, min(255, int(p))) for p in parts)
        return (b, g, r)
    except ValueError:
        return default


@dataclass(frozen=True)
class FieldNodeConfig:
    """Runtime settings parsed from environment variables."""

    gcs_http_url: str
    mediamtx_rtsp_url: str
    worker_auth_token: str
    worker_id: str
    session_id: str
    video_source: str
    video_width: int
    video_height: int
    video_fps: int
    encoder: str
    bitrate_kbps: int
    detector_mode: str
    yolo_weights: str
    yolo_conf: float
    yolo_imgsz: int
    yolo_tracker: str
    hfov_deg: float
    mavlink_uri: str
    max_altitude_m: float
    geofence_center_lat: float
    geofence_center_lon: float
    geofence_radius_m: float
    chunk_duration_s: float
    spool_dir: Path
    anomaly_detection_enabled: bool
    anomaly_cooldown_s: float
    use_slicing: bool = True
    include_full_frame: bool = True
    slice_size: int = 1080
    slice_overlap: int = 240
    tile_overlap_4k: float = 0.20
    yolo_conf_floor: float = 0.15
    yolo_iou_nms: float = 0.65
    yolo_half: bool = True
    wbf_iou_thr: float = 0.58
    containment_thr: float = 0.85
    suppress_riders: bool = True
    class_conf_thresholds: dict[int, float] = field(
        default_factory=lambda: dict(DEFAULT_CLASS_CONF_THRESHOLDS)
    )
    target_classes: tuple[int, ...] | None = None
    debug_slice_overlay: bool = False
    log_inference_every_n: int = 30
    detect_interval: int = 1
    max_tile_batch: int = 3
    yolo_secondary_weights: str = ""
    yolo_secondary_weight: float = 1.0
    yolo_secondary_half: bool = False
    show_track_ids: bool = False
    show_conf: bool = True
    draw_track_trails: bool = False
    chunk_recording_enabled: bool = True
    chunk_width: int = 640
    chunk_height: int = 360
    anomaly_mode: str = "chain"
    anomaly_min_people: int = 5
    anomaly_persist_s: float = 2.0
    anomaly_grace_s: float = 1.0
    anomaly_hold_s: float = 2.0
    anomaly_box_expand: float = 1.0
    anomaly_time_source: str = "auto"
    anomaly_color_bgr: tuple[int, int, int] = (235, 100, 30)
    rtsp_transport: str = "auto"
    rtsp_hwaccel: str = "auto"
    async_detector: str = "auto"
    rtsp_publish_transport: str = "tcp"
    geofence_mode: str = "drone"

    @property
    def worker_ws_url(self) -> str:
        parsed = urlparse(self.gcs_http_url.rstrip("/"))
        scheme = "wss" if parsed.scheme == "https" else "ws"
        return (
            f"{scheme}://{parsed.netloc}/ws/worker"
            f"?token={self.worker_auth_token}&worker_id={self.worker_id}"
        )


def load_config() -> FieldNodeConfig:
    """Load FieldNodeConfig from environment variables with Stage 4 defaults."""
    return FieldNodeConfig(
        gcs_http_url=os.getenv("GCS_HTTP_URL", "http://127.0.0.1:8000").rstrip("/"),
        mediamtx_rtsp_url=os.getenv("MEDIAMTX_RTSP_URL", "rtsp://127.0.0.1:8554/drone"),
        worker_auth_token=os.getenv("WORKER_AUTH_TOKEN", ""),
        worker_id=os.getenv("WORKER_ID", "rtx5050-field"),
        session_id=os.getenv("SESSION_ID", "bench-01"),
        video_source=os.getenv("VIDEO_SOURCE", "synthetic"),
        video_width=_env_int("VIDEO_WIDTH", 1280),
        video_height=_env_int("VIDEO_HEIGHT", 720),
        video_fps=max(1, _env_int("VIDEO_FPS", 25)),
        encoder=os.getenv("ENCODER", "auto").lower(),
        bitrate_kbps=max(300, _env_int("BITRATE_KBPS", 2000)),
        detector_mode=os.getenv("DETECTOR_MODE", "sim").lower(),
        yolo_weights=os.getenv("YOLO_WEIGHTS", "/models/best.pt"),
        yolo_conf=_env_float("YOLO_CONF", 0.35),
        yolo_imgsz=max(32, _env_int("YOLO_IMGSZ", 1088)),
        yolo_tracker=os.getenv("YOLO_TRACKER", "bytetrack.yaml").strip(),
        hfov_deg=_env_float("HFOV_DEG", 78.0),
        mavlink_uri=os.getenv("MAVLINK_URI", "sim"),
        max_altitude_m=_env_float("MAX_ALTITUDE_M", 100.0),
        geofence_center_lat=_env_float("GEOFENCE_CENTER_LAT", 41.0255),
        geofence_center_lon=_env_float("GEOFENCE_CENTER_LON", 28.8895),
        geofence_radius_m=_env_float("GEOFENCE_RADIUS_M", 250.0),
        chunk_duration_s=max(0.5, _env_float("CHUNK_DURATION_S", 1.5)),
        spool_dir=Path(os.getenv("SPOOL_DIR", "/tmp/field-node-spool")),
        anomaly_detection_enabled=_env_bool("ANOMALY_DETECTION_ENABLED", True),
        anomaly_cooldown_s=max(0.5, _env_float("ANOMALY_COOLDOWN_S", 4.0)),
        use_slicing=_env_bool("YOLO_USE_SLICING", True),
        include_full_frame=_env_bool("YOLO_INCLUDE_FULL_FRAME", True),
        slice_size=max(64, _env_int("YOLO_SLICE_SIZE", 1080)),
        slice_overlap=max(0, _env_int("YOLO_SLICE_OVERLAP", 240)),
        tile_overlap_4k=max(0.0, min(0.5, _env_float("YOLO_TILE_OVERLAP_4K", 0.20))),
        yolo_conf_floor=max(0.01, _env_float("YOLO_CONF_FLOOR", 0.15)),
        yolo_iou_nms=max(0.1, min(0.99, _env_float("YOLO_IOU_NMS", 0.65))),
        yolo_half=_env_bool("YOLO_HALF", True),
        wbf_iou_thr=max(0.1, min(0.99, _env_float("YOLO_WBF_IOU", 0.58))),
        containment_thr=max(0.1, min(0.99, _env_float("YOLO_CONTAINMENT_THR", 0.85))),
        suppress_riders=_env_bool("YOLO_SUPPRESS_RIDERS", True),
        class_conf_thresholds=parse_class_conf_thresholds(os.getenv("YOLO_CLASS_CONF_THRESHOLDS")),
        target_classes=parse_target_classes(os.getenv("YOLO_TARGET_CLASSES")),
        debug_slice_overlay=_env_bool("DEBUG_SLICE_OVERLAY", False),
        log_inference_every_n=max(1, _env_int("LOG_INFERENCE_EVERY_N", 30)),
        detect_interval=max(1, _env_int("YOLO_DETECT_INTERVAL", 1)),
        max_tile_batch=max(1, _env_int("YOLO_MAX_TILE_BATCH", 3)),
        yolo_secondary_weights=os.getenv("YOLO_SECONDARY_WEIGHTS", "").strip(),
        yolo_secondary_weight=max(0.05, _env_float("YOLO_SECONDARY_WEIGHT", 1.0)),
        yolo_secondary_half=_env_bool("YOLO_SECONDARY_HALF", False),
        show_track_ids=_env_bool("SHOW_TRACK_IDS", False),
        show_conf=_env_bool("SHOW_CONF", True),
        draw_track_trails=_env_bool("DRAW_TRACK_TRAILS", False),
        chunk_recording_enabled=_env_bool("CHUNK_RECORDING_ENABLED", True),
        chunk_width=max(160, _env_int("CHUNK_WIDTH", 640)),
        chunk_height=max(120, _env_int("CHUNK_HEIGHT", 360)),
        anomaly_mode=(os.getenv("ANOMALY_MODE", "chain").strip().lower() or "chain"),
        anomaly_min_people=max(2, _env_int("ANOMALY_MIN_PEOPLE", 5)),
        anomaly_persist_s=max(0.0, _env_float("ANOMALY_PERSIST_S", 2.0)),
        anomaly_grace_s=max(0.0, _env_float("ANOMALY_GRACE_S", 1.0)),
        anomaly_hold_s=max(0.0, _env_float("ANOMALY_HOLD_S", 2.0)),
        anomaly_box_expand=max(0.5, _env_float("ANOMALY_BOX_EXPAND", 1.0)),
        anomaly_time_source=(os.getenv("ANOMALY_TIME_SOURCE", "auto").strip().lower() or "auto"),
        anomaly_color_bgr=_parse_bgr_color(os.getenv("ANOMALY_COLOR_BGR")),
        rtsp_transport=(os.getenv("RTSP_TRANSPORT", "auto").strip().lower() or "auto"),
        rtsp_hwaccel=(os.getenv("RTSP_HWACCEL", "auto").strip().lower() or "auto"),
        async_detector=(os.getenv("ASYNC_DETECTOR", "auto").strip().lower() or "auto"),
        rtsp_publish_transport=(os.getenv("RTSP_PUBLISH_TRANSPORT", "tcp").strip().lower() or "tcp"),
        geofence_mode=(os.getenv("GEOFENCE_MODE", "drone").strip().lower() or "drone"),
    )


def parse_cli_overrides(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Parse optional CLI overrides for slicing, full-frame pass, debug seams, and thresholds."""
    parser = argparse.ArgumentParser(description="Stage 4 Field Compute Node")
    parser.add_argument("--use-slicing", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--include-full-frame", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--debug-slice-overlay", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--video-source", type=str, default=None)
    parser.add_argument("--class-conf-thresholds", type=str, default=None)
    parser.add_argument("--target-classes", type=str, default=None)
    parser.add_argument("--detect-interval", type=int, default=None)
    parser.add_argument("--show-track-ids", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--show-conf", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--draw-track-trails", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--chunk-recording", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--anomaly-mode", type=str, choices=("chain", "dbscan"), default=None)
    parser.add_argument("--anomaly-min-people", type=int, default=None)
    parser.add_argument("--anomaly-persist-s", type=float, default=None)
    parser.add_argument("--anomaly-grace-s", type=float, default=None)
    parser.add_argument("--anomaly-hold-s", type=float, default=None)
    parser.add_argument("--anomaly-box-expand", type=float, default=None)
    parser.add_argument("--anomaly-time-source", type=str, choices=("auto", "wall", "video"), default=None)
    parser.add_argument("--rtsp-transport", type=str, choices=("auto", "udp", "tcp"), default=None)
    parser.add_argument("--async-detector", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--geofence-radius-m", type=float, default=None)
    parser.add_argument("--geofence-mode", type=str, choices=("drone", "fixed"), default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    overrides: dict[str, Any] = {}
    if args.use_slicing is not None:
        overrides["use_slicing"] = args.use_slicing
    if args.include_full_frame is not None:
        overrides["include_full_frame"] = args.include_full_frame
    if args.debug_slice_overlay is not None:
        overrides["debug_slice_overlay"] = args.debug_slice_overlay
    if args.video_source is not None:
        overrides["video_source"] = args.video_source
    if args.class_conf_thresholds is not None:
        overrides["class_conf_thresholds"] = parse_class_conf_thresholds(args.class_conf_thresholds)
    if args.target_classes is not None:
        overrides["target_classes"] = parse_target_classes(args.target_classes)
    if args.detect_interval is not None:
        overrides["detect_interval"] = max(1, int(args.detect_interval))
    if args.show_track_ids is not None:
        overrides["show_track_ids"] = args.show_track_ids
    if args.show_conf is not None:
        overrides["show_conf"] = args.show_conf
    if args.draw_track_trails is not None:
        overrides["draw_track_trails"] = args.draw_track_trails
    if args.chunk_recording is not None:
        overrides["chunk_recording_enabled"] = args.chunk_recording
    if args.anomaly_mode is not None:
        overrides["anomaly_mode"] = args.anomaly_mode
    if args.anomaly_min_people is not None:
        overrides["anomaly_min_people"] = max(2, int(args.anomaly_min_people))
    if args.anomaly_persist_s is not None:
        overrides["anomaly_persist_s"] = max(0.0, float(args.anomaly_persist_s))
    if args.anomaly_grace_s is not None:
        overrides["anomaly_grace_s"] = max(0.0, float(args.anomaly_grace_s))
    if args.anomaly_hold_s is not None:
        overrides["anomaly_hold_s"] = max(0.0, float(args.anomaly_hold_s))
    if args.anomaly_box_expand is not None:
        overrides["anomaly_box_expand"] = max(0.5, float(args.anomaly_box_expand))
    if args.anomaly_time_source is not None:
        overrides["anomaly_time_source"] = args.anomaly_time_source
    if args.rtsp_transport is not None:
        overrides["rtsp_transport"] = args.rtsp_transport
    if args.async_detector is not None:
        overrides["async_detector"] = "true" if args.async_detector else "false"
    if args.geofence_radius_m is not None:
        overrides["geofence_radius_m"] = max(0.0, float(args.geofence_radius_m))
    if args.geofence_mode is not None:
        overrides["geofence_mode"] = args.geofence_mode
    return overrides
