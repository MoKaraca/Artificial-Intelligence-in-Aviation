"""Environment-driven configuration for the Stage 5 SLAM worker."""

from dataclasses import dataclass
import os
from pathlib import Path


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class SlamWorkerConfig:
    """Runtime settings parsed from environment variables."""

    gcs_http_url: str
    worker_auth_token: str
    data_dir: Path
    camera_config: Path
    slam_engine: str
    orbslam3_bin: Path
    orbslam3_vocab: Path
    poll_interval_s: float
    frame_stride: int
    auto_purge_chunks: bool
    default_origin_lat: float = 41.0255
    default_origin_lon: float = 28.8895
    default_origin_alt_m: float = 10.0


def load_config() -> SlamWorkerConfig:
    """Load SlamWorkerConfig with TrueNAS shared-dataset defaults."""
    return SlamWorkerConfig(
        gcs_http_url=os.getenv("GCS_HTTP_URL", "http://127.0.0.1:8000").rstrip("/"),
        worker_auth_token=os.getenv("WORKER_AUTH_TOKEN", ""),
        data_dir=Path(os.getenv("DATA_DIR", "/data")),
        camera_config=Path(os.getenv("CAMERA_CONFIG", "/config/camera.yaml")),
        slam_engine=os.getenv("SLAM_ENGINE", "orbslam3").strip().lower(),
        orbslam3_bin=Path(os.getenv("ORBSLAM3_BIN", "/opt/orbslam3/mono_stream_runner")),
        orbslam3_vocab=Path(os.getenv("ORBSLAM3_VOCAB", "/data/slam_vocab/ORBvoc.txt")),
        poll_interval_s=max(0.15, float(os.getenv("POLL_INTERVAL_S", "0.4"))),
        frame_stride=max(1, int(os.getenv("FRAME_STRIDE", "1"))),
        auto_purge_chunks=_env_bool("AUTO_PURGE_CHUNKS", False),
        default_origin_lat=float(os.getenv("DEFAULT_ORIGIN_LAT", "41.0255")),
        default_origin_lon=float(os.getenv("DEFAULT_ORIGIN_LON", "28.8895")),
        default_origin_alt_m=float(os.getenv("DEFAULT_ORIGIN_ALT_M", "10.0")),
    )
