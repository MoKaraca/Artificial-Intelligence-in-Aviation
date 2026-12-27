"""Environment-driven settings for the BLM3010 GCS backend."""

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Runtime configuration loaded from environment variables."""

    data_dir: Path
    static_dir: Path
    truenas_tailscale_ip: str
    mediamtx_webrtc_url: str
    worker_auth_token: str
    auto_purge_chunks: bool
    max_altitude_m: float = 100.0


def get_settings() -> Settings:
    """Build a Settings instance from the current process environment."""
    tailscale_ip = os.getenv("TRUENAS_TAILSCALE_IP", "127.0.0.1").strip()
    default_webrtc = f"http://{tailscale_ip}:8889/drone/"
    return Settings(
        data_dir=Path(os.getenv("DATA_DIR", "/data")),
        static_dir=Path(os.getenv("STATIC_DIR", "/app/static")),
        truenas_tailscale_ip=tailscale_ip,
        mediamtx_webrtc_url=os.getenv("MEDIAMTX_WEBRTC_URL", default_webrtc).strip(),
        worker_auth_token=os.getenv("WORKER_AUTH_TOKEN", "").strip(),
        auto_purge_chunks=os.getenv("AUTO_PURGE_CHUNKS", "false").strip().lower()
        in {"1", "true", "yes", "on"},
        max_altitude_m=float(os.getenv("MAX_ALTITUDE_M", "100.0")),
    )
