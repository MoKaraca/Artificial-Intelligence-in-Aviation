"""Camera intrinsics parser supporting OpenCV / ORB-SLAM3 %YAML:1.0 files."""

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera intrinsics + Brown-Conrady distortion parameters."""

    width: int
    height: int
    fps: float
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @property
    def dist_coeffs(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.p1, self.p2, 0.0], dtype=np.float64)

    def scaled_to(self, width: int, height: int) -> "CameraModel":
        """Scale intrinsics linearly if input video resolution differs from calibration."""
        if width == self.width and height == self.height:
            return self
        sx = width / max(1, self.width)
        sy = height / max(1, self.height)
        return CameraModel(
            width=width,
            height=height,
            fps=self.fps,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            k1=self.k1,
            k2=self.k2,
            p1=self.p1,
            p2=self.p2,
        )


def default_camera_model(width: int = 1280, height: int = 720, hfov_deg: float = 78.0) -> CameraModel:
    """Generate a symmetric pinhole CameraModel from horizontal FOV."""
    fx = (width * 0.5) / math.tan(math.radians(hfov_deg * 0.5))
    return CameraModel(
        width=width,
        height=height,
        fps=25.0,
        fx=round(fx, 2),
        fy=round(fx, 2),
        cx=width * 0.5,
        cy=height * 0.5,
    )


def load_camera_model(yaml_path: Path) -> CameraModel:
    """Load ORB-SLAM3 camera.yaml (ignoring OpenCV %YAML:1.0 header) with safe fallback."""
    if not yaml_path.is_file():
        return default_camera_model()

    lines = yaml_path.read_text(encoding="utf-8").splitlines()
    cleaned = "\n".join(line for line in lines if not line.strip().startswith("%YAML"))
    data = yaml.safe_load(cleaned) or {}

    w = int(data.get("Camera.width", 1280))
    h = int(data.get("Camera.height", 720))
    fallback = default_camera_model(w, h)
    return CameraModel(
        width=w,
        height=h,
        fps=float(data.get("Camera.fps", fallback.fps)),
        fx=float(data.get("Camera1.fx", data.get("Camera.fx", fallback.fx))),
        fy=float(data.get("Camera1.fy", data.get("Camera.fy", fallback.fy))),
        cx=float(data.get("Camera1.cx", data.get("Camera.cx", fallback.cx))),
        cy=float(data.get("Camera1.cy", data.get("Camera.cy", fallback.cy))),
        k1=float(data.get("Camera1.k1", data.get("Camera.k1", 0.0))),
        k2=float(data.get("Camera1.k2", data.get("Camera.k2", 0.0))),
        p1=float(data.get("Camera1.p1", data.get("Camera.p1", 0.0))),
        p2=float(data.get("Camera1.p2", data.get("Camera.p2", 0.0))),
    )
