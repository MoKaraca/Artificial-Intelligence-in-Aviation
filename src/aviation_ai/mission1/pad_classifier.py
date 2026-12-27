"""
Mission 1 Gate 3 (`Spec Fig. 10`): Foreign Obstacle Pad Crop Classifier (`224x224`).

Catches unlabeled foreign obstacles lying on FCP / FAL landing pads (such as the coat
in Spec Fig. 10, backpacks, traffic cones, branches, or debris) that box-overlap checks
against `Vehicle`/`Human` cannot see.

Provides:
  - `synthesize_obstructed_pad`: generates diverse synthetic Fig. 10 obstacle examples
    (coats/tarps, branches, cones/debris, cast shadows) from clean pad crops.
  - `PadObstacleClassifier`: lightweight MobileNetV3-Small binary obstacle detector
    with `.predict_obstacle_prob(crop_bgr)` and `__call__(crop_bgr)` compatible with
    `LandingSuitabilityJudge(crop_classifier=...)`.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def synthesize_obstructed_pad(
    clean_pad_bgr: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Create a synthetic Spec Fig. 10 obstructed pad crop by compositing realistic
    foreign objects (coats, bags, debris, cones, shadows) inside the circular pad area.
    """
    if rng is None:
        rng = np.random.default_rng()

    out = clean_pad_bgr.copy()
    h, w = out.shape[:2]
    if h < 16 or w < 16:
        return out

    cx, cy = w * 0.5, h * 0.5
    pad_r = min(w, h) * 0.38
    n_obstacles = int(rng.integers(1, 3))

    for _ in range(n_obstacles):
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        dist = float(rng.uniform(0.0, pad_r * 0.65))
        ox = int(round(cx + dist * np.cos(angle)))
        oy = int(round(cy + dist * np.sin(angle)))

        mode = int(rng.integers(0, 3))
        mask = np.zeros((h, w), dtype=np.float32)

        # Realistic obstacle colors in BGR: dark coats, jackets, orange cones, olive tarps
        palette = [
            (25, 25, 35),     # black/charcoal coat
            (35, 45, 130),    # maroon/red jacket
            (95, 55, 35),     # navy backpack
            (30, 125, 235),   # safety orange cone
            (45, 95, 85),     # olive tarp/branch
            (40, 165, 195),   # khaki bag
        ]
        color_bgr = np.array(palette[int(rng.integers(0, len(palette)))], dtype=np.float32)
        color_bgr = np.clip(color_bgr + rng.normal(0.0, 12.0, size=3), 0, 255)

        if mode == 0:
            # Irregular polygon (folded coat / backpack / tarp)
            n_verts = int(rng.integers(5, 9))
            rad_base = max(4.0, min(w, h) * float(rng.uniform(0.08, 0.19)))
            angles = np.sort(rng.uniform(0, 2 * np.pi, size=n_verts))
            radii = rad_base * rng.uniform(0.65, 1.30, size=n_verts)
            pts = np.stack(
                [ox + radii * np.cos(angles), oy + radii * np.sin(angles)], axis=1
            ).astype(np.int32)
            cv2.fillPoly(mask, [pts], 1.0)
        elif mode == 1:
            # Elongated object (branch / pole / plank)
            length = max(6.0, min(w, h) * float(rng.uniform(0.18, 0.42)))
            thick = max(2, int(round(min(w, h) * float(rng.uniform(0.03, 0.07)))))
            theta = float(rng.uniform(0.0, np.pi))
            dx, dy = 0.5 * length * np.cos(theta), 0.5 * length * np.sin(theta)
            p1 = (int(round(ox - dx)), int(round(oy - dy)))
            p2 = (int(round(ox + dx)), int(round(oy + dy)))
            cv2.line(mask, p1, p2, 1.0, thickness=thick)
        else:
            # Cluster of small debris / cones
            for _j in range(int(rng.integers(2, 5))):
                jx = int(round(ox + rng.normal(0.0, max(2.0, min(w, h) * 0.06))))
                jy = int(round(oy + rng.normal(0.0, max(2.0, min(w, h) * 0.06))))
                jr = max(2, int(round(min(w, h) * float(rng.uniform(0.04, 0.09)))))
                cv2.circle(mask, (jx, jy), jr, 1.0, -1)

        soft_mask = cv2.GaussianBlur(mask, (3, 3), 0.8)[..., None]
        patch_layer = np.broadcast_to(color_bgr[None, None, :], out.shape)
        out = np.clip(out.astype(np.float32) * (1.0 - soft_mask) + patch_layer * soft_mask, 0, 255).astype(np.uint8)

    return out


def synthesize_cast_shadow_clean_pad(
    clean_pad_bgr: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Create a hard-negative clean pad (label `0.0`) with realistic semi-transparent cast shadows
    (trees, building edges, clouds) so `PadObstacleClassifier` never marks shadowed clean pads `"0"`.
    """
    if rng is None:
        rng = np.random.default_rng()
    out = clean_pad_bgr.copy()
    h, w = out.shape[:2]
    if h < 16 or w < 16:
        return out

    shadow_mask = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[:h, :w]
    if rng.random() < 0.5:
        # Angled half-plane building/canopy shadow crossing the pad
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        offset = float(rng.uniform(-0.25, 0.25)) * min(h, w)
        proj = (xx - w * 0.5) * np.cos(theta) + (yy - h * 0.5) * np.sin(theta)
        shadow_mask[proj >= offset] = 1.0
    else:
        # Irregular dappled tree-branch shadow bands
        for _ in range(int(rng.integers(2, 5))):
            p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            thick = max(4, int(round(min(h, w) * float(rng.uniform(0.10, 0.22)))))
            cv2.line(shadow_mask, p1, p2, 1.0, thickness=thick)

    k = max(5, int(round(min(h, w) * 0.08)) | 1)
    soft_shadow = cv2.GaussianBlur(shadow_mask, (k, k), 0.0)
    dark_factor = float(rng.uniform(0.35, 0.68))

    arr = out.astype(np.float32)
    if arr.ndim == 3:
        # Cool sky-shadow tint (slightly higher blue retention)
        factors = np.array([min(0.85, dark_factor + 0.07), dark_factor, max(0.25, dark_factor - 0.04)], dtype=np.float32)
        scale = 1.0 - soft_shadow[..., None] * (1.0 - factors[None, None, :])
    else:
        scale = 1.0 - soft_shadow * (1.0 - dark_factor)

    return np.clip(arr * scale, 0, 255).astype(np.uint8)


class PadObstacleClassifier:
    """
    Lightweight MobileNetV3-Small binary obstacle detector for FCP/FAL pad crops.

    Target semantics:
      - 0.0 = Clean pad (suitable if Gates 1 & 2 pass)
      - 1.0 = Foreign obstacle / coat / debris on pad (`landing_status = "0"`)
    """

    @staticmethod
    def _resolve_device(device: str | torch.device) -> torch.device:
        if isinstance(device, torch.device):
            return device
        raw = str(device).strip()
        if raw.lower() == "cpu" or not torch.cuda.is_available():
            return torch.device("cpu")
        if raw.isdigit():
            return torch.device(f"cuda:{raw}")
        return torch.device(raw)

    def __init__(
        self,
        pretrained: bool = False,
        device: str = "cpu",
        input_size: int = 224,
    ):
        self.input_size = int(input_size)
        self.device = self._resolve_device(device)

        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        net = mobilenet_v3_small(weights=weights)
        in_features = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_features, 1)
        self.net = net.to(self.device)
        self.net.eval()

    def preprocess_crop(self, crop_bgr: np.ndarray) -> torch.Tensor:
        if crop_bgr.ndim == 2:
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        return tensor

    def predict_obstacle_prob(self, crop_bgr: np.ndarray) -> float:
        if crop_bgr is None or crop_bgr.size == 0:
            return 0.0
        self.net.eval()
        with torch.no_grad():
            x = self.preprocess_crop(crop_bgr)
            logit = self.net(x).squeeze()
            prob = float(torch.sigmoid(logit).item())
        return prob

    def __call__(self, crop_bgr: np.ndarray) -> float:
        return self.predict_obstacle_prob(crop_bgr)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "input_size": self.input_size,
            },
            str(out),
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "PadObstacleClassifier":
        ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
        instance = cls(
            pretrained=False,
            device=device,
            input_size=int(ckpt.get("input_size", 224)),
        )
        instance.net.load_state_dict(ckpt["state_dict"])
        instance.net.eval()
        return instance
