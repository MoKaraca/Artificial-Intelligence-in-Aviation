"""
TEKNOFEST 2026 Spec Multi-Modal & Degradation Augmentations (Mission 1)
=======================================================================
Addresses Spec §2.1 & §3.2 domain shifts:
  - Thermal camera imagery (`p=0.15`): luminance grayscale + contrast stretch + 50/50
    `white-hot` vs `black-hot` polarity inversion.
  - Camera hardware faults (`p=0.15`, Spec Fig. 3): directional motion blur (`k=3..7`)
    or Gaussian defocus blur + optional `0.2%` salt-and-pepper dead pixels.
  - Challenging weather & Evening (`p=0.20`): atmospheric fog/haze veil, rain/snow streaks,
    or low-light gamma darkening (`gamma=1.8..2.6`) + sensor readout noise.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _motion_blur_kernel(ksize: int, angle_deg: float) -> np.ndarray:
    k = max(3, int(ksize) | 1)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    mat = cv2.getRotationMatrix2D((k * 0.5 - 0.5, k * 0.5 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, mat, (k, k))
    s = float(kernel.sum())
    return kernel / s if s > 1e-6 else np.ones((k, k), dtype=np.float32) / float(k * k)


def apply_spec_image_augmentation(
    img_bgr: np.ndarray,
    rng: np.random.Generator | None = None,
    p_thermal: float = 0.15,
    p_fault: float = 0.15,
    p_weather: float = 0.20,
) -> np.ndarray:
    """
    Pure OpenCV/NumPy Spec multi-modal augmentation on a single BGR uint8 image.
    Preserves spatial geometry so bounding boxes remain exact.
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    if rng is None:
        rng = np.random.default_rng()

    out = img_bgr.copy()
    h, w = out.shape[:2]

    # 1. Pseudo-Thermal (white-hot / black-hot)
    if rng.random() < p_thermal:
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY) if out.ndim == 3 else out.copy()
        clahe = cv2.createCLAHE(clipLimit=float(rng.uniform(1.8, 3.2)), tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        if rng.random() < 0.5:
            gray = 255 - gray  # black-hot polarity
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # 2. Spec Fig. 3 Camera Faults (motion/defocus blur + optional dead pixels)
    if rng.random() < p_fault:
        if rng.random() < 0.55:
            ksize = int(rng.choice([3, 5, 7]))
            kernel = _motion_blur_kernel(ksize, float(rng.uniform(0.0, 180.0)))
            out = cv2.filter2D(out, -1, kernel)
        else:
            ksize = int(rng.choice([3, 5, 7]))
            out = cv2.GaussianBlur(out, (ksize, ksize), sigmaX=float(rng.uniform(1.0, 2.5)))

        if rng.random() < 0.45:
            n_px = max(1, int(round(0.002 * h * w)))
            ys = rng.integers(0, h, size=n_px)
            xs = rng.integers(0, w, size=n_px)
            vals = rng.choice([0, 255], size=n_px).astype(np.uint8)
            out[ys, xs] = vals[:, None]

    # 3. Weather / Evening (fog veil, rain/snow streaks, or low-light gamma + noise)
    if rng.random() < p_weather:
        mode = int(rng.integers(0, 3))
        if mode == 0:
            # Fog / haze atmospheric veil
            alpha = float(rng.uniform(0.20, 0.48))
            veil_val = int(rng.integers(185, 235))
            veil = np.full_like(out, veil_val)
            out = cv2.addWeighted(out, 1.0 - alpha, veil, alpha, 0.0)
        elif mode == 1:
            # Rain or snow streaks
            is_snow = rng.random() < 0.45
            overlay = out.copy()
            n_drops = int(rng.integers(60, 140))
            angle_dx = int(rng.integers(-6, 7))
            for _ in range(n_drops):
                x0 = int(rng.integers(0, w))
                y0 = int(rng.integers(0, h))
                if is_snow:
                    r = int(rng.integers(1, 3))
                    cv2.circle(overlay, (x0, y0), r, (235, 235, 240), -1)
                else:
                    ln = int(rng.integers(8, 20))
                    cv2.line(overlay, (x0, y0), (x0 + angle_dx, min(h - 1, y0 + ln)), (210, 215, 220), 1)
            out = cv2.addWeighted(out, 0.72, overlay, 0.28, 0.0)
        else:
            # Evening low-light gamma darkening + sensor readout noise
            gamma = float(rng.uniform(1.8, 2.6))
            norm = (out.astype(np.float32) / 255.0) ** gamma
            noise = rng.normal(0.0, float(rng.uniform(0.015, 0.035)), size=norm.shape).astype(np.float32)
            out = np.clip((norm + noise) * 255.0, 0, 255).astype(np.uint8)

    return out


def build_spec_augmentations(
    p_thermal: float = 0.15,
    p_fault: float = 0.15,
    p_weather: float = 0.20,
) -> Any:
    """
    Build an Albumentations Compose pipeline if installed, or return a lightweight callable
    wrapping `apply_spec_image_augmentation` for consistent offline/online usage.
    """
    try:
        import albumentations as A  # type: ignore

        class _SpecTransform(A.ImageOnlyTransform):
            def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
                return apply_spec_image_augmentation(
                    img, p_thermal=p_thermal, p_fault=p_fault, p_weather=p_weather
                )

        return A.Compose([_SpecTransform(p=1.0)])
    except Exception:
        def _fallback(image: np.ndarray) -> dict[str, np.ndarray]:
            return {
                "image": apply_spec_image_augmentation(
                    image, p_thermal=p_thermal, p_fault=p_fault, p_weather=p_weather
                )
            }

        return _fallback


def apply_spec_batch_augmentations(
    imgs: torch.Tensor,
    p_thermal: float = 0.15,
    p_fault: float = 0.15,
    p_weather: float = 0.20,
) -> torch.Tensor:
    """
    Fast GPU-native vectorized Spec multi-modal augmentations on Ultralytics `[B, 3, H, W]`
    float tensors in `[0.0, 1.0]` (called inside `preprocess_batch` wrapper).
    """
    if imgs.ndim != 4 or imgs.shape[0] == 0:
        return imgs

    out = imgs.clone()
    bs, _, h, w = out.shape
    device = out.device
    dtype = out.dtype

    for i in range(bs):
        im = out[i : i + 1]  # [1, 3, H, W]

        # 1. Pseudo-Thermal (white-hot / black-hot)
        if float(torch.rand(1).item()) < p_thermal:
            # Luminance weighting (works cleanly for RGB or BGR channel orders)
            luma = 0.299 * im[:, 0:1] + 0.587 * im[:, 1:2] + 0.114 * im[:, 2:3]
            lo = torch.quantile(luma.float(), 0.02).to(dtype)
            hi = torch.quantile(luma.float(), 0.98).to(dtype)
            luma = ((luma - lo) / torch.clamp(hi - lo, min=1e-3)).clamp(0.0, 1.0)
            if float(torch.rand(1).item()) < 0.5:
                luma = 1.0 - luma
            im = luma.repeat(1, 3, 1, 1)

        # 2. Spec Fig. 3 Blur + Dead Pixels
        if float(torch.rand(1).item()) < p_fault:
            k = int([3, 5, 7][int(torch.randint(0, 3, (1,)).item())])
            if float(torch.rand(1).item()) < 0.5:
                # Directional 1D motion blur kernel (horizontal or vertical/diagonal)
                kernel = torch.zeros((1, 1, k, k), device=device, dtype=dtype)
                mode = int(torch.randint(0, 3, (1,)).item())
                if mode == 0:
                    kernel[:, :, k // 2, :] = 1.0 / float(k)
                elif mode == 1:
                    kernel[:, :, :, k // 2] = 1.0 / float(k)
                else:
                    diag = torch.eye(k, device=device, dtype=dtype) / float(k)
                    kernel[0, 0] = diag
                im = F.conv2d(im, kernel.repeat(3, 1, 1, 1), padding=k // 2, groups=3)
            else:
                # Defocus box/average blur approximation
                im = F.avg_pool2d(im, kernel_size=k, stride=1, padding=k // 2)

            if float(torch.rand(1).item()) < 0.45:
                # ~0.2% salt-and-pepper dead pixels
                spike_mask = torch.rand((1, 1, h, w), device=device) < 0.002
                spike_val = (torch.rand((1, 1, h, w), device=device) > 0.5).to(dtype)
                im = torch.where(spike_mask, spike_val.expand_as(im), im)

        # 3. Weather (Fog Veil) or Evening (Gamma + Readout Noise)
        if float(torch.rand(1).item()) < p_weather:
            if float(torch.rand(1).item()) < 0.5:
                alpha = float(0.20 + 0.25 * torch.rand(1).item())
                veil = float(0.72 + 0.18 * torch.rand(1).item())
                im = im * (1.0 - alpha) + veil * alpha
            else:
                gamma = float(1.8 + 0.8 * torch.rand(1).item())
                im = torch.clamp(im, 1e-4, 1.0).pow(gamma)
                noise = torch.randn_like(im) * float(0.02 + 0.015 * torch.rand(1).item())
                im = (im + noise).clamp(0.0, 1.0)

        out[i : i + 1] = im.clamp(0.0, 1.0)

    return out
