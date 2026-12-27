"""
Online Sim(3) health-window calibrator and 6-state Constant-Velocity Kalman filter
for Mission 2 (40% of competition score).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _is_valid_xyz(xyz: Sequence[float] | np.ndarray | None) -> bool:
    if xyz is None or len(xyz) != 3:
        return False
    return all(isinstance(v, (int, float, np.number)) and math.isfinite(float(v)) for v in xyz)


def umeyama_alignment(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Solve Sim(3) alignment minimizing sum ||dst_i - (s * R @ src_i + t)||^2 in pure NumPy.

    Falls back gracefully to pure scale+translation alignment if trajectory points are
    degenerate/collinear (e.g., straight-line flight during the first 450 frames).
    """
    src = np.asarray(src_pts, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst_pts, dtype=np.float64).reshape(-1, 3)
    if len(src) == 0:
        return 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    if len(src) < 2:
        return 1.0, np.eye(3, dtype=np.float64), dst[0] - src[0]

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    var_src = float(np.mean(np.sum(src_c ** 2, axis=1)))
    if var_src < 1e-9:
        return 1.0, np.eye(3, dtype=np.float64), mu_dst - mu_src

    cov = (dst_c.T @ src_c) / float(len(src))
    u, singular_vals, vt = np.linalg.svd(cov)

    # Degeneracy check: straight-line flight only spans 1D -> rotation around flight axis is ambiguous
    rank_est = int(np.sum(singular_vals > 1e-6))
    if rank_est < 2:
        # Use path-length ratio and 1D direction alignment fallback
        src_norm = float(np.sqrt(np.sum(src_c ** 2)))
        dst_norm = float(np.sqrt(np.sum(dst_c ** 2)))
        scale = dst_norm / max(src_norm, 1e-9)
        r_mat = np.eye(3, dtype=np.float64)
        # If directions differ strongly on 1D axis, align via SVD reflection-safe sign
        if np.sum(singular_vals) > 1e-8:
            d_sign = np.ones(3, dtype=np.float64)
            if np.linalg.det(u) * np.linalg.det(vt) < 0:
                d_sign[-1] = -1.0
            r_mat = u @ np.diag(d_sign) @ vt
        t_vec = mu_dst - scale * (r_mat @ mu_src)
        return float(scale), r_mat, t_vec

    d_sign = np.ones(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d_sign[-1] = -1.0
    r_mat = u @ np.diag(d_sign) @ vt
    scale = float(np.sum(singular_vals * d_sign) / var_src)
    if scale <= 1e-6 or not math.isfinite(scale):
        scale = 1.0
    t_vec = mu_dst - scale * (r_mat @ mu_src)
    return scale, r_mat, t_vec


class ConstantVelocityEKF3D:
    """
    6-DOF Constant-Velocity Kalman filter over [x, y, z, vx, vy, vz].
    Maintains smooth trajectory coasting across dropped/blurry/over-sea frames.
    """

    def __init__(
        self,
        dt: float = 1.0 / 7.5,
        process_pos_noise: float = 0.08,
        process_vel_noise: float = 0.80,
        meas_noise: float = 0.25,
    ):
        self.dt = float(dt)
        self.process_pos_noise = float(process_pos_noise)
        self.process_vel_noise = float(process_vel_noise)
        self.meas_noise = float(meas_noise)

        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64) * 1.0
        self.H = np.zeros((3, 6), dtype=np.float64)
        self.H[:3, :3] = np.eye(3, dtype=np.float64)
        self._initialized = False

    def reset(self) -> None:
        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64)
        self._initialized = False

    def initialize(self, pos_xyz: Sequence[float] | np.ndarray) -> None:
        self.x[:3] = np.asarray(pos_xyz, dtype=np.float64).reshape(3)
        self.x[3:] = 0.0
        self.P = np.eye(6, dtype=np.float64) * 0.5
        self._initialized = True

    def _transition(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        f_mat = np.eye(6, dtype=np.float64)
        f_mat[0, 3] = dt
        f_mat[1, 4] = dt
        f_mat[2, 5] = dt
        q_mat = np.diag(
            [
                self.process_pos_noise,
                self.process_pos_noise,
                self.process_pos_noise,
                self.process_vel_noise,
                self.process_vel_noise,
                self.process_vel_noise,
            ]
        )
        return f_mat, q_mat

    def predict(self, dt: float | None = None) -> np.ndarray:
        if not self._initialized:
            return self.x[:3].copy()
        step_dt = self.dt if dt is None else float(dt)
        f_mat, q_mat = self._transition(step_dt)
        self.x = f_mat @ self.x
        self.P = f_mat @ self.P @ f_mat.T + q_mat
        return self.x[:3].copy()

    def update(self, meas_xyz: Sequence[float] | np.ndarray, meas_noise_scale: float = 1.0) -> np.ndarray:
        z = np.asarray(meas_xyz, dtype=np.float64).reshape(3)
        if not self._initialized:
            self.initialize(z)
            return z.copy()

        r_mat = np.eye(3, dtype=np.float64) * (self.meas_noise * float(meas_noise_scale))
        y = z - (self.H @ self.x)
        s_mat = self.H @ self.P @ self.H.T + r_mat
        k_gain = self.P @ self.H.T @ np.linalg.inv(s_mat)
        self.x = self.x + k_gain @ y
        i_kh = np.eye(6, dtype=np.float64) - k_gain @ self.H
        self.P = i_kh @ self.P
        return self.x[:3].copy()


class OnlineHealthCalibrator:
    """
    Calibrates raw monocular VO coordinates against server ground truth while
    `health_status == 1` (first 450 frames+), echoes GT unchanged when healthy, and
    aligns + EKF-filters predictions smoothly when `health_status == 0`.
    """

    def __init__(self, dt: float = 1.0 / 7.5, refit_interval: int = 25):
        self.ekf = ConstantVelocityEKF3D(dt=dt)
        self.refit_interval = int(refit_interval)

        self._paired_raw: list[np.ndarray] = []
        self._paired_gt: list[np.ndarray] = []
        self._scale: float = 1.0
        self._rot: np.ndarray = np.eye(3, dtype=np.float64)
        self._trans: np.ndarray = np.zeros(3, dtype=np.float64)
        self._anchor_offset: np.ndarray = np.zeros(3, dtype=np.float64)

        self._prev_health: int | None = None
        self._last_healthy_raw: np.ndarray | None = None
        self._last_healthy_gt: np.ndarray | None = None

    def reset(self) -> None:
        self.ekf.reset()
        self._paired_raw.clear()
        self._paired_gt.clear()
        self._scale = 1.0
        self._rot = np.eye(3, dtype=np.float64)
        self._trans = np.zeros(3, dtype=np.float64)
        self._anchor_offset = np.zeros(3, dtype=np.float64)
        self._prev_health = None
        self._last_healthy_raw = None
        self._last_healthy_gt = None

    def _fit_alignment(self) -> None:
        if len(self._paired_raw) < 3:
            return
        src = np.stack(self._paired_raw, axis=0)
        dst = np.stack(self._paired_gt, axis=0)
        self._scale, self._rot, self._trans = umeyama_alignment(src, dst)

    def _transform(self, raw_xyz: np.ndarray) -> np.ndarray:
        return self._scale * (self._rot @ raw_xyz) + self._trans + self._anchor_offset

    @property
    def calibration_params(self) -> dict[str, object]:
        return {
            "scale": self._scale,
            "rotation": self._rot.copy(),
            "translation": self._trans.copy(),
            "samples": len(self._paired_raw),
        }

    def step(
        self,
        raw_vo_xyz: Sequence[float] | np.ndarray | None,
        health_status: int,
        server_gt_xyz: Sequence[float] | np.ndarray | None = None,
        visual_ok: bool = True,
    ) -> np.ndarray:
        """
        Process one frame:
          - If health_status == 1 and server_gt_xyz is finite: record pair, update EKF,
            and echo server_gt_xyz unchanged (0.00 m error).
          - If health_status == 0: transform raw_vo_xyz into metric world space (with
            zero-jump boundary anchor) and update/coast via 6-DOF EKF.
        """
        health = int(health_status)

        if health == 1 and _is_valid_xyz(server_gt_xyz):
            gt_vec = np.asarray(server_gt_xyz, dtype=np.float64).reshape(3)
            if self.ekf._initialized:
                self.ekf.predict()
            self.ekf.update(gt_vec, meas_noise_scale=0.05)

            if visual_ok and _is_valid_xyz(raw_vo_xyz):
                raw_vec = np.asarray(raw_vo_xyz, dtype=np.float64).reshape(3)
                self._paired_raw.append(raw_vec)
                self._paired_gt.append(gt_vec)
                self._last_healthy_raw = raw_vec
                self._last_healthy_gt = gt_vec
                if len(self._paired_raw) % self.refit_interval == 0:
                    self._fit_alignment()

            self._anchor_offset = np.zeros(3, dtype=np.float64)
            self._prev_health = 1
            return gt_vec.copy()

        # Transition from healthy -> unhealthy: refit Sim(3) & eliminate boundary jump
        if self._prev_health == 1:
            self._fit_alignment()
            if self._last_healthy_raw is not None and self._last_healthy_gt is not None:
                self._anchor_offset = np.zeros(3, dtype=np.float64)
                pred_at_boundary = self._transform(self._last_healthy_raw)
                self._anchor_offset = self._last_healthy_gt - pred_at_boundary

        self._prev_health = 0
        predicted = self.ekf.predict()

        if visual_ok and _is_valid_xyz(raw_vo_xyz):
            raw_vec = np.asarray(raw_vo_xyz, dtype=np.float64).reshape(3)
            aligned = self._transform(raw_vec)
            return self.ekf.update(aligned, meas_noise_scale=1.0)

        # Degenerate visual frame (sea/blur/black): coast smoothly using EKF constant velocity
        return predicted
