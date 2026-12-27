"""
Competition-day resilience guards:
  1. CorruptFrameDetector (<2 ms): detects lost/black frames, frozen duplicates, and
     salt-and-pepper dead pixels (Spec §2.1, Figs. 3).
  2. LatencyGovernor: monitors elapsed time vs remaining frames inside the strict 60-min
     session budget (2,250 frames -> 1.60s/frame hard limit) and degrades gracefully.
  3. IdempotentFrameLedger: SQLite-persisted sent-frame registry preventing duplicate POST
     rate-limit bans (Spec §2.1.3).
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class FrameHealthReport:
    status: str  # "OK" | "BLACK_OR_LOST" | "FROZEN_DUPLICATE" | "DEAD_PIXELS"
    cleaned_frame: np.ndarray | None
    mean_luma: float
    std_luma: float
    diff_mad: float


class CorruptFrameDetector:
    """Fast (<2 ms via strided subsampling) frame integrity checker & median denoiser."""

    def __init__(
        self,
        black_std_thr: float = 3.0,
        black_mean_thr: float = 6.0,
        frozen_mad_thr: float = 0.35,
        dead_pixel_spike_thr: float = 0.015,
    ):
        self.black_std_thr = float(black_std_thr)
        self.black_mean_thr = float(black_mean_thr)
        self.frozen_mad_thr = float(frozen_mad_thr)
        self.dead_pixel_spike_thr = float(dead_pixel_spike_thr)
        self._prev_thumb: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_thumb = None

    def inspect(self, frame_bgr: np.ndarray | None) -> FrameHealthReport:
        if frame_bgr is None or frame_bgr.size == 0:
            return FrameHealthReport("BLACK_OR_LOST", None, 0.0, 0.0, 0.0)

        # Stride subsample (~1/16th pixels) for <2 ms inspection even on 4K frames
        sub = frame_bgr[::4, ::4]
        gray_sub = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY) if sub.ndim == 3 else sub

        mean_val = float(np.mean(gray_sub))
        std_val = float(np.std(gray_sub))
        if std_val < self.black_std_thr and mean_val < self.black_mean_thr:
            return FrameHealthReport("BLACK_OR_LOST", frame_bgr, mean_val, std_val, 0.0)

        diff_mad = 999.0
        if self._prev_thumb is not None and self._prev_thumb.shape == gray_sub.shape:
            diff_mad = float(np.mean(np.abs(gray_sub.astype(np.float32) - self._prev_thumb.astype(np.float32))))
            if diff_mad < self.frozen_mad_thr:
                return FrameHealthReport("FROZEN_DUPLICATE", frame_bgr, mean_val, std_val, diff_mad)

        self._prev_thumb = gray_sub.copy()

        # Detect salt-and-pepper dead pixels on an unstrided center ROI (~0.2 ms)
        # so single-pixel spikes aren't skipped by [::4, ::4] downsampling
        h, w = frame_bgr.shape[:2]
        roi_y1, roi_y2 = max(0, h // 4), min(h, (3 * h) // 4)
        roi_x1, roi_x2 = max(0, w // 4), min(w, (3 * w) // 4)
        roi = frame_bgr[roi_y1:roi_y2, roi_x1:roi_x2]
        if roi.shape[0] > 256 or roi.shape[1] > 256:
            cy, cx = h // 2, w // 2
            roi = frame_bgr[max(0, cy - 128):min(h, cy + 128), max(0, cx - 128):min(w, cx + 128)]
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        med_roi = cv2.medianBlur(gray_roi, 3)
        spike_frac = float(np.mean(np.abs(gray_roi.astype(np.int16) - med_roi.astype(np.int16)) > 75))
        if spike_frac >= self.dead_pixel_spike_thr:
            cleaned = cv2.medianBlur(frame_bgr, 3)
            return FrameHealthReport("DEAD_PIXELS", cleaned, mean_val, std_val, diff_mad)

        return FrameHealthReport("OK", frame_bgr, mean_val, std_val, diff_mad)


class LatencyGovernor:
    """
    Adaptive per-frame compute budget controller ensuring 2,250 frames finish inside 60 min.
    """

    def __init__(
        self,
        total_frames: int = 2250,
        session_budget_s: float = 3600.0,
        safety_margin_s: float = 300.0,
    ):
        self.total_frames = int(total_frames)
        self.effective_budget_s = max(10.0, float(session_budget_s) - float(safety_margin_s))
        self.start_time = time.monotonic()

    def reset(self, start_time: float | None = None) -> None:
        self.start_time = time.monotonic() if start_time is None else float(start_time)

    def get_policy(self, frames_done: int, now: float | None = None) -> dict[str, object]:
        cur = time.monotonic() if now is None else float(now)
        elapsed = max(0.0, cur - self.start_time)
        remaining_frames = max(1, self.total_frames - int(frames_done))
        remaining_time = self.effective_budget_s - elapsed
        allowed_sec_per_frame = remaining_time / float(remaining_frames)

        if allowed_sec_per_frame >= 1.15:
            mode = "FULL"
            m3_stride = 2
            allow_tta = True
        elif allowed_sec_per_frame >= 0.75:
            mode = "FAST"
            m3_stride = 4
            allow_tta = False
        else:
            mode = "EMERGENCY"
            m3_stride = 6
            allow_tta = False

        return {
            "mode": mode,
            "allowed_sec_per_frame": allowed_sec_per_frame,
            "m3_search_stride": m3_stride,
            "allow_tta": allow_tta,
            "remaining_time_s": remaining_time,
        }


class IdempotentFrameLedger:
    """
    SQLite-persisted frame submission ledger preventing Spec §2.1.3 duplicate-POST lockouts.
    """

    def __init__(self, db_path: str | Path = ":memory:"):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS submitted_frames (
                frame_key TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                payload_sha256 TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def has_sent(self, frame_key: str) -> bool:
        row = self._conn.execute(
            "SELECT status FROM submitted_frames WHERE frame_key = ?", (frame_key,)
        ).fetchone()
        return row is not None and row[0] in ("IN_FLIGHT", "SENT")

    def mark_in_flight(self, frame_key: str, payload_json: str) -> bool:
        """Atomically claim `frame_key` for transmission; returns False if already sent/claimed."""
        if self.has_sent(frame_key):
            return False
        digest = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
        try:
            self._conn.execute(
                "INSERT INTO submitted_frames (frame_key, status, payload_sha256, updated_at) VALUES (?, 'IN_FLIGHT', ?, ?)",
                (frame_key, digest, time.time()),
            )
            self._conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False

    def mark_sent(self, frame_key: str) -> None:
        self._conn.execute(
            "UPDATE submitted_frames SET status = 'SENT', updated_at = ? WHERE frame_key = ?",
            (time.time(), frame_key),
        )
        self._conn.commit()

    def count_sent(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) FROM submitted_frames WHERE status = 'SENT'"
        ).fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        self._conn.close()
