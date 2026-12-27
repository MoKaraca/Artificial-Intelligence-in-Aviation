"""Video source abstractions: synthetic tactical feed, looping MP4, and live RTSP/UDP."""

from abc import ABC, abstractmethod
import math
import os
import queue
import select
import shutil
import subprocess
import threading
import time

import cv2
import numpy as np

from .config import FieldNodeConfig


_CUDA_DECODE_AVAILABLE: bool | None = None


def _probe_cuda_decode() -> bool:
    """Return True if ffmpeg advertises CUDA hwaccel support (cached)."""
    global _CUDA_DECODE_AVAILABLE
    if _CUDA_DECODE_AVAILABLE is not None:
        return _CUDA_DECODE_AVAILABLE
    if not shutil.which("ffmpeg"):
        _CUDA_DECODE_AVAILABLE = False
        return False
    try:
        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-hwaccels"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        _CUDA_DECODE_AVAILABLE = res.returncode == 0 and any(
            line.strip().lower() == "cuda" for line in res.stdout.splitlines()
        )
    except Exception:
        _CUDA_DECODE_AVAILABLE = False
    return _CUDA_DECODE_AVAILABLE


class BaseVideoSource(ABC):
    """Yields resized BGR frames at target resolution."""

    @abstractmethod
    def read(self) -> np.ndarray:
        """Return next BGR frame (H, W, 3) uint8."""

    def close(self) -> None:
        """Release underlying capture handles."""


class SyntheticVideoSource(BaseVideoSource):
    """Generates a deterministic tactical campus grid video stream with moving targets."""

    def __init__(self, width: int, height: int) -> None:
        self._w = width
        self._h = height
        self._tick = 0
        self._base = self._build_grid_bg(width, height)

    @staticmethod
    def _build_grid_bg(w: int, h: int) -> np.ndarray:
        img = np.full((h, w, 3), (18, 22, 30), dtype=np.uint8)
        for x in range(0, w, 64):
            cv2.line(img, (x, 0), (x, h), (30, 36, 48), 1)
        for y in range(0, h, 64):
            cv2.line(img, (0, y), (w, y), (30, 36, 48), 1)
        # Simulated courtyard walkways for visual ORB-SLAM3 / camera test cues
        cv2.rectangle(img, (w // 5, h // 5), (w * 4 // 5, h * 4 // 5), (42, 52, 68), 2)
        cv2.putText(
            img,
            "YTU ORTA BAHCE · SYNTHETIC BENCH FEED",
            (w // 2 - 190, h - 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (95, 115, 145),
            1,
            cv2.LINE_AA,
        )
        return img

    def read(self) -> np.ndarray:
        frame = self._base.copy()
        t = self._tick
        # Draw textured moving background points so encoder / SLAM see motion
        phase = (t // 125) % 2
        if phase == 0:
            start_x = int(self._w * 0.28 + 20.0 * math.sin(t * 0.03))
            base_y = int(self._h * 0.52)
            for i in range(9):
                cv2.circle(frame, (start_x + i * 56, base_y + i * 7), 8, (180, 210, 230), -1)
        else:
            cx0 = int(self._w * 0.54 + 15.0 * math.cos(t * 0.04))
            cy0 = int(self._h * 0.48)
            for i in range(14):
                ang = (2.0 * math.pi * i) / 7.0
                ring = 20.0 if i < 7 else 44.0
                cx = int(cx0 + ring * math.cos(ang))
                cy = int(cy0 + ring * math.sin(ang))
                cv2.circle(frame, (cx, cy), 8, (150, 175, 225), -1)

        self._tick += 1
        return frame


def make_no_signal_frame(width: int, height: int, subtitle: str = "") -> np.ndarray:
    """Render a clean dark placeholder frame instead of fake synthetic crowd targets."""
    img = np.full((height, width, 3), (14, 16, 22), dtype=np.uint8)
    title = "NO DRONE VIDEO SIGNAL"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.7, min(1.4, width / 960.0))
    thickness = 2
    (tw, th), _ = cv2.getTextSize(title, font, scale, thickness)
    tx = max(10, (width - tw) // 2)
    ty = max(th + 10, (height + th) // 2 - (14 if subtitle else 0))
    cv2.putText(img, title, (tx, ty), font, scale, (190, 200, 215), thickness, cv2.LINE_AA)
    if subtitle:
        sub_scale = max(0.45, scale * 0.5)
        (sw, sh), _ = cv2.getTextSize(subtitle, font, sub_scale, 1)
        sx = max(10, (width - sw) // 2)
        sy = min(height - 16, ty + sh + 18)
        cv2.putText(img, subtitle, (sx, sy), font, sub_scale, (115, 130, 150), 1, cv2.LINE_AA)
    return img


class OpenCvVideoSource(BaseVideoSource):
    """Reads an MP4 file (looped) or live RTSP/UDP stream via OpenCV with low-latency FFmpeg options."""

    def __init__(
        self,
        source: str,
        width: int,
        height: int,
        rtsp_transport: str = "auto",
    ) -> None:
        self._source = source
        self._w = width
        self._h = height
        self._is_file = "://" not in source
        self._rtsp_transport = (rtsp_transport or "auto").strip().lower()
        self._backoff_s = 1.0
        self._next_retry_t = 0.0
        self._no_signal_frame = make_no_signal_frame(width, height, source)
        self._fallback = SyntheticVideoSource(width, height) if self._is_file else None
        self._cap = self._open_capture()

    def _open_capture(self) -> cv2.VideoCapture:
        if not self._is_file:
            tr = "tcp" if self._rtsp_transport == "tcp" else "udp"
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                f"rtsp_transport;{tr}|fflags;nobuffer|flags;low_delay|max_delay;200000"
            )
            cap = cv2.VideoCapture(self._source, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        return cv2.VideoCapture(self._source)

    def _reopen(self) -> None:
        try:
            self._cap.release()
        except Exception:
            pass
        self._cap = self._open_capture()

    def _offline_frame(self) -> np.ndarray:
        if self._fallback is not None:
            return self._fallback.read()
        return self._no_signal_frame.copy()

    def read(self) -> np.ndarray:
        now = time.monotonic()
        if not self._cap.isOpened():
            if not self._is_file and now < self._next_retry_t:
                time.sleep(0.05)
                return self._offline_frame()
            self._reopen()
            if not self._cap.isOpened():
                if not self._is_file:
                    self._next_retry_t = time.monotonic() + self._backoff_s
                    self._backoff_s = min(5.0, self._backoff_s * 2.0)
                    time.sleep(0.05)
                return self._offline_frame()

        ok, frame = self._cap.read()
        if not ok or frame is None:
            if self._is_file and self._cap.isOpened():
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
            if not ok or frame is None:
                if not self._is_file:
                    try:
                        self._cap.release()
                    except Exception:
                        pass
                    self._next_retry_t = time.monotonic() + self._backoff_s
                    self._backoff_s = min(5.0, self._backoff_s * 2.0)
                    time.sleep(0.05)
                return self._offline_frame()

        self._backoff_s = 1.0
        self._next_retry_t = 0.0
        if frame.shape[1] != self._w or frame.shape[0] != self._h:
            frame = cv2.resize(frame, (self._w, self._h))
        return frame

    def close(self) -> None:
        self._cap.release()


class FfmpegRtspVideoSource(BaseVideoSource):
    """Zero-buffer FFmpeg RTSP reader with optional CUDA NVDEC and auto UDP->TCP fallback."""

    def __init__(
        self,
        source: str,
        width: int,
        height: int,
        transport: str = "auto",
        hwaccel: str = "auto",
        udp_timeout_s: float = 2.5,
        read_timeout_s: float = 4.0,
    ) -> None:
        self._source = source
        self._w = int(width)
        self._h = int(height)
        self._frame_bytes = self._w * self._h * 3
        self._buf = bytearray(self._frame_bytes)
        self._buf_view = memoryview(self._buf)
        self._transport_pref = (transport or "auto").strip().lower()
        self._active_transport = "tcp" if self._transport_pref == "tcp" else "udp"
        self._udp_timeout_s = max(0.5, float(udp_timeout_s))
        self._read_timeout_s = max(1.0, float(read_timeout_s))
        self._hwaccel_pref = (hwaccel or "auto").strip().lower()
        self._use_cuda = (
            True
            if self._hwaccel_pref == "cuda"
            else False
            if self._hwaccel_pref == "none"
            else _probe_cuda_decode()
        )
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_thread: threading.Thread | None = None
        self._closed = False
        self._backoff_s = 1.0
        self._next_retry_t = 0.0
        self._no_signal_frame = make_no_signal_frame(self._w, self._h, self._source)

    @property
    def active_transport(self) -> str:
        return self._active_transport

    @property
    def uses_cuda_decode(self) -> bool:
        return self._use_cuda

    def _build_cmd(self, transport: str) -> list[str]:
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-fflags",
            "nobuffer+discardcorrupt",
            "-flags",
            "low_delay",
            "-flags2",
            "fast",
            "-probesize",
            "65536",
            "-analyzeduration",
            "100000",
            "-max_delay",
            "0",
            "-reorder_queue_size",
            "0",
            "-rtsp_transport",
            transport,
            "-timeout",
            "3000000",
        ]
        if self._use_cuda:
            cmd.extend(["-hwaccel", "cuda"])
        cmd.extend(
            [
                "-i",
                self._source,
                "-an",
                "-sn",
                "-dn",
                "-fps_mode",
                "passthrough",
                "-vf",
                f"scale={self._w}:{self._h}:flags=fast_bilinear",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "pipe:1",
            ]
        )
        return cmd

    def _drain_stderr(self, proc: subprocess.Popen[bytes]) -> None:
        pipe = proc.stderr
        if pipe is None:
            return
        try:
            for raw_line in iter(pipe.readline, b""):
                text = raw_line.decode("utf-8", errors="replace").strip()
                if text:
                    print(f"[ingest:ffmpeg] {text}")
        except Exception:
            pass

    def _close_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _start_proc(self, transport: str) -> bool:
        self._close_proc()
        self._active_transport = transport
        cmd = self._build_cmd(transport)
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(self._proc,),
                name="ingest-stderr",
                daemon=True,
            )
            self._stderr_thread.start()
            print(
                f"[ingest] Started FFmpeg RTSP ({transport.upper()}, "
                f"hwaccel={'cuda' if self._use_cuda else 'cpu'}, {self._w}x{self._h}) -> {self._source}"
            )
            return True
        except Exception as exc:
            print(f"[ingest] Failed to launch FFmpeg RTSP ({transport}): {exc}")
            self._proc = None
            return False

    def _read_exact(self, timeout_s: float) -> bool:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return False
        stdout = proc.stdout
        deadline = time.monotonic() + timeout_s
        got = 0
        use_select = os.name == "posix"
        fd = stdout.fileno() if use_select else -1

        while got < self._frame_bytes and not self._closed:
            if proc.poll() is not None:
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            if use_select:
                try:
                    ready, _, _ = select.select([fd], [], [], remaining)
                except (OSError, ValueError):
                    return False
                if not ready:
                    return False
                try:
                    chunk = os.read(fd, self._frame_bytes - got)
                except OSError:
                    return False
                if not chunk:
                    return False
                end = got + len(chunk)
                self._buf_view[got:end] = chunk
                got = end
            else:
                try:
                    n = stdout.readinto(self._buf_view[got:])
                except Exception:
                    return False
                if not n:
                    return False
                got += n
        return got == self._frame_bytes

    def read(self) -> np.ndarray:
        if self._closed:
            return self._no_signal_frame.copy()

        if self._proc is None or self._proc.poll() is not None:
            if time.monotonic() < self._next_retry_t:
                time.sleep(0.05)
                return self._no_signal_frame.copy()
            if not self._start_proc(self._active_transport):
                self._next_retry_t = time.monotonic() + self._backoff_s
                self._backoff_s = min(5.0, self._backoff_s * 2.0)
                time.sleep(0.05)
                return self._no_signal_frame.copy()
            timeout = (
                self._udp_timeout_s
                if (self._transport_pref == "auto" and self._active_transport == "udp")
                else self._read_timeout_s
            )
            if self._read_exact(timeout):
                self._backoff_s = 1.0
                self._next_retry_t = 0.0
                return np.frombuffer(bytes(self._buf), dtype=np.uint8).reshape((self._h, self._w, 3))
            if self._transport_pref == "auto" and self._active_transport == "udp":
                print(
                    f"[ingest] RTSP UDP produced no frames within {self._udp_timeout_s:.1f}s; "
                    f"falling back to TCP"
                )
                if self._start_proc("tcp") and self._read_exact(self._read_timeout_s):
                    self._backoff_s = 1.0
                    self._next_retry_t = 0.0
                    return np.frombuffer(bytes(self._buf), dtype=np.uint8).reshape((self._h, self._w, 3))
            self._close_proc()
            self._next_retry_t = time.monotonic() + self._backoff_s
            self._backoff_s = min(5.0, self._backoff_s * 2.0)
            return self._no_signal_frame.copy()

        if self._read_exact(self._read_timeout_s):
            self._backoff_s = 1.0
            self._next_retry_t = 0.0
            return np.frombuffer(bytes(self._buf), dtype=np.uint8).reshape((self._h, self._w, 3))

        # Stream stalled or dropped: reconnect once cleanly
        print(f"[ingest] RTSP stream ({self._active_transport.upper()}) stalled/ended; reconnecting...")
        self._close_proc()
        if self._start_proc(self._active_transport) and self._read_exact(self._read_timeout_s):
            self._backoff_s = 1.0
            self._next_retry_t = 0.0
            return np.frombuffer(bytes(self._buf), dtype=np.uint8).reshape((self._h, self._w, 3))
        self._close_proc()
        self._next_retry_t = time.monotonic() + self._backoff_s
        self._backoff_s = min(5.0, self._backoff_s * 2.0)
        return self._no_signal_frame.copy()

    def close(self) -> None:
        self._closed = True
        self._close_proc()


class PrefetchVideoSource(BaseVideoSource):
    """Background reader thread prefetching frames ahead of GPU inference."""

    def __init__(
        self,
        inner: BaseVideoSource,
        queue_size: int = 2,
        drop_oldest: bool = False,
    ) -> None:
        self._inner = inner
        self._drop_oldest = bool(drop_oldest)
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max(1, int(queue_size)))
        self._stop_event = threading.Event()
        self._last_error: Exception | None = None
        self._thread = threading.Thread(
            target=self._reader_loop,
            name="video-prefetch",
            daemon=True,
        )
        self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                frame = self._inner.read()
            except Exception as exc:
                self._last_error = exc
                break

            if self._drop_oldest:
                if self._queue.full():
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    self._queue.put_nowait(frame)
                except queue.Full:
                    pass
            else:
                while not self._stop_event.is_set():
                    try:
                        self._queue.put(frame, timeout=0.05)
                        break
                    except queue.Full:
                        continue

    def read(self) -> np.ndarray:
        while not self._stop_event.is_set():
            try:
                return self._queue.get(timeout=0.1)
            except queue.Empty:
                if not self._thread.is_alive():
                    if self._last_error is not None:
                        raise self._last_error
                    return self._inner.read()
        return self._inner.read()

    def close(self) -> None:
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._inner.close()


def create_video_source(cfg: FieldNodeConfig) -> BaseVideoSource:
    """Instantiate configured video source."""
    if cfg.video_source.lower() == "synthetic":
        return SyntheticVideoSource(cfg.video_width, cfg.video_height)
    if cfg.video_source.lower().startswith("rtsp://") and shutil.which("ffmpeg"):
        raw: BaseVideoSource = FfmpegRtspVideoSource(
            cfg.video_source,
            cfg.video_width,
            cfg.video_height,
            transport=cfg.rtsp_transport,
            hwaccel=cfg.rtsp_hwaccel,
        )
        return PrefetchVideoSource(raw, queue_size=1, drop_oldest=True)
    raw = OpenCvVideoSource(
        cfg.video_source,
        cfg.video_width,
        cfg.video_height,
        rtsp_transport=cfg.rtsp_transport,
    )
    is_live = "://" in cfg.video_source
    return PrefetchVideoSource(raw, queue_size=1 if is_live else 2, drop_oldest=is_live)
