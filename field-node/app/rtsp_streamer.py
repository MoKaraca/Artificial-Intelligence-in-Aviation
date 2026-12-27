"""Single-stream low-latency H.264 RTSP publisher feeding TrueNAS MediaMTX."""

import queue
import shutil
import subprocess
import threading

import numpy as np


def _probe_nvenc() -> bool:
    """Return True only if ffmpeg supports h264_nvenc AND a CUDA NVENC device initializes."""
    if not shutil.which("ffmpeg"):
        return False
    try:
        probe = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x256:r=5",
                "-frames:v",
                "1",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "h264_nvenc",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=15,
        )
        return probe.returncode == 0
    except Exception:
        return False


class RtspStreamer:
    """Pipes annotated BGR frames into FFmpeg -> RTSP TCP toward MediaMTX (-bf 0 low-latency)."""

    def __init__(
        self,
        rtsp_url: str,
        width: int,
        height: int,
        fps: int,
        bitrate_kbps: int = 2000,
        encoder_pref: str = "auto",
        rtsp_transport: str = "tcp",
    ) -> None:
        self._rtsp_url = rtsp_url
        self._w = width
        self._h = height
        self._fps = fps
        self._bitrate_kbps = bitrate_kbps
        self._rtsp_transport = (rtsp_transport or "tcp").strip().lower()
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_thread: threading.Thread | None = None
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._writer_thread: threading.Thread | None = None

        if not shutil.which("ffmpeg"):
            self._encoder = "none"
            print("[rtsp] WARNING: ffmpeg binary not found; RTSP streaming disabled.")
            return

        if encoder_pref == "nvenc":
            self._encoder = "h264_nvenc" if _probe_nvenc() else "libx264"
        elif encoder_pref == "libx264":
            self._encoder = "libx264"
        else:
            self._encoder = "h264_nvenc" if _probe_nvenc() else "libx264"

        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            name="rtsp-writer",
            daemon=True,
        )
        self._writer_thread.start()
        print(f"[rtsp] Selected H.264 encoder: {self._encoder} -> {self._rtsp_url}")

    @property
    def encoder_name(self) -> str:
        return self._encoder

    def _build_cmd(self) -> list[str]:
        base = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-fflags",
            "nobuffer",
            "-use_wallclock_as_timestamps",
            "1",
            "-f",
            "rawvideo",
            "-framerate",
            "1000",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self._w}x{self._h}",
            "-i",
            "pipe:0",
        ]
        if self._encoder == "h264_nvenc":
            codec = [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p1",
                "-tune",
                "ull",
                "-zerolatency",
                "1",
                "-rc-lookahead",
                "0",
                "-rc",
                "vbr",
                "-cq",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-bf",
                "0",
                "-g",
                "15",
            ]
        else:
            codec = [
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-bf",
                "0",
                "-g",
                "15",
            ]
        return base + codec + [
            "-fps_mode",
            "passthrough",
            "-flush_packets",
            "1",
            "-f",
            "rtsp",
            "-rtsp_transport",
            self._rtsp_transport,
            self._rtsp_url,
        ]

    def _drain_stderr(self, proc: subprocess.Popen[bytes]) -> None:
        pipe = proc.stderr
        if pipe is None:
            return
        try:
            for raw_line in iter(pipe.readline, b""):
                text = raw_line.decode("utf-8", errors="replace").strip()
                if text:
                    print(f"[rtsp:ffmpeg] {text}")
        except Exception:
            pass

    def _close_proc(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def _ensure_started(self) -> bool:
        if self._encoder == "none":
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True
        self._close_proc()
        try:
            self._proc = subprocess.Popen(
                self._build_cmd(),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(self._proc,),
                name="rtsp-stderr",
                daemon=True,
            )
            self._stderr_thread.start()
            return True
        except Exception as exc:
            print(f"[rtsp] Failed to start ffmpeg: {exc}")
            self._proc = None
            return False

    def _writer_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                frame = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if frame is None:
                break
            if not self._ensure_started() or self._proc is None or self._proc.stdin is None:
                continue
            try:
                buf = np.ascontiguousarray(frame)
                self._proc.stdin.write(memoryview(buf))
            except Exception:
                # Recreate pipe cleanly on next frame if MediaMTX restarted
                self._close_proc()

    def push_frame(self, frame_bgr: np.ndarray) -> None:
        """Queue one annotated frame for non-blocking RTSP publishing."""
        if self._encoder == "none" or self._stop_event.is_set():
            return
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(frame_bgr)
        except queue.Full:
            pass

    def close(self) -> None:
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=2.0)
        self._close_proc()
