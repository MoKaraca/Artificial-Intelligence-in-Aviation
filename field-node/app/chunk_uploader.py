"""5-second clean H.264 chunk writer + JSONL sidecar spooler + async TCP uploader."""

import json
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time
from typing import Any

import cv2
import httpx
import numpy as np


class ChunkSpooler:
    """Batches clean (unannotated) frames + capture_ts_ns sidecars into 5s chunk pairs."""

    def __init__(
        self,
        spool_dir: Path,
        session_id: str,
        fps: int,
        width: int,
        height: int,
        chunk_duration_s: float = 1.5,
        max_queued_chunks: int = 5,
    ) -> None:
        self._dir = spool_dir / session_id
        self._dir.mkdir(parents=True, exist_ok=True)
        self._fps = max(1, fps)
        self._w = width
        self._h = height
        self._chunk_duration_s = max(0.2, float(chunk_duration_s))
        self._frames_per_chunk = max(5, int(round(self._fps * self._chunk_duration_s)))
        self._max_queued_chunks = max(0, int(max_queued_chunks))
        self._use_ffmpeg = bool(shutil.which("ffmpeg"))

        self._chunk_seq = 0
        self._frame_in_chunk = 0
        self._chunk_start_mono = time.monotonic()
        self._ffmpeg_proc: subprocess.Popen[bytes] | None = None
        self._writer: cv2.VideoWriter | None = None
        self._sidecar_lines: list[str] = []
        self._tmp_video_path: Path | None = None

    def _open_new_chunk(self) -> None:
        self._tmp_video_path = self._dir / f"chunk_{self._chunk_seq:05d}.tmp.mp4"
        self._ffmpeg_proc = None
        self._writer = None
        if self._use_ffmpeg:
            try:
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-s",
                    f"{self._w}x{self._h}",
                    "-r",
                    str(self._fps),
                    "-i",
                    "pipe:0",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "26",
                    "-maxrate",
                    "900k",
                    "-bufsize",
                    "900k",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(self._tmp_video_path),
                ]
                self._ffmpeg_proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                self._ffmpeg_proc = None

        if self._ffmpeg_proc is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(
                str(self._tmp_video_path),
                fourcc,
                float(self._fps),
                (self._w, self._h),
            )
        self._sidecar_lines = []
        self._frame_in_chunk = 0
        self._chunk_start_mono = time.monotonic()

    def _close_active_encoder(self) -> None:
        if self._ffmpeg_proc is not None:
            proc = self._ffmpeg_proc
            self._ffmpeg_proc = None
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=2)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def _prune_backlog(self) -> None:
        if self._max_queued_chunks <= 0:
            return
        ready = self.flush_ready_pairs()
        excess = len(ready) - self._max_queued_chunks
        if excess > 0:
            for video_path, sidecar_path, _ in ready[:excess]:
                video_path.unlink(missing_ok=True)
                sidecar_path.unlink(missing_ok=True)

    def _finalize_current_chunk(self) -> tuple[Path, Path, int] | None:
        if (self._ffmpeg_proc is None and self._writer is None) or self._tmp_video_path is None:
            return None
        self._close_active_encoder()

        seq = self._chunk_seq
        final_video = self._dir / f"chunk_{seq:05d}.mp4"
        final_sidecar = self._dir / f"chunk_{seq:05d}.jsonl"
        tmp_sidecar = self._dir / f"chunk_{seq:05d}.tmp.jsonl"

        tmp_sidecar.write_text("\n".join(self._sidecar_lines) + "\n", encoding="utf-8")
        if self._tmp_video_path.exists():
            self._tmp_video_path.replace(final_video)
        tmp_sidecar.replace(final_sidecar)

        self._chunk_seq += 1
        self._frame_in_chunk = 0
        self._sidecar_lines = []
        self._tmp_video_path = None
        self._prune_backlog()
        return final_video, final_sidecar, seq

    def add_frame(
        self,
        clean_frame_bgr: np.ndarray,
        frame_idx: int,
        capture_ts_ns: int,
        telemetry: dict[str, Any],
    ) -> tuple[Path, Path, int] | None:
        """Append clean frame + JSONL entry; returns finalized (mp4, jsonl, seq) every chunk window."""
        if self._ffmpeg_proc is None and self._writer is None:
            self._open_new_chunk()

        frame_to_write = clean_frame_bgr
        if frame_to_write.shape[1] != self._w or frame_to_write.shape[0] != self._h:
            frame_to_write = cv2.resize(
                frame_to_write, (self._w, self._h), interpolation=cv2.INTER_AREA
            )

        if self._ffmpeg_proc is not None and self._ffmpeg_proc.stdin is not None:
            try:
                buf = np.ascontiguousarray(frame_to_write)
                self._ffmpeg_proc.stdin.write(memoryview(buf))
            except Exception:
                self._close_active_encoder()
        elif self._writer is not None:
            self._writer.write(frame_to_write)

        self._sidecar_lines.append(
            json.dumps(
                {
                    "frame_idx": frame_idx,
                    "capture_ts_ns": capture_ts_ns,
                    "lat": round(float(telemetry.get("lat", 0.0)), 7),
                    "lon": round(float(telemetry.get("lon", 0.0)), 7),
                    "baro_alt_m": round(float(telemetry.get("baro_alt_m", 0.0)), 3),
                }
            )
        )
        self._frame_in_chunk += 1

        if self._frame_in_chunk >= self._frames_per_chunk or (
            self._frame_in_chunk >= 10
            and (time.monotonic() - self._chunk_start_mono) >= self._chunk_duration_s
        ):
            return self._finalize_current_chunk()
        return None

    def flush_ready_pairs(self) -> list[tuple[Path, Path, int]]:
        """List completed (mp4, jsonl, chunk_seq) pairs awaiting upload."""
        pairs: list[tuple[Path, Path, int]] = []
        for sidecar in sorted(self._dir.glob("chunk_*.jsonl")):
            if sidecar.name.endswith(".tmp.jsonl"):
                continue
            seq_str = sidecar.stem.replace("chunk_", "")
            if not seq_str.isdigit():
                continue
            video = self._dir / f"chunk_{seq_str}.mp4"
            if video.is_file():
                pairs.append((video, sidecar, int(seq_str)))
        return pairs

    def close(self) -> None:
        self._close_active_encoder()


class AsyncChunkSpooler:
    """Thread-backed non-blocking wrapper around ChunkSpooler so MP4 encoding never stalls inference."""

    def __init__(
        self,
        spool_dir: Path,
        session_id: str,
        fps: int,
        width: int,
        height: int,
        chunk_duration_s: float = 1.5,
        queue_size: int = 30,
        max_queued_chunks: int = 5,
    ) -> None:
        self._inner = ChunkSpooler(
            spool_dir=spool_dir,
            session_id=session_id,
            fps=fps,
            width=width,
            height=height,
            chunk_duration_s=chunk_duration_s,
            max_queued_chunks=max_queued_chunks,
        )
        self._queue: queue.Queue[tuple[np.ndarray, int, int, dict[str, Any]] | None] = queue.Queue(
            maxsize=max(2, int(queue_size))
        )
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._dropped = 0
        self._thread = threading.Thread(
            target=self._writer_loop,
            name="chunk-spooler",
            daemon=True,
        )
        self._thread.start()

    def _writer_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            frame_bgr, frame_idx, capture_ts_ns, telem = item
            try:
                with self._lock:
                    self._inner.add_frame(frame_bgr, frame_idx, capture_ts_ns, telem)
            except Exception as exc:
                print(f"[chunk_spooler] Async write error on frame {frame_idx}: {exc}")

    def add_frame(
        self,
        clean_frame_bgr: np.ndarray,
        frame_idx: int,
        capture_ts_ns: int,
        telemetry: dict[str, Any],
    ) -> None:
        """Queue clean frame + telemetry without blocking the inference loop."""
        if self._stop_event.is_set():
            return
        payload = (clean_frame_bgr, frame_idx, capture_ts_ns, dict(telemetry))
        if self._queue.full():
            try:
                self._queue.get_nowait()
                self._dropped += 1
                if self._dropped == 1 or self._dropped % 30 == 0:
                    print(f"[chunk_spooler] Queue full; dropped {self._dropped} clean frames.")
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(payload)
        except queue.Full:
            pass

    def flush_ready_pairs(self) -> list[tuple[Path, Path, int]]:
        """List completed (mp4, jsonl, chunk_seq) pairs awaiting upload."""
        with self._lock:
            return self._inner.flush_ready_pairs()

    def close(self) -> None:
        if self._stop_event.is_set():
            return
        self._stop_event.set()
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        with self._lock:
            self._inner.close()


async def upload_ready_chunks(
    spooler: ChunkSpooler,
    client: httpx.AsyncClient,
    gcs_http_url: str,
    session_id: str,
    token: str,
) -> int:
    """Upload all completed chunk pairs over TCP/HTTP and purge local files on HTTP 200."""
    uploaded = 0
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    url = f"{gcs_http_url.rstrip('/')}/api/sessions/{session_id}/chunks"

    for video_path, sidecar_path, seq in spooler.flush_ready_pairs():
        try:
            with video_path.open("rb") as vf, sidecar_path.open("rb") as sf:
                resp = await client.post(
                    url,
                    data={"chunk_seq": str(seq)},
                    files={
                        "video": (video_path.name, vf, "video/mp4"),
                        "sidecar": (sidecar_path.name, sf, "application/x-ndjson"),
                    },
                    headers=headers,
                )
            if resp.status_code == 200:
                size_kb = video_path.stat().st_size / 1024.0 if video_path.is_file() else 0.0
                print(f"[chunk_uploader] Uploaded chunk {seq} ({video_path.name}, {size_kb:.0f} KB)")
                video_path.unlink(missing_ok=True)
                sidecar_path.unlink(missing_ok=True)
                uploaded += 1
            else:
                print(f"[chunk_uploader] HTTP {resp.status_code} on chunk {seq}: {resp.text[:120]}")
                break
        except Exception as exc:
            print(f"[chunk_uploader] Upload deferred for chunk {seq}: {exc}")
            break
    return uploaded
