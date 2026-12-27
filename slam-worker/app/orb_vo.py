"""Stateful monocular ORB visual odometry tracker + optional ORB-SLAM3 binary adapter."""

from pathlib import Path
import queue
import subprocess
import threading

import cv2
import numpy as np

from .camera_model import CameraModel


class OrbVoTracker:
    """
    Continuous monocular ORB + Essential-Matrix visual odometry across video chunks.

    Chains SE(3) relative poses frame-to-frame across sequential 5s chunks within one session.
    """

    def __init__(self, camera: CameraModel) -> None:
        self._base_camera = camera
        self._orb = cv2.ORB_create(nfeatures=1500)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._prev_kp = None
        self._prev_des = None
        self._rot = np.eye(3, dtype=np.float64)
        self._pos = np.zeros(3, dtype=np.float64)
        self._initialized = False

    def step(self, frame_bgr: np.ndarray) -> tuple[float, float, float, str]:
        """Process one BGR frame and return (slam_x, slam_y, slam_z, tracking_state)."""
        h, w = frame_bgr.shape[:2]
        cam = self._base_camera.scaled_to(w, h)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        kp, des = self._orb.detectAndCompute(gray, None)

        if not self._initialized:
            if kp is not None and des is not None and len(kp) >= 20:
                self._prev_kp = kp
                self._prev_des = des
                self._initialized = True
                return 0.0, 0.0, 0.0, "INIT"
            return float(self._pos[0]), float(self._pos[1]), float(self._pos[2]), "LOST"

        if kp is None or des is None or self._prev_des is None or len(kp) < 15 or len(self._prev_kp) < 15:
            return float(self._pos[0]), float(self._pos[1]), float(self._pos[2]), "LOST"

        raw_matches = self._matcher.knnMatch(self._prev_des, des, k=2)
        good_matches = []
        for pair in raw_matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        if len(good_matches) < 12:
            self._prev_kp, self._prev_des = kp, des
            return float(self._pos[0]), float(self._pos[1]), float(self._pos[2]), "LOST"

        pts1 = np.float32([self._prev_kp[m.queryIdx].pt for m in good_matches])
        pts2 = np.float32([kp[m.trainIdx].pt for m in good_matches])

        # Skip Essential Matrix estimation when scene is completely static (zero parallax)
        flow_px = float(np.median(np.linalg.norm(pts2 - pts1, axis=1)))
        self._prev_kp, self._prev_des = kp, des
        if flow_px < 0.35:
            return float(self._pos[0]), float(self._pos[1]), float(self._pos[2]), "OK"

        e_mat, mask = cv2.findEssentialMat(
            pts1,
            pts2,
            cam.K,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.5,
        )
        if e_mat is None or e_mat.shape[0] != 3:
            return float(self._pos[0]), float(self._pos[1]), float(self._pos[2]), "LOST"

        inliers, r_rel, t_rel, _ = cv2.recoverPose(e_mat, pts1, pts2, cam.K, mask=mask)
        if inliers < 10:
            return float(self._pos[0]), float(self._pos[1]), float(self._pos[2]), "LOST"

        self._pos = self._pos + (self._rot @ t_rel.reshape(3))
        self._rot = r_rel @ self._rot
        return float(self._pos[0]), float(self._pos[1]), float(self._pos[2]), "OK"


class PersistentOrbSlam3Session:
    """
    Persistent headless C++ ORB-SLAM3 subprocess per flight session.

    Loads ORBvoc.txt once on startup and streams sequential 5s MP4 chunks over stdin/stdout,
    keeping the local 3D map and DBoW2 loop-closure graph alive across the full flight.
    """

    def __init__(
        self,
        vocab_path: Path,
        camera_yaml: Path,
        bin_path: Path = Path("/opt/orbslam3/mono_stream_runner"),
        ready_timeout_s: float = 90.0,
    ) -> None:
        self._cmd = [str(bin_path), str(vocab_path), str(camera_yaml)]
        self._proc = subprocess.Popen(
            self._cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._wait_ready(ready_timeout_s)

    def _wait_ready(self, timeout_s: float) -> None:
        assert self._proc.stdout is not None
        ready_q: queue.Queue[str | None] = queue.Queue(maxsize=1)

        def _waiter() -> None:
            assert self._proc.stdout is not None
            for raw in self._proc.stdout:
                if raw.strip() == "@@READY":
                    ready_q.put("OK")
                    return
            ready_q.put(None)

        t = threading.Thread(target=_waiter, daemon=True)
        t.start()
        try:
            res = ready_q.get(timeout=timeout_s)
        except queue.Empty as exc:
            raise TimeoutError(f"ORB-SLAM3 did not emit @@READY within {timeout_s}s") from exc

        if res != "OK":
            self._proc.wait(timeout=2)
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"ORB-SLAM3 exited during init ({self._proc.returncode}): {err[-400:]}")

    def track_chunk(
        self,
        video_path: Path,
        sidecar_path: Path,
        frame_stride: int = 1,
    ) -> list[tuple[int, float, float, float, str]]:
        """Process one 5s chunk and return list of (capture_ts_ns, tx, ty, tz, state)."""
        if self._proc.poll() is not None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("ORB-SLAM3 session process is not running")

        self._proc.stdin.write(f"CHUNK {video_path} {sidecar_path} {max(1, frame_stride)}\n")
        self._proc.stdin.flush()

        poses: list[tuple[int, float, float, float, str]] = []
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError("ORB-SLAM3 stdout closed mid-chunk")
            raw = line.strip()
            if raw == "@@END_CHUNK":
                break
            if raw.startswith("@@POSE "):
                parts = raw.split()
                if len(parts) >= 6:
                    poses.append(
                        (
                            int(parts[1]),
                            float(parts[2]),
                            float(parts[3]),
                            float(parts[4]),
                            parts[5],
                        )
                    )
        return poses

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
