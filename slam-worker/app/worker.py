"""Main polling worker consuming 5s clean chunks, running C++ ORB-SLAM3 / ORB VO + Sim(3)."""

import json
from pathlib import Path
import signal
import time
from typing import Any

import cv2
import httpx

from .alignment import (
    LockedTransform,
    SubmapStitchState,
    _is_valid_gps,
    align_and_score_trajectory,
    latlon_to_enu,
)
from .camera_model import CameraModel, load_camera_model
from .config import SlamWorkerConfig, load_config
from .orb_vo import OrbVoTracker, PersistentOrbSlam3Session


def load_sidecar(sidecar_path: Path) -> list[dict[str, Any]]:
    """Read ordered JSONL sidecar rows matching chunk frames."""
    rows: list[dict[str, Any]] = []
    for line in sidecar_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if raw:
            rows.append(json.loads(raw))
    return rows


def process_chunk(
    video_path: Path,
    sidecar_path: Path,
    tracker: OrbVoTracker | None,
    session_history: list[dict[str, Any]],
    frame_stride: int = 1,
    orbslam3_session: PersistentOrbSlam3Session | None = None,
    default_origin_lat: float = 41.0255,
    default_origin_lon: float = 28.8895,
    default_origin_alt_m: float = 10.0,
    session_origin: tuple[float, float, float] | None = None,
    gps_cutoff_ts_ns: int | None = None,
    return_full_trajectory: bool = False,
    locked_transform: LockedTransform | None = None,
    out_transform: list[LockedTransform] | None = None,
    stitch_state: SubmapStitchState | None = None,
    min_ts_ns: int | None = None,
) -> tuple[list[dict[str, Any]], float | None, float | None]:
    """
    Process one (mp4, jsonl) chunk pair, align cumulative trajectory via Sim(3),
    and return (poses, ate_rmse_m, rpe_rmse_m).
    """
    sidecar_rows = load_sidecar(sidecar_path)
    if not sidecar_rows:
        return [], None, None

    chunk_obs: list[dict[str, Any]] = []

    if orbslam3_session is not None:
        meta_by_ts = {int(r["capture_ts_ns"]): r for r in sidecar_rows}
        raw_poses = orbslam3_session.track_chunk(video_path, sidecar_path, frame_stride=frame_stride)
        for ts_ns, sx, sy, sz, state in raw_poses:
            meta = meta_by_ts.get(ts_ns)
            if not meta:
                continue
            chunk_obs.append(
                {
                    "capture_ts_ns": ts_ns,
                    "slam_x": sx,
                    "slam_y": sy,
                    "slam_z": sz,
                    "gps_lat": float(meta["lat"]),
                    "gps_lon": float(meta["lon"]),
                    "gps_alt_m": float(meta.get("baro_alt_m", 0.0)),
                    "tracking_state": state,
                }
            )
    else:
        assert tracker is not None
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return [], None, None
        try:
            idx = 0
            while idx < len(sidecar_rows):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if idx % frame_stride != 0 and idx != len(sidecar_rows) - 1:
                    idx += 1
                    continue
                meta = sidecar_rows[idx]
                sx, sy, sz, state = tracker.step(frame)
                chunk_obs.append(
                    {
                        "capture_ts_ns": int(meta["capture_ts_ns"]),
                        "slam_x": sx,
                        "slam_y": sy,
                        "slam_z": sz,
                        "gps_lat": float(meta["lat"]),
                        "gps_lon": float(meta["lon"]),
                        "gps_alt_m": float(meta.get("baro_alt_m", 0.0)),
                        "tracking_state": state,
                    }
                )
                idx += 1
        finally:
            cap.release()

    if min_ts_ns is not None:
        chunk_obs = [o for o in chunk_obs if int(o["capture_ts_ns"]) >= int(min_ts_ns)]

    if not chunk_obs:
        return [], None, None

    session_history.extend(chunk_obs)
    if len(session_history) > 2000:
        del session_history[:-2000]

    # When transform is locked and we only need incremental poses, align ONLY chunk_obs using the
    # persistent SubmapStitchState so Atlas stitching stays O(len(chunk_obs)) and survives rollover.
    if locked_transform is not None and not return_full_trajectory:
        return align_and_score_trajectory(
            chunk_obs,
            default_origin_lat=default_origin_lat,
            default_origin_lon=default_origin_lon,
            default_origin_alt_m=default_origin_alt_m,
            origin=session_origin,
            gps_cutoff_ts_ns=gps_cutoff_ts_ns,
            locked_transform=locked_transform,
            out_transform=out_transform,
            stitch_state=stitch_state,
        )

    fresh_stitch = SubmapStitchState()
    aligned_all, ate_rmse, rpe_rmse = align_and_score_trajectory(
        session_history,
        default_origin_lat=default_origin_lat,
        default_origin_lon=default_origin_lon,
        default_origin_alt_m=default_origin_alt_m,
        origin=session_origin,
        gps_cutoff_ts_ns=gps_cutoff_ts_ns,
        locked_transform=locked_transform,
        out_transform=out_transform,
        stitch_state=fresh_stitch,
    )
    if stitch_state is not None:
        stitch_state.last_ok_enu = fresh_stitch.last_ok_enu
        stitch_state.submap_offset = fresh_stitch.submap_offset
        stitch_state.saw_gap = fresh_stitch.saw_gap
        stitch_state.saw_init_in_gap = fresh_stitch.saw_init_in_gap
    if return_full_trajectory:
        return aligned_all, ate_rmse, rpe_rmse
    chunk_aligned = aligned_all[-len(chunk_obs) :]
    return chunk_aligned, ate_rmse, rpe_rmse


def _chunk_fingerprint(video_path: Path) -> str:
    st = video_path.stat()
    return f"{int(st.st_mtime_ns)}:{st.st_size}"


class StateStore:
    """Persists chunk fingerprints so overwritten chunk_00000.mp4 files on new runs are reprocessed."""

    def __init__(self, state_file: Path) -> None:
        self._path = state_file
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fingerprints: dict[str, str] = {}
        if self._path.is_file():
            try:
                data = json.loads(self._path.read_text(encoding="utf-8"))
                raw_fp = data.get("fingerprints")
                if isinstance(raw_fp, dict):
                    self._fingerprints = {str(k): str(v) for k, v in raw_fp.items()}
                else:
                    # Backwards compatible migration from legacy list format
                    for key in data.get("processed", []):
                        self._fingerprints[str(key)] = "legacy"
            except Exception:
                self._fingerprints = {}

    def is_done(self, session_id: str, seq_name: str, video_path: Path | None = None) -> bool:
        key = f"{session_id}:{seq_name}"
        saved = self._fingerprints.get(key)
        if not saved:
            return False
        if video_path is not None and video_path.is_file():
            return saved == _chunk_fingerprint(video_path)
        return True

    def mark_done(self, session_id: str, seq_name: str, video_path: Path | None = None) -> None:
        key = f"{session_id}:{seq_name}"
        fp = _chunk_fingerprint(video_path) if (video_path and video_path.is_file()) else "done"
        self._fingerprints[key] = fp
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"fingerprints": self._fingerprints}, indent=2), encoding="utf-8")
        tmp.replace(self._path)


def _peek_first_ts_ns(sidecar_path: Path) -> int | None:
    """Return the first valid capture_ts_ns in a JSONL sidecar, or None."""
    try:
        with sidecar_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                val = json.loads(raw).get("capture_ts_ns")
                if val is not None:
                    return int(val)
    except Exception:
        return None
    return None


def _peek_last_ts_ns(sidecar_path: Path) -> int | None:
    """Return the last valid capture_ts_ns in a JSONL sidecar, or None."""
    last_val: int | None = None
    try:
        with sidecar_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                val = json.loads(raw).get("capture_ts_ns")
                if val is not None:
                    last_val = int(val)
    except Exception:
        return None
    return last_val


def _fetch_slam_origin(
    client: httpx.Client,
    gcs_http_url: str,
    session_id: str,
    headers: dict[str, str],
) -> dict[str, Any] | None:
    """Query GCS /api/sessions/{session_id}/slam-origin for manual airborne resets."""
    try:
        resp = client.get(
            f"{gcs_http_url}/api/sessions/{session_id}/slam-origin",
            headers=headers,
            timeout=2.0,
        )
        if resp.status_code == 200:
            raw = resp.json().get("slam_origin")
            if isinstance(raw, dict) and raw.get("reset_ts_ns"):
                return raw
    except Exception:
        pass
    return None


def _fetch_active_session(
    client: httpx.Client, gcs_http_url: str, headers: dict[str, str]
) -> str | None:
    """Query GCS /api/health for the active flight session ID (fail open to None)."""
    try:
        resp = client.get(f"{gcs_http_url}/api/health", headers=headers, timeout=2.0)
        if resp.status_code == 200:
            raw = resp.json().get("active_session")
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    except Exception:
        pass
    return None


def discover_pending_chunks(
    chunks_root: Path,
    state: StateStore,
    active_session: str | None = None,
) -> list[tuple[str, str, Path, Path]]:
    """
    Return pending (session_id, seq_str, video_mp4, sidecar_jsonl).

    When active_session is specified and its directory exists, ONLY scan that session so
    ancient dead session folders (e.g. demo-01) never starve live flights.
    """
    if not chunks_root.is_dir():
        return []

    if active_session and (chunks_root / active_session).is_dir():
        sessions = [chunks_root / active_session]
    else:
        sessions = sorted(
            (p for p in chunks_root.iterdir() if p.is_dir()),
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
    pending: list[tuple[str, str, Path, Path]] = []
    for session_dir in sessions:
        session_id = session_dir.name
        for sidecar in sorted(session_dir.glob("chunk_*.jsonl")):
            if sidecar.name.endswith(".tmp.jsonl"):
                continue
            seq_str = sidecar.stem.replace("chunk_", "")
            video = session_dir / f"chunk_{seq_str}.mp4"
            if not video.is_file() or state.is_done(session_id, seq_str, video):
                continue
            pending.append((session_id, seq_str, video, sidecar))
    return pending


def run_worker() -> None:
    cfg: SlamWorkerConfig = load_config()
    cam: CameraModel = load_camera_model(cfg.camera_config)
    chunks_root = cfg.data_dir / "chunks"
    state = StateStore(cfg.data_dir / "sqlite" / "slam_worker_state.json")

    use_cpp = (
        cfg.slam_engine == "orbslam3"
        and cfg.orbslam3_bin.is_file()
        and cfg.orbslam3_vocab.is_file()
    )
    if cfg.slam_engine == "orbslam3" and not use_cpp:
        print(
            "[slam-worker] WARNING: ORB-SLAM3 binary or ORBvoc.txt not found; falling back to orb_vo."
        )

    active_engine = "orbslam3" if use_cpp else "orb_vo"
    print(
        f"[slam-worker] Started engine={active_engine} gcs={cfg.gcs_http_url} "
        f"chunks={chunks_root} stride={cfg.frame_stride} auto_purge={cfg.auto_purge_chunks}"
    )

    vo_trackers: dict[str, OrbVoTracker] = {}
    cpp_sessions: dict[str, PersistentOrbSlam3Session] = {}
    histories: dict[str, list[dict[str, Any]]] = {}
    session_origins: dict[str, tuple[float, float, float]] = {}
    last_ts_by_session: dict[str, int] = {}
    locked_transforms: dict[str, tuple[int | None, LockedTransform]] = {}
    stitch_states: dict[str, SubmapStitchState] = {}
    chunks_since_resync: dict[str, int] = {}
    cached_active_session: str | None = None
    active_session_fetched_at = 0.0
    cached_cutoff: dict[str, tuple[float, int | None]] = {}
    cached_slam_origin: dict[str, tuple[float, dict[str, Any] | None]] = {}
    applied_slam_resets: dict[str, int] = {}
    force_replace_next: set[str] = set()
    running = True

    def _handle_stop(_signum, _frame) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    headers = {"Authorization": f"Bearer {cfg.worker_auth_token}"} if cfg.worker_auth_token else {}

    try:
        with httpx.Client(timeout=15.0) as client:
            while running:
                now_mono = time.monotonic()
                if (now_mono - active_session_fetched_at) >= 1.0:
                    cached_active_session = _fetch_active_session(client, cfg.gcs_http_url, headers)
                    active_session_fetched_at = now_mono
                pending = discover_pending_chunks(
                    chunks_root, state, active_session=cached_active_session
                )
                if not pending:
                    time.sleep(cfg.poll_interval_s)
                    continue

                for session_id, seq_str, video_path, sidecar_path in pending:
                    if not running:
                        break
                    # Reset trajectory/map if chunk_00000 was freshly overwritten on the same session ID
                    if seq_str == "00000" and (session_id in histories or session_id in cpp_sessions or session_id in vo_trackers):
                        histories[session_id] = []
                        session_origins.pop(session_id, None)
                        last_ts_by_session.pop(session_id, None)
                        locked_transforms.pop(session_id, None)
                        stitch_states.pop(session_id, None)
                        chunks_since_resync.pop(session_id, None)
                        cached_cutoff.pop(session_id, None)
                        if session_id in cpp_sessions:
                            cpp_sessions.pop(session_id).close()
                        vo_trackers.pop(session_id, None)

                    # Poll manual airborne ORB-SLAM3 origin reset from GCS (cached 1.0s)
                    now_mono = time.monotonic()
                    prev_origin = cached_slam_origin.get(session_id)
                    if prev_origin is not None and (now_mono - prev_origin[0]) < 1.0:
                        slam_origin_override = prev_origin[1]
                    else:
                        slam_origin_override = _fetch_slam_origin(client, cfg.gcs_http_url, session_id, headers)
                        cached_slam_origin[session_id] = (now_mono, slam_origin_override)

                    if slam_origin_override is not None:
                        reset_ts = int(slam_origin_override["reset_ts_ns"])
                        if applied_slam_resets.get(session_id) != reset_ts:
                            print(
                                f"[slam-worker] Applying manual SLAM origin reset for {session_id}: "
                                f"ts={reset_ts} lat={slam_origin_override['lat']} lon={slam_origin_override['lon']} "
                                f"alt={slam_origin_override.get('alt_m', 0.0)}m"
                            )
                            histories[session_id] = []
                            locked_transforms.pop(session_id, None)
                            stitch_states.pop(session_id, None)
                            chunks_since_resync.pop(session_id, None)
                            cached_cutoff.pop(session_id, None)
                            if session_id in cpp_sessions:
                                cpp_sessions.pop(session_id).close()
                            vo_trackers.pop(session_id, None)
                            session_origins[session_id] = (
                                float(slam_origin_override["lat"]),
                                float(slam_origin_override["lon"]),
                                float(slam_origin_override.get("alt_m") or cfg.default_origin_alt_m),
                            )
                            applied_slam_resets[session_id] = reset_ts
                            last_ts_by_session[session_id] = reset_ts
                            force_replace_next.add(session_id)

                    active_reset_ts = applied_slam_resets.get(session_id)
                    if active_reset_ts is not None:
                        last_chunk_ts = _peek_last_ts_ns(sidecar_path)
                        if last_chunk_ts is not None and last_chunk_ts < active_reset_ts:
                            print(
                                f"[slam-worker] Skipped pre-reset chunk {session_id}/chunk_{seq_str} "
                                f"(last_ts={last_chunk_ts} < reset_ts={active_reset_ts})"
                            )
                            state.mark_done(session_id, seq_str, video_path)
                            break

                    # Skip leftover out-of-order chunks from older runs so they never poison ORB-SLAM3
                    first_ts = _peek_first_ts_ns(sidecar_path)
                    prev_max_ts = last_ts_by_session.get(session_id)
                    if (
                        seq_str != "00000"
                        and first_ts is not None
                        and prev_max_ts is not None
                        and first_ts < prev_max_ts
                    ):
                        print(
                            f"[slam-worker] Skipped stale out-of-order chunk "
                            f"{session_id}/chunk_{seq_str} (ts={first_ts} < {prev_max_ts})"
                        )
                        state.mark_done(session_id, seq_str, video_path)
                        break

                    history = histories.setdefault(session_id, [])

                    # Fetch active simulated GPS cutoff timestamp (cached 1.0s during burst catch-up)
                    now_mono = time.monotonic()
                    prev_c = cached_cutoff.get(session_id)
                    if prev_c is not None and (now_mono - prev_c[0]) < 1.0:
                        gps_cutoff_ts_ns = prev_c[1]
                    else:
                        gps_cutoff_ts_ns = None
                        try:
                            cutoff_resp = client.get(
                                f"{cfg.gcs_http_url}/api/sessions/{session_id}/gps-cutoff",
                                headers=headers,
                                timeout=3.0,
                            )
                            if cutoff_resp.status_code == 200:
                                raw_cutoff = cutoff_resp.json().get("gps_cutoff_ts_ns")
                                if isinstance(raw_cutoff, int) and raw_cutoff > 0:
                                    gps_cutoff_ts_ns = raw_cutoff
                        except Exception:
                            gps_cutoff_ts_ns = None
                        cached_cutoff[session_id] = (now_mono, gps_cutoff_ts_ns)

                    cpp_sess: PersistentOrbSlam3Session | None = None
                    vo_tracker: OrbVoTracker | None = None
                    if use_cpp:
                        if session_id not in cpp_sessions:
                            # Keep at most one active C++ ORB-SLAM3 subprocess inside the 2 GiB cap
                            for other_id in list(cpp_sessions.keys()):
                                print(f"[slam-worker] Closing inactive ORB-SLAM3 session={other_id}")
                                cpp_sessions.pop(other_id).close()
                            print(f"[slam-worker] Initializing C++ ORB-SLAM3 for session={session_id}...")
                            cpp_sessions[session_id] = PersistentOrbSlam3Session(
                                vocab_path=cfg.orbslam3_vocab,
                                camera_yaml=cfg.camera_config,
                                bin_path=cfg.orbslam3_bin,
                            )
                        cpp_sess = cpp_sessions[session_id]
                    else:
                        vo_tracker = vo_trackers.setdefault(session_id, OrbVoTracker(cam))

                    saved_lock = locked_transforms.get(session_id)
                    if saved_lock and saved_lock[0] == gps_cutoff_ts_ns:
                        active_locked: LockedTransform | None = saved_lock[1]
                    else:
                        locked_transforms.pop(session_id, None)
                        stitch_states.pop(session_id, None)
                        active_locked = None

                    # If real GPS starts moving >= 1.5 m while unlocked (no cutoff), upgrade static -> Sim(3)
                    if gps_cutoff_ts_ns is None and active_locked is not None and active_locked.mode == "static":
                        valid_pts = [
                            (float(o["gps_lat"]), float(o["gps_lon"]))
                            for o in history
                            if _is_valid_gps(float(o["gps_lat"]), float(o["gps_lon"]))
                        ]
                        if len(valid_pts) >= 3:
                            rl, rn = valid_pts[0]
                            span_m = max(
                                float(abs(latlon_to_enu(la, lo, 0.0, rl, rn, 0.0)[0]))
                                + float(abs(latlon_to_enu(la, lo, 0.0, rl, rn, 0.0)[1]))
                                for la, lo in valid_pts[-30:]
                            )
                            if span_m >= 1.5:
                                locked_transforms.pop(session_id, None)
                                stitch_states.pop(session_id, None)
                                active_locked = None

                    stitch_st = stitch_states.setdefault(session_id, SubmapStitchState())
                    need_full_replace = (
                        seq_str == "00000"
                        or session_id in force_replace_next
                        or (
                            active_locked is None
                            and chunks_since_resync.get(session_id, 0) >= 10
                        )
                    )
                    newly_locked: list[LockedTransform] = []
                    t0 = time.perf_counter()
                    try:
                        # Always check for newly captured lock on every chunk
                        poses, ate_rmse, rpe_rmse = process_chunk(
                            video_path=video_path,
                            sidecar_path=sidecar_path,
                            tracker=vo_tracker,
                            session_history=history,
                            frame_stride=cfg.frame_stride,
                            orbslam3_session=cpp_sess,
                            default_origin_lat=cfg.default_origin_lat,
                            default_origin_lon=cfg.default_origin_lon,
                            default_origin_alt_m=cfg.default_origin_alt_m,
                            session_origin=session_origins.get(session_id),
                            gps_cutoff_ts_ns=gps_cutoff_ts_ns,
                            return_full_trajectory=need_full_replace,
                            locked_transform=active_locked,
                            out_transform=newly_locked,
                            stitch_state=stitch_st,
                            min_ts_ns=active_reset_ts,
                        )
                        if active_locked is None and newly_locked:
                            locked_transforms[session_id] = (gps_cutoff_ts_ns, newly_locked[0])
                        if session_id not in session_origins:
                            for obs in history:
                                if (
                                    gps_cutoff_ts_ns is not None
                                    and int(obs["capture_ts_ns"]) > gps_cutoff_ts_ns
                                ):
                                    continue
                                lat_v = float(obs["gps_lat"])
                                lon_v = float(obs["gps_lon"])
                                if _is_valid_gps(lat_v, lon_v):
                                    alt_v = float(obs.get("gps_alt_m") or cfg.default_origin_alt_m)
                                    session_origins[session_id] = (lat_v, lon_v, alt_v)
                                    break
                    except Exception as exc:
                        print(f"[slam-worker] SLAM error on {session_id}/{seq_str}: {exc}")
                        if session_id in cpp_sessions:
                            cpp_sessions.pop(session_id).close()
                        time.sleep(cfg.poll_interval_s)
                        break

                    dt = time.perf_counter() - t0
                    if not poses:
                        print(f"[slam-worker] Skipped empty/unreadable chunk {session_id}/{seq_str}")
                        state.mark_done(session_id, seq_str, video_path)
                        break

                    if history:
                        last_ts_by_session[session_id] = max(
                            int(obs["capture_ts_ns"]) for obs in history
                        )

                    url = f"{cfg.gcs_http_url}/api/sessions/{session_id}/slam-poses"
                    try:
                        resp = client.post(
                            url,
                            json={"poses": poses, "replace": need_full_replace},
                            headers=headers,
                        )
                        if resp.status_code == 200:
                            state.mark_done(session_id, seq_str, video_path)
                            force_replace_next.discard(session_id)
                            if need_full_replace:
                                chunks_since_resync[session_id] = 0
                            else:
                                chunks_since_resync[session_id] = (
                                    chunks_since_resync.get(session_id, 0) + 1
                                )
                            ok_cnt = sum(1 for p in poses if p["tracking_state"] == "OK")
                            mode_tag = "FULL" if need_full_replace else "INC"
                            print(
                                f"[slam-worker] ({active_engine}/{mode_tag}) {session_id}/chunk_{seq_str}: "
                                f"{len(poses)} poses ({ok_cnt} OK) ATE={ate_rmse}m RPE={rpe_rmse}m in {dt:.2f}s"
                            )
                            if cfg.auto_purge_chunks:
                                video_path.unlink(missing_ok=True)
                                sidecar_path.unlink(missing_ok=True)
                            # Re-check so newer sessions jump to the front immediately
                            break
                        print(
                            f"[slam-worker] GCS HTTP {resp.status_code} on {session_id}/chunk_{seq_str}: "
                            f"{resp.text[:160]}"
                        )
                        time.sleep(cfg.poll_interval_s)
                        break
                    except Exception as exc:
                        print(f"[slam-worker] Failed posting poses to {url}: {exc}")
                        time.sleep(cfg.poll_interval_s)
                        break
    finally:
        for sess in cpp_sessions.values():
            sess.close()


if __name__ == "__main__":
    run_worker()
