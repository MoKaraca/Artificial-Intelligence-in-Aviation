"""Main async entrypoint orchestrating video ingest, AI/DBSCAN, NVENC RTSP, MAVLink, and 5s chunks."""

import asyncio
from collections import deque
from collections.abc import Sequence
from dataclasses import replace
import json
import signal
import time
from typing import Any

import httpx
import websockets

from .anomaly_classifier import (
    CollisionChainAnomalyTracker,
    annotate_frame,
    classify_clusters,
    encode_snapshot_b64,
)
from .chunk_uploader import AsyncChunkSpooler, upload_ready_chunks
from .config import FieldNodeConfig, load_config, parse_cli_overrides
from .detector import create_detector
from .mavlink_bridge import BaseMavlinkBridge, create_mavlink_bridge
from .rtsp_streamer import RtspStreamer
from .video_ingest import create_video_source


def _snapshot_anomaly_config(runtime_anomaly: dict[str, Any]) -> dict[str, Any]:
    return {
        "enabled": bool(runtime_anomaly["enabled"]),
        "min_people": int(runtime_anomaly["min_people"]),
        "persist_s": float(runtime_anomaly["persist_s"]),
        "hold_s": float(runtime_anomaly["hold_s"]),
        "box_expand": float(runtime_anomaly["box_expand"]),
        "color_bgr": [int(c) for c in runtime_anomaly["color_bgr"]],
    }


def apply_anomaly_config_update(
    msg: dict[str, Any],
    runtime_anomaly: dict[str, Any],
    chain_tracker: CollisionChainAnomalyTracker | None,
) -> tuple[bool, str, dict[str, Any]]:
    """Validate and apply a live WebSocket `anomaly_config` update."""
    pending: dict[str, Any] = {}

    if "min_people" in msg and msg["min_people"] is not None:
        raw_mp = msg["min_people"]
        if isinstance(raw_mp, bool):
            return False, "min_people must be an integer between 2 and 100", _snapshot_anomaly_config(runtime_anomaly)
        try:
            mp = int(raw_mp)
            if isinstance(raw_mp, float) and raw_mp != float(mp):
                raise ValueError("non-integer float")
        except (TypeError, ValueError):
            return False, "min_people must be an integer between 2 and 100", _snapshot_anomaly_config(runtime_anomaly)
        if mp < 2 or mp > 100:
            return False, "min_people must be an integer between 2 and 100", _snapshot_anomaly_config(runtime_anomaly)
        pending["min_people"] = mp

    for key, min_val in (("persist_s", 0.0), ("hold_s", 0.0), ("box_expand", 0.5)):
        if key in msg and msg[key] is not None:
            try:
                val = float(msg[key])
            except (TypeError, ValueError):
                return False, f"{key} must be a number >= {min_val}", _snapshot_anomaly_config(runtime_anomaly)
            if val < min_val:
                return False, f"{key} must be a number >= {min_val}", _snapshot_anomaly_config(runtime_anomaly)
            pending[key] = val

    if "enabled" in msg and msg["enabled"] is not None:
        raw_en = msg["enabled"]
        if isinstance(raw_en, bool):
            pending["enabled"] = raw_en
        elif isinstance(raw_en, str) and raw_en.strip().lower() in ("true", "false", "1", "0"):
            pending["enabled"] = raw_en.strip().lower() in ("true", "1")
        else:
            return False, "enabled must be a boolean", _snapshot_anomaly_config(runtime_anomaly)

    if "color_bgr" in msg and msg["color_bgr"] is not None:
        raw_col = msg["color_bgr"]
        parts: list[Any] | None = None
        if isinstance(raw_col, (list, tuple)) and len(raw_col) == 3:
            parts = list(raw_col)
        elif isinstance(raw_col, str):
            split_parts = [p.strip() for p in raw_col.split(",")]
            if len(split_parts) == 3:
                parts = split_parts
        if parts is None:
            return False, "color_bgr must be [B, G, R] or 'B,G,R'", _snapshot_anomaly_config(runtime_anomaly)
        try:
            b, g, r = (max(0, min(255, int(p))) for p in parts)
        except (TypeError, ValueError):
            return False, "color_bgr values must be integers 0..255", _snapshot_anomaly_config(runtime_anomaly)
        pending["color_bgr"] = (b, g, r)

    runtime_anomaly.update(pending)
    if chain_tracker is not None and any(k in pending for k in ("min_people", "persist_s", "hold_s", "box_expand")):
        chain_tracker.update_config(
            min_people=pending.get("min_people"),
            persist_s=pending.get("persist_s"),
            hold_s=pending.get("hold_s"),
            box_expand=pending.get("box_expand"),
        )

    return True, "Updated anomaly config", _snapshot_anomaly_config(runtime_anomaly)


def apply_geofence_config_update(
    msg: dict[str, Any],
    mavlink: BaseMavlinkBridge,
) -> tuple[bool, str, dict[str, Any]]:
    """Validate and apply a live WebSocket `geofence_config` update."""
    kwargs: dict[str, Any] = {}

    if "radius_m" in msg and msg["radius_m"] is not None:
        try:
            rad = float(msg["radius_m"])
        except (TypeError, ValueError):
            return False, "radius_m must be a number >= 0", mavlink.get_geofence()
        if rad < 0.0:
            return False, "radius_m must be a number >= 0", mavlink.get_geofence()
        kwargs["radius_m"] = rad

    if "center_lat" in msg and msg["center_lat"] is not None:
        try:
            clat = float(msg["center_lat"])
        except (TypeError, ValueError):
            return False, "center_lat must be in [-90, 90]", mavlink.get_geofence()
        if clat < -90.0 or clat > 90.0:
            return False, "center_lat must be in [-90, 90]", mavlink.get_geofence()
        kwargs["center_lat"] = clat

    if "center_lon" in msg and msg["center_lon"] is not None:
        try:
            clon = float(msg["center_lon"])
        except (TypeError, ValueError):
            return False, "center_lon must be in [-180, 180]", mavlink.get_geofence()
        if clon < -180.0 or clon > 180.0:
            return False, "center_lon must be in [-180, 180]", mavlink.get_geofence()
        kwargs["center_lon"] = clon

    if "mode" in msg and msg["mode"] is not None:
        mode = str(msg["mode"]).strip().lower()
        if mode not in ("drone", "fixed"):
            return False, "mode must be 'drone' or 'fixed'", mavlink.get_geofence()
        kwargs["mode"] = mode

    if "max_altitude_m" in msg and msg["max_altitude_m"] is not None:
        try:
            max_alt = float(msg["max_altitude_m"])
        except (TypeError, ValueError):
            return False, "max_altitude_m must be in (0, 500]", mavlink.get_geofence()
        if max_alt <= 0.0 or max_alt > 500.0:
            return False, "max_altitude_m must be in (0, 500]", mavlink.get_geofence()
        kwargs["max_altitude_m"] = max_alt

    snapshot = mavlink.update_geofence(**kwargs)
    return True, "Updated geofence config", snapshot


async def run_field_node(cli_overrides: dict[str, Any] | None = None) -> None:
    cfg: FieldNodeConfig = load_config()
    if cli_overrides:
        cfg = replace(cfg, **cli_overrides)
    print(f"[field-node] Starting worker={cfg.worker_id} session={cfg.session_id}")
    print(f"[field-node] GCS={cfg.gcs_http_url}  RTSP={cfg.mediamtx_rtsp_url}")
    print(
        f"[field-node] Slicing={'enabled' if cfg.use_slicing else 'disabled'} "
        f"full_frame={cfg.include_full_frame} slice={cfg.slice_size} overlap={cfg.slice_overlap} "
        f"detect_interval={cfg.detect_interval} conf_floor={cfg.yolo_conf_floor} "
        f"target_classes={cfg.target_classes or 'all'} class_thrs={cfg.class_conf_thresholds} "
        f"show_track_ids={cfg.show_track_ids} show_conf={cfg.show_conf} "
        f"draw_trails={cfg.draw_track_trails} debug_seams={cfg.debug_slice_overlay}"
    )
    is_recorded_file = cfg.video_source.lower() != "synthetic" and "://" not in cfg.video_source
    use_video_clock = (cfg.anomaly_time_source == "video") or (
        cfg.anomaly_time_source == "auto" and is_recorded_file
    )
    runtime_anomaly: dict[str, Any] = {
        "enabled": bool(cfg.anomaly_detection_enabled),
        "min_people": int(cfg.anomaly_min_people),
        "persist_s": float(cfg.anomaly_persist_s),
        "hold_s": float(cfg.anomaly_hold_s),
        "box_expand": float(cfg.anomaly_box_expand),
        "color_bgr": tuple(int(c) for c in cfg.anomaly_color_bgr),
    }
    chain_tracker = (
        CollisionChainAnomalyTracker(
            min_people=cfg.anomaly_min_people,
            persist_s=cfg.anomaly_persist_s,
            grace_s=cfg.anomaly_grace_s,
            box_expand=cfg.anomaly_box_expand,
            hold_s=cfg.anomaly_hold_s,
        )
        if cfg.anomaly_mode == "chain"
        else None
    )
    anomaly_summary = (
        f"enabled (mode={cfg.anomaly_mode}, min_people={cfg.anomaly_min_people}, "
        f"persist={cfg.anomaly_persist_s:.1f}s, grace={cfg.anomaly_grace_s:.1f}s, "
        f"hold={cfg.anomaly_hold_s:.1f}s, expand={cfg.anomaly_box_expand:.2f}, "
        f"clock={'video' if use_video_clock else 'wall'})"
        if cfg.anomaly_detection_enabled
        else "disabled (object detection only)"
    )
    print(
        f"[field-node] Anomaly detection: {anomaly_summary} | "
        f"chunk_recording={'enabled' if cfg.chunk_recording_enabled else 'disabled'}"
    )

    detector = create_detector(cfg)
    video_src = create_video_source(cfg)
    mavlink = create_mavlink_bridge(cfg)
    streamer = RtspStreamer(
        rtsp_url=cfg.mediamtx_rtsp_url,
        width=cfg.video_width,
        height=cfg.video_height,
        fps=cfg.video_fps,
        bitrate_kbps=cfg.bitrate_kbps,
        encoder_pref=cfg.encoder,
        rtsp_transport=cfg.rtsp_publish_transport,
    )
    spooler = (
        AsyncChunkSpooler(
            spool_dir=cfg.spool_dir,
            session_id=cfg.session_id,
            fps=cfg.video_fps,
            width=cfg.chunk_width,
            height=cfg.chunk_height,
            chunk_duration_s=cfg.chunk_duration_s,
        )
        if cfg.chunk_recording_enabled
        else None
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    latest_telemetry = mavlink.get_telemetry()
    measured_fps = float(cfg.video_fps)
    ws_queue: asyncio.Queue[str] = asyncio.Queue(maxsize=64)

    def enqueue_ws(payload: dict) -> None:
        raw = json.dumps(payload)
        if ws_queue.full():
            try:
                ws_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            ws_queue.put_nowait(raw)
        except asyncio.QueueFull:
            pass

    async def pipeline_loop() -> None:
        nonlocal measured_fps
        frame_idx = 0
        frame_period = 1.0 / cfg.video_fps
        is_live_stream = "://" in cfg.video_source
        last_anomaly_sent_t = 0.0
        ema_fps = float(cfg.video_fps)
        track_history: dict[int, deque[tuple[float, float]]] = {}

        while not stop_event.is_set():
            t0 = time.perf_counter()
            clean_frame = await asyncio.to_thread(video_src.read)
            ts_ns = time.time_ns()
            telem = latest_telemetry

            if spooler is not None:
                spooler.add_frame(clean_frame, frame_idx, ts_ns, telem)

            boxes = await asyncio.to_thread(detector.detect, clean_frame, frame_idx)
            if cfg.draw_track_trails:
                active_ids: set[int] = set()
                for b in boxes:
                    if b.track_id is not None:
                        active_ids.add(b.track_id)
                        hist = track_history.get(b.track_id)
                        if hist is None:
                            hist = deque(maxlen=25)
                            track_history[b.track_id] = hist
                        hist.append(b.center_px)
                for stale_id in [tid for tid in track_history if tid not in active_ids]:
                    del track_history[stale_id]
            elif track_history:
                track_history.clear()

            if runtime_anomaly["enabled"]:
                if chain_tracker is not None:
                    now_s = (
                        frame_idx / float(cfg.video_fps)
                        if use_video_clock
                        else time.monotonic()
                    )
                    clusters = chain_tracker.update(
                        boxes=boxes,
                        img_w=cfg.video_width,
                        img_h=cfg.video_height,
                        now_s=now_s,
                    )
                else:
                    clusters = classify_clusters(
                        boxes=boxes,
                        img_w=cfg.video_width,
                        img_h=cfg.video_height,
                        alt_m=float(telem.get("baro_alt_m", 10.0)),
                        hfov_deg=cfg.hfov_deg,
                        min_samples=int(runtime_anomaly["min_people"]),
                    )
            else:
                clusters = []

            annotated = annotate_frame(
                clean_frame,
                boxes,
                clusters,
                telem,
                ema_fps,
                track_history=track_history if cfg.draw_track_trails else None,
                slice_rects=(
                    detector.last_slice_rects
                    if (cfg.debug_slice_overlay and cfg.use_slicing)
                    else None
                ),
                inference_ms=detector.last_inference_ms,
                show_track_ids=cfg.show_track_ids,
                show_conf=cfg.show_conf,
                hide_anomaly_members=chain_tracker is not None,
                anomaly_color_bgr=runtime_anomaly["color_bgr"],
            )
            streamer.push_frame(annotated)
            loop_ms = (time.perf_counter() - t0) * 1000.0
            if frame_idx == 0 or (frame_idx + 1) % cfg.log_inference_every_n == 0:
                print(
                    f"[pipeline] frame={frame_idx + 1} "
                    f"fps={ema_fps:.1f} "
                    f"loop={loop_ms:.1f}ms "
                    f"ai={detector.last_inference_ms:.1f}ms "
                    f"mode={'sliced' if cfg.use_slicing else 'unsliced'} "
                    f"detections={len(boxes)}"
                )

            now_mono = time.monotonic()
            if clusters and (now_mono - last_anomaly_sent_t) >= cfg.anomaly_cooldown_s:
                last_anomaly_sent_t = now_mono
                primary = sorted(
                    clusters,
                    key=lambda c: (0 if c.risk_level == "high" else 1, -c.person_count),
                )[0]
                snap_b64 = encode_snapshot_b64(annotated, primary.bbox_xyxy)
                enqueue_ws(
                    {
                        "type": "anomaly",
                        "session_id": cfg.session_id,
                        "capture_ts_ns": ts_ns,
                        "lat": telem["lat"],
                        "lon": telem["lon"],
                        "classification": primary.classification,
                        "person_count": primary.person_count,
                        "aspect_ratio": primary.aspect_ratio,
                        "density": primary.density,
                        "risk_level": primary.risk_level,
                        "duration_s": primary.duration_s,
                        "group_id": primary.group_id,
                        "snapshot_b64": snap_b64,
                    }
                )

            frame_idx += 1
            if is_live_stream:
                await asyncio.sleep(0.0)
            else:
                elapsed = time.perf_counter() - t0
                sleep_s = frame_period - elapsed
                await asyncio.sleep(sleep_s if sleep_s > 0 else 0.0)
            total_dt = max(1e-4, time.perf_counter() - t0)
            ema_fps = 0.9 * ema_fps + 0.1 * (1.0 / total_dt)
            measured_fps = round(ema_fps, 1)

    async def telemetry_loop() -> None:
        nonlocal latest_telemetry
        tick = 0
        while not stop_event.is_set():
            latest_telemetry = mavlink.get_telemetry()
            enqueue_ws(
                {
                    "type": "telemetry",
                    "session_id": cfg.session_id,
                    "capture_ts_ns": time.time_ns(),
                    **latest_telemetry,
                }
            )
            if tick % 2 == 0:
                gf = mavlink.get_geofence()
                enqueue_ws(
                    {
                        "type": "heartbeat",
                        "worker_id": cfg.worker_id,
                        "fps": measured_fps,
                        "gpu_name": f"{detector.device_label} · {streamer.encoder_name}",
                        "drone_connected": mavlink.is_connected,
                        "anomaly_enabled": bool(runtime_anomaly["enabled"]),
                        "anomaly_min_people": int(runtime_anomaly["min_people"]),
                        "anomaly_persist_s": float(runtime_anomaly["persist_s"]),
                        "anomaly_hold_s": float(runtime_anomaly["hold_s"]),
                        "anomaly_color_bgr": [int(c) for c in runtime_anomaly["color_bgr"]],
                        "geofence_mode": gf["mode"],
                        "geofence_center_lat": gf["center_lat"],
                        "geofence_center_lon": gf["center_lon"],
                        "geofence_radius_m": gf["radius_m"],
                        "max_altitude_m": gf["max_altitude_m"],
                    }
                )
            tick += 1
            await asyncio.sleep(0.5)

    async def chunk_loop() -> None:
        if spooler is None:
            return
        async with httpx.AsyncClient(timeout=20.0) as client:
            while not stop_event.is_set():
                await upload_ready_chunks(
                    spooler=spooler,
                    client=client,
                    gcs_http_url=cfg.gcs_http_url,
                    session_id=cfg.session_id,
                    token=cfg.worker_auth_token,
                )
                await asyncio.sleep(0.5)

    async def ws_bridge_loop() -> None:
        ws_url = cfg.worker_ws_url
        while not stop_event.is_set():
            try:
                print(f"[field-node] Connecting WS -> {cfg.gcs_http_url}/ws/worker")
                async with websockets.connect(ws_url, ping_interval=20, ping_timeout=20) as ws:
                    print("[field-node] WS connected to TrueNAS GCS.")

                    async def recv_task() -> None:
                        async for raw in ws:
                            msg = json.loads(raw)
                            mtype = msg.get("type")
                            if mtype == "mission_upload":
                                msn_id = str(msg["mission_id"])
                                wps = msg.get("waypoints", [])
                                ok, reason = mavlink.upload_mission(wps)
                                print(f"[ws] mission_upload ({len(wps)} WPs) -> accepted={ok} reason={reason}")
                                await ws.send(
                                    json.dumps(
                                        {
                                            "type": "mission_ack",
                                            "mission_id": msn_id,
                                            "accepted": ok,
                                            "reason": reason,
                                            "waypoint_count": len(wps),
                                        }
                                    )
                                )
                            elif mtype == "drone_command":
                                cmd_id = str(msg["command_id"])
                                action = str(msg.get("action", ""))
                                ok, reason = mavlink.execute_command(action)
                                print(f"[ws] drone_command action={action} -> accepted={ok} reason={reason}")
                                await ws.send(
                                    json.dumps(
                                        {
                                            "type": "command_ack",
                                            "command_id": cmd_id,
                                            "action": action,
                                            "accepted": ok,
                                            "reason": reason,
                                        }
                                    )
                                )
                            elif mtype == "anomaly_config":
                                req_id = str(msg.get("request_id", ""))
                                ok, reason, snapshot = apply_anomaly_config_update(
                                    msg, runtime_anomaly, chain_tracker
                                )
                                print(
                                    f"[ws] anomaly_config -> accepted={ok} reason={reason} config={snapshot}"
                                )
                                await ws.send(
                                    json.dumps(
                                        {
                                            "type": "anomaly_config_ack",
                                            "request_id": req_id,
                                            "accepted": ok,
                                            "reason": reason,
                                            "config": snapshot,
                                        }
                                    )
                                )
                            elif mtype == "geofence_config":
                                req_id = str(msg.get("request_id", ""))
                                ok, reason, snapshot = apply_geofence_config_update(msg, mavlink)
                                print(
                                    f"[ws] geofence_config -> accepted={ok} reason={reason} config={snapshot}"
                                )
                                await ws.send(
                                    json.dumps(
                                        {
                                            "type": "geofence_config_ack",
                                            "request_id": req_id,
                                            "accepted": ok,
                                            "reason": reason,
                                            "config": snapshot,
                                        }
                                    )
                                )

                    async def send_task() -> None:
                        while not stop_event.is_set():
                            raw = await ws_queue.get()
                            await ws.send(raw)

                    await asyncio.gather(recv_task(), send_task())
            except Exception as exc:
                print(f"[field-node] WS disconnected ({exc}); retrying in 3s...")
                await asyncio.sleep(3.0)

    try:
        await asyncio.gather(
            pipeline_loop(),
            telemetry_loop(),
            chunk_loop(),
            ws_bridge_loop(),
        )
    finally:
        close_det = getattr(detector, "close", None)
        if callable(close_det):
            close_det()
        streamer.close()
        video_src.close()
        if spooler is not None:
            spooler.close()
        mavlink.close()


def main(argv: Sequence[str] | None = None) -> None:
    overrides = parse_cli_overrides(argv)
    asyncio.run(run_field_node(overrides))


if __name__ == "__main__":
    main()
