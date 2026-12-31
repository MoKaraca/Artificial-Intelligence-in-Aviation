"""FastAPI Ground Control Station backend for BLM3010 Aerial Anomaly Detection."""

import base64
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hmac
import json
import logging
import math
import os
from pathlib import Path
import re
import time
import uuid

from fastapi import (
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .comparison import build_gps_slam_comparison, comparison_to_csv
from .config import Settings, get_settings
from .cpp_planner import generate_coverage_plan
from .db import (
    DbStore,
    clear_anomalies,
    get_latest_ok_slam_pose,
    get_latest_telemetry_ts,
    get_latest_valid_telemetry,
    get_mission,
    get_session_gps_cutoff,
    get_session_slam_origin,
    init_db,
    insert_anomaly,
    insert_chunk,
    insert_slam_poses,
    insert_telemetry,
    list_all_slam_poses,
    list_all_telemetry,
    list_anomalies,
    list_chunks,
    list_missions,
    list_slam_poses,
    list_telemetry,
    replace_slam_poses,
    save_mission,
    set_session_gps_cutoff,
    set_session_slam_origin,
    update_mission_status,
    upsert_anomaly,
)
from .schemas import (
    AnomalyConfigRequest,
    DroneCommandRequest,
    GeofenceConfigRequest,
    GpsCutoffRequest,
    PlanMissionRequest,
    PlanMissionResponse,
    SlamPoseBatchRequest,
    SlamResetRequest,
    UploadMissionRequest,
)
from .ws_manager import WsManager

logger = logging.getLogger("gcs-app")
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
MAX_SNAPSHOT_BYTES = 5 * 1024 * 1024


def _extract_bearer(authorization: str | None) -> str:
    if not authorization:
        return ""
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return authorization.strip()


def _is_token_valid(provided: str, expected: str) -> bool:
    if not expected:
        return True
    return hmac.compare_digest(provided or "", expected)


def _validate_safe_id(value: str, label: str = "id") -> str:
    if not SAFE_ID_RE.fullmatch(value) or ".." in value:
        raise HTTPException(status_code=400, detail=f"Invalid {label}")
    return value


def _compute_ate_rmse(poses: list[dict]) -> float | None:
    ok_errs = [
        float(p["ate_m"])
        for p in poses
        if p.get("tracking_state") == "OK" and p.get("ate_m") is not None
    ]
    errs = ok_errs if ok_errs else [float(p["ate_m"]) for p in poses if p.get("ate_m") is not None]
    if not errs:
        return None
    return round(math.sqrt(sum(e * e for e in errs) / len(errs)), 3)


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Application factory so tests and production share identical wiring."""
    settings = settings_override or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not settings.worker_auth_token:
            logger.warning("WORKER_AUTH_TOKEN is empty; worker endpoints are unauthenticated.")
        app.state.settings = settings
        app.state.db = init_db(settings.data_dir)
        app.state.ws = WsManager()
        app.state.active_session = "demo-01"
        yield
        app.state.db.conn.close()

    app = FastAPI(title="BLM3010 Aerial Anomaly Detection GCS", lifespan=lifespan)

    @app.get("/api/health")
    def health(request: Request) -> dict:
        ws: WsManager = request.app.state.ws
        st: Settings = request.app.state.settings
        return {
            "ok": True,
            "worker_connected": ws.worker_connected,
            "worker": ws.worker_status_payload()["worker"],
            "active_session": request.app.state.active_session,
            "mediamtx_webrtc_url": st.mediamtx_webrtc_url,
        }

    @app.get("/api/config")
    def get_config(request: Request) -> dict:
        st: Settings = request.app.state.settings
        return {
            "mediamtxWebrtcUrl": st.mediamtx_webrtc_url,
            "minAltitudeM": 5.0,
            "maxAltitudeM": st.max_altitude_m,
            "defaultCenter": [41.0255, 28.8895],
            "activeSession": request.app.state.active_session,
        }

    @app.get("/api/sessions/{session_id}/state")
    def get_session_state(session_id: str, request: Request) -> dict:
        _validate_safe_id(session_id, "session_id")
        db: DbStore = request.app.state.db
        ws: WsManager = request.app.state.ws
        slam_poses = list_slam_poses(db, session_id)
        return {
            "session_id": session_id,
            "worker": ws.worker_status_payload(),
            "telemetry": list_telemetry(db, session_id),
            "anomalies": list_anomalies(db, session_id),
            "missions": list_missions(db),
            "slam_poses": slam_poses,
            "ate_rmse_m": _compute_ate_rmse(slam_poses),
            "chunks": list_chunks(db, session_id),
            "gps_cutoff_ts_ns": get_session_gps_cutoff(db, session_id),
            "slam_origin": get_session_slam_origin(db, session_id),
        }

    @app.get("/api/sessions/{session_id}/slam-origin")
    def get_slam_origin(session_id: str, request: Request) -> dict:
        _validate_safe_id(session_id, "session_id")
        db: DbStore = request.app.state.db
        return {
            "session_id": session_id,
            "slam_origin": get_session_slam_origin(db, session_id),
        }

    @app.post("/api/sessions/{session_id}/slam-reset")
    async def reset_slam_origin(
        session_id: str, request: Request, body: SlamResetRequest | None = None
    ) -> dict:
        _validate_safe_id(session_id, "session_id")
        db: DbStore = request.app.state.db
        ws: WsManager = request.app.state.ws
        req = body or SlamResetRequest()
        latest_tel = get_latest_valid_telemetry(db, session_id)

        if req.lat is not None and req.lon is not None and (abs(req.lat) > 0.001 or abs(req.lon) > 0.001):
            lat = float(req.lat)
            lon = float(req.lon)
            alt_m = float(req.alt_m if req.alt_m is not None else (latest_tel["baro_alt_m"] if latest_tel else 0.0))
        elif latest_tel is not None:
            lat = float(latest_tel["lat"])
            lon = float(latest_tel["lon"])
            alt_m = float(req.alt_m if req.alt_m is not None else latest_tel["baro_alt_m"])
        else:
            raise HTTPException(
                status_code=400,
                detail="No valid live drone GPS available yet to set ORB-SLAM3 origin",
            )

        reset_ts_ns = int(
            req.reset_ts_ns
            or (latest_tel["capture_ts_ns"] if latest_tel and latest_tel.get("capture_ts_ns") else 0)
            or time.time_ns()
        )
        saved = set_session_slam_origin(db, session_id, reset_ts_ns, lat, lon, alt_m)
        await ws.broadcast_ui(
            {
                "type": "slam_reset",
                "session_id": session_id,
                "slam_origin": saved,
            }
        )
        return {"ok": True, "session_id": session_id, "slam_origin": saved}

    @app.delete("/api/sessions/{session_id}/anomalies")
    async def delete_session_anomalies(session_id: str, request: Request) -> dict:
        _validate_safe_id(session_id, "session_id")
        db: DbStore = request.app.state.db
        ws: WsManager = request.app.state.ws
        deleted = clear_anomalies(db, session_id)
        await ws.broadcast_ui({"type": "anomalies_cleared", "session_id": session_id})
        return {"ok": True, "session_id": session_id, "deleted": deleted}

    @app.get("/api/sessions/{session_id}/gps-cutoff")
    def get_gps_cutoff(session_id: str, request: Request) -> dict:
        _validate_safe_id(session_id, "session_id")
        db: DbStore = request.app.state.db
        return {
            "session_id": session_id,
            "gps_cutoff_ts_ns": get_session_gps_cutoff(db, session_id),
        }

    @app.post("/api/sessions/{session_id}/gps-cutoff")
    async def set_gps_cutoff(
        session_id: str, body: GpsCutoffRequest, request: Request
    ) -> dict:
        _validate_safe_id(session_id, "session_id")
        db: DbStore = request.app.state.db
        ws: WsManager = request.app.state.ws
        if body.enabled:
            ts = body.cutoff_ts_ns or get_latest_telemetry_ts(db, session_id) or time.time_ns()
        else:
            ts = None
        saved = set_session_gps_cutoff(db, session_id, ts)
        await ws.broadcast_ui(
            {
                "type": "gps_cutoff",
                "session_id": session_id,
                "gps_cutoff_ts_ns": saved,
            }
        )
        return {"ok": True, "session_id": session_id, "gps_cutoff_ts_ns": saved}

    @app.post("/api/missions/plan", response_model=PlanMissionResponse)
    def plan_mission(body: PlanMissionRequest, request: Request) -> PlanMissionResponse:
        st: Settings = request.app.state.settings
        db: DbStore = request.app.state.db
        if body.altitude_m > st.max_altitude_m:
            raise HTTPException(
                status_code=422,
                detail=f"Altitude {body.altitude_m}m exceeds configured ceiling {st.max_altitude_m}m",
            )
        waypoints, area_m2, total_distance_m, step_m, swath_m = generate_coverage_plan(
            polygon=body.polygon,
            pattern=body.pattern,
            altitude_m=body.altitude_m,
            overlap_pct=body.overlap_pct,
            hfov_deg=body.hfov_deg,
            max_altitude_m=st.max_altitude_m,
            line_spacing_m=body.line_spacing_m,
        )
        mission_id = f"msn-{uuid.uuid4().hex[:10]}"
        save_mission(
            db,
            mission_id=mission_id,
            pattern=body.pattern,
            altitude_m=min(body.altitude_m, st.max_altitude_m),
            overlap_pct=body.overlap_pct,
            polygon=[p.model_dump() for p in body.polygon],
            waypoints=[w.model_dump() for w in waypoints],
            status="planned",
        )
        return PlanMissionResponse(
            mission_id=mission_id,
            pattern=body.pattern,
            altitude_m=min(body.altitude_m, st.max_altitude_m),
            overlap_pct=body.overlap_pct,
            line_spacing_m=step_m,
            swath_width_m=swath_m,
            area_m2=area_m2,
            total_distance_m=total_distance_m,
            waypoints=waypoints,
        )

    @app.post("/api/missions/upload")
    async def upload_mission(body: UploadMissionRequest, request: Request) -> dict:
        db: DbStore = request.app.state.db
        ws: WsManager = request.app.state.ws
        mission = get_mission(db, body.mission_id)
        if not mission:
            raise HTTPException(status_code=404, detail="Mission not found")

        res = await ws.send_mission_to_worker(mission["id"], mission["waypoints"])
        update_mission_status(db, mission["id"], res["status"])
        await ws.broadcast_ui(
            {
                "type": "mission_status",
                "mission_id": mission["id"],
                "status": res["status"],
                "reason": res.get("reason") or res.get("error", ""),
            }
        )
        return {"mission_id": mission["id"], **res}

    @app.post("/api/drone/command")
    async def drone_command(body: DroneCommandRequest, request: Request) -> dict:
        ws: WsManager = request.app.state.ws
        command_id = f"cmd-{uuid.uuid4().hex[:10]}"
        res = await ws.send_drone_command(command_id, body.action)
        await ws.broadcast_ui(
            {
                "type": "drone_command_status",
                "command_id": command_id,
                "action": body.action,
                "ok": res["ok"],
                "status": res["status"],
                "reason": res.get("reason") or res.get("error", ""),
            }
        )
        return {"command_id": command_id, "action": body.action, **res}

    @app.get("/api/worker/anomaly-config")
    def get_anomaly_config(request: Request) -> dict:
        ws: WsManager = request.app.state.ws
        return {
            "ok": True,
            "worker_connected": ws.worker_connected,
            "config": ws.anomaly_config,
        }

    @app.post("/api/worker/anomaly-config")
    async def update_anomaly_config(body: AnomalyConfigRequest, request: Request) -> dict:
        ws: WsManager = request.app.state.ws
        patch = body.model_dump(exclude_none=True)
        request_id = f"req-{uuid.uuid4().hex[:10]}"
        res = await ws.send_anomaly_config(request_id, patch)
        await ws.broadcast_ui(
            {
                "type": "anomaly_config_status",
                "request_id": request_id,
                "ok": res["ok"],
                "status": res["status"],
                "reason": res.get("reason") or res.get("error", ""),
                "config": res.get("config", ws.anomaly_config),
            }
        )
        return {"request_id": request_id, **res}

    @app.get("/api/worker/geofence-config")
    def get_geofence_config(request: Request) -> dict:
        ws: WsManager = request.app.state.ws
        return {
            "ok": True,
            "worker_connected": ws.worker_connected,
            "config": ws.geofence_config,
        }

    @app.post("/api/worker/geofence-config")
    async def update_geofence_config(body: GeofenceConfigRequest, request: Request) -> dict:
        ws: WsManager = request.app.state.ws
        patch = body.model_dump(exclude_none=True)
        request_id = f"gf-{uuid.uuid4().hex[:10]}"
        res = await ws.send_geofence_config(request_id, patch)
        await ws.broadcast_ui(
            {
                "type": "geofence_config_status",
                "request_id": request_id,
                "ok": res["ok"],
                "status": res["status"],
                "reason": res.get("reason") or res.get("error", ""),
                "config": res.get("config", ws.geofence_config),
            }
        )
        return {"request_id": request_id, **res}

    @app.post("/api/sessions/{session_id}/chunks")
    async def upload_chunk(
        session_id: str,
        request: Request,
        chunk_seq: int = Form(..., ge=0),
        video: UploadFile = File(...),
        sidecar: UploadFile = File(...),
        authorization: str | None = Header(default=None),
    ) -> dict:
        st: Settings = request.app.state.settings
        if not _is_token_valid(_extract_bearer(authorization), st.worker_auth_token):
            raise HTTPException(status_code=401, detail="Unauthorized worker token")

        _validate_safe_id(session_id, "session_id")
        db: DbStore = request.app.state.db
        ws: WsManager = request.app.state.ws

        session_dir = st.data_dir / "chunks" / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        # Clear leftover chunks from earlier runs when a new flight starts at chunk_seq == 0
        if chunk_seq == 0:
            for old_file in list(session_dir.glob("chunk_*.mp4")) + list(
                session_dir.glob("chunk_*.jsonl")
            ):
                if old_file.is_file():
                    old_file.unlink(missing_ok=True)
        video_path = session_dir / f"chunk_{chunk_seq:05d}.mp4"
        sidecar_path = session_dir / f"chunk_{chunk_seq:05d}.jsonl"

        for upload, dest in ((video, video_path), (sidecar, sidecar_path)):
            tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
            content = await upload.read()
            tmp_dest.write_bytes(content)
            os.replace(tmp_dest, dest)

        record = insert_chunk(
            db,
            session_id=session_id,
            chunk_seq=chunk_seq,
            video_path=str(video_path),
            sidecar_path=str(sidecar_path),
            status="queued",
        )
        chunks_count = len(list_chunks(db, session_id))
        await ws.broadcast_ui(
            {
                "type": "chunk_received",
                "session_id": session_id,
                "chunk_seq": chunk_seq,
                "chunks_count": chunks_count,
            }
        )
        return {"ok": True, "chunk": record, "chunks_count": chunks_count}

    @app.post("/api/sessions/{session_id}/slam-poses")
    async def ingest_slam_poses(
        session_id: str,
        body: SlamPoseBatchRequest,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict:
        st: Settings = request.app.state.settings
        if not _is_token_valid(_extract_bearer(authorization), st.worker_auth_token):
            raise HTTPException(status_code=401, detail="Unauthorized worker token")

        _validate_safe_id(session_id, "session_id")
        db: DbStore = request.app.state.db
        ws: WsManager = request.app.state.ws

        pose_dicts = [p.model_dump() for p in body.poses]
        if body.replace:
            inserted = replace_slam_poses(db, session_id, pose_dicts)
        else:
            inserted = insert_slam_poses(db, session_id, pose_dicts)
        all_poses = list_slam_poses(db, session_id)
        ate_rmse_m = _compute_ate_rmse(all_poses)

        await ws.broadcast_ui(
            {
                "type": "slam_poses",
                "session_id": session_id,
                "replace": body.replace,
                "poses": inserted,
                "ate_rmse_m": ate_rmse_m,
            }
        )
        return {"ok": True, "count": len(inserted), "ate_rmse_m": ate_rmse_m}

    @app.get("/api/snapshots/{filename}")
    def get_snapshot(filename: str, request: Request) -> FileResponse:
        safe_name = _validate_safe_id(filename, "filename")
        snap_path = request.app.state.settings.data_dir / "snapshots" / safe_name
        if not snap_path.is_file():
            raise HTTPException(status_code=404, detail="Snapshot not found")
        return FileResponse(path=str(snap_path), media_type="image/jpeg")

    def _compute_comparison_payload(db: DbStore, session_id: str) -> dict:
        cutoff = get_session_gps_cutoff(db, session_id)
        tel = list_all_telemetry(db, session_id)
        slam = list_all_slam_poses(db, session_id)
        comp = build_gps_slam_comparison(tel, slam, gps_cutoff_ts_ns=cutoff)
        return {
            "session_id": session_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "gps_cutoff_ts_ns": cutoff,
            **comp,
        }

    @app.get("/api/sessions/{session_id}/comparison")
    def get_session_comparison(session_id: str, request: Request) -> dict:
        _validate_safe_id(session_id, "session_id")
        return _compute_comparison_payload(request.app.state.db, session_id)

    @app.get("/api/sessions/{session_id}/comparison/export")
    def export_session_comparison(
        session_id: str, request: Request, format: str = "csv"
    ) -> Response:
        _validate_safe_id(session_id, "session_id")
        fmt = format.strip().lower()
        if fmt not in {"csv", "json"}:
            raise HTTPException(status_code=400, detail="format must be 'csv' or 'json'")
        payload = _compute_comparison_payload(request.app.state.db, session_id)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if fmt == "json":
            filename = f"gps_vs_orbslam_{session_id}_{stamp}.json"
            return Response(
                content=json.dumps(payload, indent=2),
                media_type="application/json",
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
        filename = f"gps_vs_orbslam_{session_id}_{stamp}.csv"
        return Response(
            content=comparison_to_csv(payload["rows"]),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.post("/api/sessions/{session_id}/comparison/save")
    def save_session_comparison(session_id: str, request: Request) -> dict:
        _validate_safe_id(session_id, "session_id")
        st: Settings = request.app.state.settings
        payload = _compute_comparison_payload(request.app.state.db, session_id)
        reports_dir = st.data_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        csv_name = f"gps_vs_orbslam_{session_id}_{stamp}.csv"
        json_name = f"gps_vs_orbslam_{session_id}_{stamp}.json"
        (reports_dir / csv_name).write_text(
            comparison_to_csv(payload["rows"]), encoding="utf-8"
        )
        (reports_dir / json_name).write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        return {
            "ok": True,
            "csv_file": csv_name,
            "json_file": json_name,
            "csv_url": f"/api/reports/{csv_name}",
            "json_url": f"/api/reports/{json_name}",
            "summary": payload["summary"],
        }

    @app.get("/api/reports")
    def list_saved_reports(request: Request) -> dict:
        reports_dir = request.app.state.settings.data_dir / "reports"
        if not reports_dir.is_dir():
            return {"reports": []}
        items = []
        for p in sorted(
            (f for f in reports_dir.iterdir() if f.is_file() and f.suffix.lower() in {".csv", ".json"}),
            key=lambda f: f.stat().st_mtime,
            reverse=True,
        ):
            stat = p.stat()
            items.append(
                {
                    "name": p.name,
                    "size_bytes": stat.st_size,
                    "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                    "download_url": f"/api/reports/{p.name}",
                }
            )
        return {"reports": items}

    @app.get("/api/reports/{filename}")
    def download_saved_report(filename: str, request: Request) -> FileResponse:
        safe_name = _validate_safe_id(filename, "filename")
        report_path = request.app.state.settings.data_dir / "reports" / safe_name
        if not report_path.is_file() or report_path.suffix.lower() not in {".csv", ".json"}:
            raise HTTPException(status_code=404, detail="Report not found")
        media = "text/csv; charset=utf-8" if report_path.suffix.lower() == ".csv" else "application/json"
        return FileResponse(path=str(report_path), media_type=media, filename=safe_name)

    @app.websocket("/ws/worker")
    async def ws_worker(websocket: WebSocket) -> None:
        st: Settings = websocket.app.state.settings
        db: DbStore = websocket.app.state.db
        ws: WsManager = websocket.app.state.ws

        token = websocket.query_params.get("token") or _extract_bearer(
            websocket.headers.get("authorization")
        )
        if not _is_token_valid(token, st.worker_auth_token):
            await websocket.accept()
            await websocket.close(code=4401, reason="Unauthorized")
            return

        await websocket.accept()
        worker_id = websocket.query_params.get("worker_id") or "rtx5050-field"
        await ws.register_worker(websocket, worker_id=worker_id)

        try:
            while True:
                msg = await websocket.receive_json()
                msg_type = msg.get("type")

                if msg_type == "heartbeat":
                    await ws.update_worker_heartbeat(msg)
                elif msg_type == "telemetry":
                    rec = insert_telemetry(db, msg)
                    websocket.app.state.active_session = rec["session_id"]
                    await ws.broadcast_ui({"type": "telemetry", "data": rec})
                elif msg_type == "anomaly":
                    session_id = str(msg.get("session_id") or websocket.app.state.active_session)
                    anomaly_id = str(msg.get("id") or f"anom-{uuid.uuid4().hex[:10]}")
                    snap_path_str = ""
                    snap_b64 = msg.get("snapshot_b64")
                    if isinstance(snap_b64, str) and snap_b64:
                        try:
                            raw = base64.b64decode(snap_b64, validate=True)
                            if 0 < len(raw) <= MAX_SNAPSHOT_BYTES:
                                snap_file = st.data_dir / "snapshots" / f"{anomaly_id}.jpg"
                                snap_file.write_bytes(raw)
                                snap_path_str = str(snap_file)
                        except Exception:
                            snap_path_str = ""

                    lat = float(msg.get("lat") or 0.0)
                    lon = float(msg.get("lon") or 0.0)
                    if abs(lat) < 0.001 and abs(lon) < 0.001:
                        cutoff = get_session_gps_cutoff(db, session_id)
                        if cutoff is not None:
                            fallback = get_latest_ok_slam_pose(db, session_id) or get_latest_valid_telemetry(db, session_id)
                        else:
                            fallback = get_latest_valid_telemetry(db, session_id) or get_latest_ok_slam_pose(db, session_id)
                        if fallback is not None:
                            lat = float(fallback["lat"])
                            lon = float(fallback["lon"])

                    rec, was_updated = upsert_anomaly(
                        db,
                        {
                            "id": anomaly_id,
                            "session_id": session_id,
                            "capture_ts_ns": msg.get("capture_ts_ns", 0),
                            "lat": lat,
                            "lon": lon,
                            "classification": msg.get("classification", "Irregular Crowd"),
                            "person_count": msg.get("person_count", 0),
                            "aspect_ratio": msg.get("aspect_ratio", 1.0),
                            "density": msg.get("density", 0.0),
                            "risk_level": msg.get("risk_level", "high"),
                            "group_id": msg.get("group_id"),
                            "duration_s": msg.get("duration_s"),
                            "snapshot_path": snap_path_str,
                        },
                    )
                    saved_snap = rec.get("snapshot_path") or ""
                    rec["snapshot_url"] = (
                        f"/api/snapshots/{Path(saved_snap).name}" if saved_snap else None
                    )
                    await ws.broadcast_ui({"type": "anomaly", "data": rec, "updated": was_updated})
                elif msg_type == "mission_ack":
                    ws.resolve_mission_ack(msg)
                elif msg_type == "command_ack":
                    ws.resolve_command_ack(msg)
                elif msg_type == "anomaly_config_ack":
                    ws.resolve_anomaly_config_ack(msg)
                elif msg_type == "geofence_config_ack":
                    ws.resolve_geofence_config_ack(msg)
        except WebSocketDisconnect:
            pass
        finally:
            await ws.unregister_worker(websocket)

    @app.websocket("/ws/ui")
    async def ws_ui(websocket: WebSocket) -> None:
        ws: WsManager = websocket.app.state.ws
        await websocket.accept()
        await ws.register_ui(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            ws.unregister_ui(websocket)

    static_dir = settings.static_dir
    index_file = static_dir / "index.html"
    if static_dir.is_dir() and index_file.is_file():
        assets_dir = static_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            if full_path.startswith("api/") or full_path.startswith("ws/"):
                return JSONResponse({"detail": "Not found"}, status_code=404)
            candidate = static_dir / full_path
            if full_path and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(index_file))
    else:

        @app.get("/")
        def root_fallback() -> dict:
            return {
                "service": "BLM3010 GCS API",
                "status": "ok",
                "note": "Frontend static bundle not found at STATIC_DIR; run Vite dev server or Docker build.",
            }

    return app


app = create_app()
