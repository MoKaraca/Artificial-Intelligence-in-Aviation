"""SQLite WAL persistence layer for telemetry, anomalies, missions, chunks, and SLAM poses."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import threading
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_valid_gps(lat: float, lon: float) -> bool:
    return math.isfinite(lat) and math.isfinite(lon) and (abs(lat) > 0.001 or abs(lon) > 0.001)


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_378_137.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _parse_iso_ts(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


@dataclass
class DbStore:
    """Thread-safe wrapper around a WAL-mode SQLite connection."""

    conn: sqlite3.Connection
    lock: threading.Lock
    data_dir: Path


def init_db(data_dir: Path) -> DbStore:
    """Initialize SQLite WAL database and required subdirectories."""
    sqlite_dir = data_dir / "sqlite"
    chunks_dir = data_dir / "chunks"
    snapshots_dir = data_dir / "snapshots"
    reports_dir = data_dir / "reports"
    for d in (sqlite_dir, chunks_dir, snapshots_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    db_path = sqlite_dir / "gcs.db"
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")

    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS flight_sessions (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            started_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            notes TEXT NOT NULL DEFAULT '',
            gps_cutoff_ts_ns INTEGER,
            slam_origin_reset_ts_ns INTEGER,
            slam_origin_lat REAL,
            slam_origin_lon REAL,
            slam_origin_alt_m REAL
        );

        CREATE TABLE IF NOT EXISTS telemetry_points (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            capture_ts_ns INTEGER NOT NULL,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            baro_alt_m REAL NOT NULL,
            heading_deg REAL NOT NULL DEFAULT 0.0,
            speed_mps REAL NOT NULL DEFAULT 0.0,
            battery_pct REAL NOT NULL DEFAULT 100.0,
            mode TEXT NOT NULL DEFAULT 'GUIDED',
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES flight_sessions(id)
        );
        CREATE INDEX IF NOT EXISTS idx_tel_session_ts ON telemetry_points(session_id, capture_ts_ns);

        CREATE TABLE IF NOT EXISTS anomalies (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            capture_ts_ns INTEGER NOT NULL,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            classification TEXT NOT NULL,
            person_count INTEGER NOT NULL DEFAULT 0,
            aspect_ratio REAL NOT NULL DEFAULT 1.0,
            density REAL NOT NULL DEFAULT 0.0,
            risk_level TEXT NOT NULL DEFAULT 'medium',
            group_id INTEGER,
            duration_s REAL,
            snapshot_path TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES flight_sessions(id)
        );
        CREATE INDEX IF NOT EXISTS idx_anom_session ON anomalies(session_id, created_at DESC);

        CREATE TABLE IF NOT EXISTS missions (
            id TEXT PRIMARY KEY,
            pattern TEXT NOT NULL,
            altitude_m REAL NOT NULL,
            overlap_pct REAL NOT NULL,
            polygon_json TEXT NOT NULL,
            waypoints_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'planned',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS slam_poses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            capture_ts_ns INTEGER NOT NULL,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            x REAL NOT NULL,
            y REAL NOT NULL,
            z REAL NOT NULL,
            ate_m REAL,
            tracking_state TEXT NOT NULL DEFAULT 'OK',
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES flight_sessions(id)
        );
        CREATE INDEX IF NOT EXISTS idx_slam_session_ts ON slam_poses(session_id, capture_ts_ns);

        CREATE TABLE IF NOT EXISTS video_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            chunk_seq INTEGER NOT NULL,
            video_path TEXT NOT NULL,
            sidecar_path TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'queued',
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES flight_sessions(id)
        );
        CREATE INDEX IF NOT EXISTS idx_chunk_session ON video_chunks(session_id, chunk_seq);
        """
    )
    # Safe migration for existing SQLite databases created before gps_cutoff_ts_ns / slam_origin_*
    cols = {
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(flight_sessions)").fetchall()
    }
    if "gps_cutoff_ts_ns" not in cols:
        conn.execute("ALTER TABLE flight_sessions ADD COLUMN gps_cutoff_ts_ns INTEGER")
    if "slam_origin_reset_ts_ns" not in cols:
        conn.execute("ALTER TABLE flight_sessions ADD COLUMN slam_origin_reset_ts_ns INTEGER")
    if "slam_origin_lat" not in cols:
        conn.execute("ALTER TABLE flight_sessions ADD COLUMN slam_origin_lat REAL")
    if "slam_origin_lon" not in cols:
        conn.execute("ALTER TABLE flight_sessions ADD COLUMN slam_origin_lon REAL")
    if "slam_origin_alt_m" not in cols:
        conn.execute("ALTER TABLE flight_sessions ADD COLUMN slam_origin_alt_m REAL")

    anom_cols = {
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(anomalies)").fetchall()
    }
    if "group_id" not in anom_cols:
        conn.execute("ALTER TABLE anomalies ADD COLUMN group_id INTEGER")
    if "duration_s" not in anom_cols:
        conn.execute("ALTER TABLE anomalies ADD COLUMN duration_s REAL")

    conn.commit()
    return DbStore(conn=conn, lock=threading.Lock(), data_dir=data_dir)


def _ensure_session_unlocked(conn: sqlite3.Connection, session_id: str) -> None:
    conn.execute(
        """
        INSERT OR IGNORE INTO flight_sessions (id, name, started_at, status, notes)
        VALUES (?, ?, ?, 'active', '')
        """,
        (session_id, f"Session {session_id}", _utc_now()),
    )


def ensure_session(store: DbStore, session_id: str) -> None:
    """Create a flight session row if it does not already exist."""
    with store.lock:
        _ensure_session_unlocked(store.conn, session_id)
        store.conn.commit()


def set_session_gps_cutoff(
    store: DbStore, session_id: str, cutoff_ts_ns: int | None
) -> int | None:
    """Persist or clear the simulated GPS cutoff timestamp for a flight session."""
    val = int(cutoff_ts_ns) if cutoff_ts_ns is not None else None
    with store.lock:
        _ensure_session_unlocked(store.conn, session_id)
        store.conn.execute(
            "UPDATE flight_sessions SET gps_cutoff_ts_ns = ? WHERE id = ?",
            (val, session_id),
        )
        store.conn.commit()
    return val


def get_session_gps_cutoff(store: DbStore, session_id: str) -> int | None:
    """Return the active simulated GPS cutoff timestamp for a session, or None."""
    with store.lock:
        row = store.conn.execute(
            "SELECT gps_cutoff_ts_ns FROM flight_sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
    if not row or row["gps_cutoff_ts_ns"] is None:
        return None
    return int(row["gps_cutoff_ts_ns"])


def get_latest_telemetry_ts(store: DbStore, session_id: str) -> int | None:
    """Return the latest telemetry capture_ts_ns recorded for a session, or None."""
    with store.lock:
        row = store.conn.execute(
            """
            SELECT capture_ts_ns
            FROM telemetry_points
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (session_id,),
        ).fetchone()
    if not row or not row["capture_ts_ns"]:
        return None
    return int(row["capture_ts_ns"])


def get_latest_valid_telemetry(store: DbStore, session_id: str) -> dict[str, Any] | None:
    """Return the newest telemetry row with non-zero finite WGS84 coordinates, or None."""
    with store.lock:
        rows = store.conn.execute(
            """
            SELECT session_id, capture_ts_ns, lat, lon, baro_alt_m,
                   heading_deg, speed_mps, battery_pct, mode, created_at
            FROM telemetry_points
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT 100
            """,
            (session_id,),
        ).fetchall()
    for r in rows:
        lat = float(r["lat"])
        lon = float(r["lon"])
        if _is_valid_gps(lat, lon):
            return dict(r)
    return None


def get_latest_ok_slam_pose(store: DbStore, session_id: str) -> dict[str, Any] | None:
    """Return the newest OK-tracked ORB-SLAM3 pose with valid WGS84 coordinates, or None."""
    with store.lock:
        rows = store.conn.execute(
            """
            SELECT session_id, capture_ts_ns, lat, lon, x, y, z, ate_m, tracking_state, created_at
            FROM slam_poses
            WHERE session_id = ? AND tracking_state = 'OK'
            ORDER BY capture_ts_ns DESC
            LIMIT 50
            """,
            (session_id,),
        ).fetchall()
    for r in rows:
        lat = float(r["lat"])
        lon = float(r["lon"])
        if _is_valid_gps(lat, lon):
            return dict(r)
    return None


def set_session_slam_origin(
    store: DbStore,
    session_id: str,
    reset_ts_ns: int,
    lat: float,
    lon: float,
    alt_m: float,
) -> dict[str, Any]:
    """Persist a new airborne ORB-SLAM3 origin and clear old slam_poses atomically."""
    origin = {
        "reset_ts_ns": int(reset_ts_ns),
        "lat": float(lat),
        "lon": float(lon),
        "alt_m": float(alt_m),
    }
    with store.lock:
        _ensure_session_unlocked(store.conn, session_id)
        store.conn.execute(
            """
            UPDATE flight_sessions
            SET slam_origin_reset_ts_ns = ?,
                slam_origin_lat = ?,
                slam_origin_lon = ?,
                slam_origin_alt_m = ?
            WHERE id = ?
            """,
            (
                origin["reset_ts_ns"],
                origin["lat"],
                origin["lon"],
                origin["alt_m"],
                session_id,
            ),
        )
        store.conn.execute("DELETE FROM slam_poses WHERE session_id = ?", (session_id,))
        store.conn.commit()
    return origin


def get_session_slam_origin(store: DbStore, session_id: str) -> dict[str, Any] | None:
    """Return the persisted manual ORB-SLAM3 origin override for a session, or None."""
    with store.lock:
        row = store.conn.execute(
            """
            SELECT slam_origin_reset_ts_ns, slam_origin_lat, slam_origin_lon, slam_origin_alt_m
            FROM flight_sessions
            WHERE id = ?
            """,
            (session_id,),
        ).fetchone()
    if (
        not row
        or row["slam_origin_reset_ts_ns"] is None
        or row["slam_origin_lat"] is None
        or row["slam_origin_lon"] is None
    ):
        return None
    return {
        "reset_ts_ns": int(row["slam_origin_reset_ts_ns"]),
        "lat": float(row["slam_origin_lat"]),
        "lon": float(row["slam_origin_lon"]),
        "alt_m": float(row["slam_origin_alt_m"] if row["slam_origin_alt_m"] is not None else 0.0),
    }


def insert_telemetry(store: DbStore, payload: dict[str, Any]) -> dict[str, Any]:
    """Persist one telemetry frame and return the normalized record."""
    session_id = str(payload.get("session_id") or "default")
    record = {
        "session_id": session_id,
        "capture_ts_ns": int(payload.get("capture_ts_ns") or 0),
        "lat": float(payload["lat"]),
        "lon": float(payload["lon"]),
        "baro_alt_m": float(payload.get("baro_alt_m", 0.0)),
        "heading_deg": float(payload.get("heading_deg", 0.0)),
        "speed_mps": float(payload.get("speed_mps", 0.0)),
        "battery_pct": float(payload.get("battery_pct", 100.0)),
        "mode": str(payload.get("mode", "GUIDED")),
        "created_at": _utc_now(),
    }
    with store.lock:
        _ensure_session_unlocked(store.conn, session_id)
        store.conn.execute(
            """
            INSERT INTO telemetry_points (
                session_id, capture_ts_ns, lat, lon, baro_alt_m,
                heading_deg, speed_mps, battery_pct, mode, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["session_id"],
                record["capture_ts_ns"],
                record["lat"],
                record["lon"],
                record["baro_alt_m"],
                record["heading_deg"],
                record["speed_mps"],
                record["battery_pct"],
                record["mode"],
                record["created_at"],
            ),
        )
        store.conn.commit()
    return record


def list_telemetry(store: DbStore, session_id: str, limit: int = 300) -> list[dict[str, Any]]:
    """Return recent telemetry points in chronological order."""
    with store.lock:
        rows = store.conn.execute(
            """
            SELECT session_id, capture_ts_ns, lat, lon, baro_alt_m,
                   heading_deg, speed_mps, battery_pct, mode, created_at
            FROM telemetry_points
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def list_all_telemetry(
    store: DbStore, session_id: str, limit: int = 20000
) -> list[dict[str, Any]]:
    """Return up to limit telemetry points ordered chronologically for evaluation reports."""
    return list_telemetry(store, session_id, limit=limit)


def insert_anomaly(store: DbStore, record: dict[str, Any]) -> dict[str, Any]:
    """Persist one spatial crowd anomaly detection."""
    session_id = str(record.get("session_id") or "default")
    created_at = record.get("created_at") or _utc_now()
    row = {
        "id": str(record["id"]),
        "session_id": session_id,
        "capture_ts_ns": int(record.get("capture_ts_ns") or 0),
        "lat": float(record["lat"]),
        "lon": float(record["lon"]),
        "classification": str(record["classification"]),
        "person_count": int(record.get("person_count", 0)),
        "aspect_ratio": float(record.get("aspect_ratio", 1.0)),
        "density": float(record.get("density", 0.0)),
        "risk_level": str(record.get("risk_level", "medium")),
        "group_id": int(record["group_id"]) if record.get("group_id") is not None else None,
        "duration_s": float(record["duration_s"]) if record.get("duration_s") is not None else None,
        "snapshot_path": str(record.get("snapshot_path", "")),
        "created_at": created_at,
    }
    with store.lock:
        _ensure_session_unlocked(store.conn, session_id)
        store.conn.execute(
            """
            INSERT INTO anomalies (
                id, session_id, capture_ts_ns, lat, lon, classification,
                person_count, aspect_ratio, density, risk_level,
                group_id, duration_s, snapshot_path, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["id"],
                row["session_id"],
                row["capture_ts_ns"],
                row["lat"],
                row["lon"],
                row["classification"],
                row["person_count"],
                row["aspect_ratio"],
                row["density"],
                row["risk_level"],
                row["group_id"],
                row["duration_s"],
                row["snapshot_path"],
                row["created_at"],
            ),
        )
        store.conn.commit()
    return row


def upsert_anomaly(
    store: DbStore,
    record: dict[str, Any],
    dedup_group_window_s: float = 30.0,
    dedup_radius_m: float = 8.0,
    dedup_spatial_window_s: float = 20.0,
) -> tuple[dict[str, Any], bool]:
    """Insert a new anomaly or update a matching recent anomaly in place (dedup by group_id or proximity)."""
    session_id = str(record.get("session_id") or "default")
    created_at = record.get("created_at") or _utc_now()
    in_ts = int(record.get("capture_ts_ns") or 0)
    in_lat = float(record["lat"])
    in_lon = float(record["lon"])
    in_group = int(record["group_id"]) if record.get("group_id") is not None else None
    in_dur = float(record["duration_s"]) if record.get("duration_s") is not None else None
    in_snap = str(record.get("snapshot_path", ""))
    in_created_epoch = _parse_iso_ts(created_at) or datetime.now(timezone.utc).timestamp()

    with store.lock:
        _ensure_session_unlocked(store.conn, session_id)
        recent = store.conn.execute(
            """
            SELECT id, capture_ts_ns, lat, lon, group_id, snapshot_path, created_at
            FROM anomalies
            WHERE session_id = ?
            ORDER BY created_at DESC
            LIMIT 30
            """,
            (session_id,),
        ).fetchall()

        matched_row = None
        for cand in recent:
            cand_ts = int(cand["capture_ts_ns"] or 0)
            if in_ts > 1_000_000_000_000_000 and cand_ts > 1_000_000_000_000_000:
                age_s = abs(in_ts - cand_ts) / 1e9
            else:
                cand_epoch = _parse_iso_ts(cand["created_at"])
                age_s = abs(in_created_epoch - cand_epoch) if cand_epoch is not None else float("inf")

            cand_group = int(cand["group_id"]) if cand["group_id"] is not None else None
            if in_group is not None and cand_group == in_group and age_s <= dedup_group_window_s:
                matched_row = cand
                break

            cand_lat = float(cand["lat"])
            cand_lon = float(cand["lon"])
            if (
                _is_valid_gps(in_lat, in_lon)
                and _is_valid_gps(cand_lat, cand_lon)
                and age_s <= dedup_spatial_window_s
                and _haversine_m(in_lat, in_lon, cand_lat, cand_lon) <= dedup_radius_m
            ):
                matched_row = cand
                break

        if matched_row is not None:
            keep_snap = in_snap if in_snap else str(matched_row["snapshot_path"] or "")
            row = {
                "id": str(matched_row["id"]),
                "session_id": session_id,
                "capture_ts_ns": in_ts,
                "lat": in_lat,
                "lon": in_lon,
                "classification": str(record["classification"]),
                "person_count": int(record.get("person_count", 0)),
                "aspect_ratio": float(record.get("aspect_ratio", 1.0)),
                "density": float(record.get("density", 0.0)),
                "risk_level": str(record.get("risk_level", "medium")),
                "group_id": in_group,
                "duration_s": in_dur,
                "snapshot_path": keep_snap,
                "created_at": created_at,
            }
            store.conn.execute(
                """
                UPDATE anomalies
                SET capture_ts_ns = ?, lat = ?, lon = ?, classification = ?,
                    person_count = ?, aspect_ratio = ?, density = ?, risk_level = ?,
                    group_id = ?, duration_s = ?, snapshot_path = ?, created_at = ?
                WHERE id = ?
                """,
                (
                    row["capture_ts_ns"],
                    row["lat"],
                    row["lon"],
                    row["classification"],
                    row["person_count"],
                    row["aspect_ratio"],
                    row["density"],
                    row["risk_level"],
                    row["group_id"],
                    row["duration_s"],
                    row["snapshot_path"],
                    row["created_at"],
                    row["id"],
                ),
            )
            store.conn.commit()
            return row, True

        row = {
            "id": str(record["id"]),
            "session_id": session_id,
            "capture_ts_ns": in_ts,
            "lat": in_lat,
            "lon": in_lon,
            "classification": str(record["classification"]),
            "person_count": int(record.get("person_count", 0)),
            "aspect_ratio": float(record.get("aspect_ratio", 1.0)),
            "density": float(record.get("density", 0.0)),
            "risk_level": str(record.get("risk_level", "medium")),
            "group_id": in_group,
            "duration_s": in_dur,
            "snapshot_path": in_snap,
            "created_at": created_at,
        }
        store.conn.execute(
            """
            INSERT INTO anomalies (
                id, session_id, capture_ts_ns, lat, lon, classification,
                person_count, aspect_ratio, density, risk_level,
                group_id, duration_s, snapshot_path, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["id"],
                row["session_id"],
                row["capture_ts_ns"],
                row["lat"],
                row["lon"],
                row["classification"],
                row["person_count"],
                row["aspect_ratio"],
                row["density"],
                row["risk_level"],
                row["group_id"],
                row["duration_s"],
                row["snapshot_path"],
                row["created_at"],
            ),
        )
        store.conn.commit()
        return row, False


def clear_anomalies(store: DbStore, session_id: str) -> int:
    """Delete all stored anomaly pins for a flight session."""
    with store.lock:
        cur = store.conn.execute("DELETE FROM anomalies WHERE session_id = ?", (session_id,))
        store.conn.commit()
        return int(cur.rowcount or 0)


def list_anomalies(store: DbStore, session_id: str, limit: int = 100) -> list[dict[str, Any]]:
    """Return newest anomalies first with public snapshot URLs."""
    with store.lock:
        rows = store.conn.execute(
            """
            SELECT id, session_id, capture_ts_ns, lat, lon, classification,
                   person_count, aspect_ratio, density, risk_level,
                   group_id, duration_s, snapshot_path, created_at
            FROM anomalies
            WHERE session_id = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
    items = []
    for r in rows:
        item = dict(r)
        snap = item["snapshot_path"]
        item["snapshot_url"] = f"/api/snapshots/{Path(snap).name}" if snap else None
        items.append(item)
    return items


def save_mission(
    store: DbStore,
    mission_id: str,
    pattern: str,
    altitude_m: float,
    overlap_pct: float,
    polygon: list[dict[str, float]],
    waypoints: list[dict[str, Any]],
    status: str = "planned",
) -> None:
    """Save a generated coverage mission."""
    with store.lock:
        store.conn.execute(
            """
            INSERT INTO missions (
                id, pattern, altitude_m, overlap_pct, polygon_json, waypoints_json, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mission_id,
                pattern,
                altitude_m,
                overlap_pct,
                json.dumps(polygon),
                json.dumps(waypoints),
                status,
                _utc_now(),
            ),
        )
        store.conn.commit()


def get_mission(store: DbStore, mission_id: str) -> dict[str, Any] | None:
    """Fetch a mission by ID."""
    with store.lock:
        row = store.conn.execute("SELECT * FROM missions WHERE id = ?", (mission_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["polygon"] = json.loads(d.pop("polygon_json"))
    d["waypoints"] = json.loads(d.pop("waypoints_json"))
    return d


def update_mission_status(store: DbStore, mission_id: str, status: str) -> None:
    """Update a mission's upload/execution status."""
    with store.lock:
        store.conn.execute("UPDATE missions SET status = ? WHERE id = ?", (status, mission_id))
        store.conn.commit()


def list_missions(store: DbStore, limit: int = 20) -> list[dict[str, Any]]:
    """Return recent planned/uploaded missions."""
    with store.lock:
        rows = store.conn.execute(
            "SELECT * FROM missions ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["polygon"] = json.loads(d.pop("polygon_json"))
        d["waypoints"] = json.loads(d.pop("waypoints_json"))
        out.append(d)
    return out


def insert_slam_poses(
    store: DbStore, session_id: str, poses: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Insert a batch of timestamp-aligned ORB-SLAM3 poses in a single executemany transaction."""
    now = _utc_now()
    inserted: list[dict[str, Any]] = [
        {
            "session_id": session_id,
            "capture_ts_ns": int(p["capture_ts_ns"]),
            "lat": float(p["lat"]),
            "lon": float(p["lon"]),
            "x": float(p["x"]),
            "y": float(p["y"]),
            "z": float(p["z"]),
            "ate_m": float(p["ate_m"]) if p.get("ate_m") is not None else None,
            "tracking_state": str(p.get("tracking_state", "OK")),
            "created_at": now,
        }
        for p in poses
    ]
    with store.lock:
        _ensure_session_unlocked(store.conn, session_id)
        store.conn.executemany(
            """
            INSERT INTO slam_poses (
                session_id, capture_ts_ns, lat, lon, x, y, z, ate_m, tracking_state, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    row["session_id"],
                    row["capture_ts_ns"],
                    row["lat"],
                    row["lon"],
                    row["x"],
                    row["y"],
                    row["z"],
                    row["ate_m"],
                    row["tracking_state"],
                    row["created_at"],
                )
                for row in inserted
            ],
        )
        store.conn.commit()
    return inserted


def replace_slam_poses(
    store: DbStore, session_id: str, poses: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Atomically replace all ORB-SLAM3 poses for a session, deduplicated by capture_ts_ns."""
    now = _utc_now()
    dedup: dict[int, dict[str, Any]] = {}
    for p in poses:
        ts = int(p["capture_ts_ns"])
        dedup[ts] = {
            "session_id": session_id,
            "capture_ts_ns": ts,
            "lat": float(p["lat"]),
            "lon": float(p["lon"]),
            "x": float(p["x"]),
            "y": float(p["y"]),
            "z": float(p["z"]),
            "ate_m": float(p["ate_m"]) if p.get("ate_m") is not None else None,
            "tracking_state": str(p.get("tracking_state", "OK")),
            "created_at": now,
        }
    ordered = [dedup[ts] for ts in sorted(dedup)]
    with store.lock:
        _ensure_session_unlocked(store.conn, session_id)
        store.conn.execute("DELETE FROM slam_poses WHERE session_id = ?", (session_id,))
        store.conn.executemany(
            """
            INSERT INTO slam_poses (
                session_id, capture_ts_ns, lat, lon, x, y, z, ate_m, tracking_state, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    row["session_id"],
                    row["capture_ts_ns"],
                    row["lat"],
                    row["lon"],
                    row["x"],
                    row["y"],
                    row["z"],
                    row["ate_m"],
                    row["tracking_state"],
                    row["created_at"],
                )
                for row in ordered
            ],
        )
        store.conn.commit()
    return ordered


def list_slam_poses(store: DbStore, session_id: str, limit: int = 4000) -> list[dict[str, Any]]:
    """Return ORB-SLAM3 poses ordered by original frame capture timestamp."""
    with store.lock:
        rows = store.conn.execute(
            """
            SELECT session_id, capture_ts_ns, lat, lon, x, y, z, ate_m, tracking_state, created_at
            FROM slam_poses
            WHERE session_id = ?
            ORDER BY capture_ts_ns DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def list_all_slam_poses(
    store: DbStore, session_id: str, limit: int = 20000
) -> list[dict[str, Any]]:
    """Return up to limit ORB-SLAM3 poses ordered chronologically for evaluation reports."""
    return list_slam_poses(store, session_id, limit=limit)


def insert_chunk(
    store: DbStore,
    session_id: str,
    chunk_seq: int,
    video_path: str,
    sidecar_path: str,
    status: str = "queued",
) -> dict[str, Any]:
    """Record a received 5s clean video chunk + JSONL sidecar."""
    row = {
        "session_id": session_id,
        "chunk_seq": int(chunk_seq),
        "video_path": video_path,
        "sidecar_path": sidecar_path,
        "status": status,
        "created_at": _utc_now(),
    }
    with store.lock:
        _ensure_session_unlocked(store.conn, session_id)
        store.conn.execute(
            """
            INSERT INTO video_chunks (session_id, chunk_seq, video_path, sidecar_path, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                row["session_id"],
                row["chunk_seq"],
                row["video_path"],
                row["sidecar_path"],
                row["status"],
                row["created_at"],
            ),
        )
        store.conn.commit()
    return row


def list_chunks(store: DbStore, session_id: str) -> list[dict[str, Any]]:
    """Return all recorded video chunks for a flight session."""
    with store.lock:
        rows = store.conn.execute(
            """
            SELECT id, session_id, chunk_seq, video_path, sidecar_path, status, created_at
            FROM video_chunks
            WHERE session_id = ?
            ORDER BY chunk_seq ASC
            """,
            (session_id,),
        ).fetchall()
    return [dict(r) for r in rows]
