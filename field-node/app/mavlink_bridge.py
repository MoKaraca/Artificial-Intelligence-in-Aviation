"""Local MAVLink Bridge (SITL / real autopilot + deterministic simulator fallback)."""

from abc import ABC, abstractmethod
import math
import queue
import threading
import time
from typing import Any

from .config import FieldNodeConfig
from .safety_gate import validate_mission


class BaseMavlinkBridge(ABC):
    """Unified flight-controller bridge gated by the local MAVLink safety validator."""

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Whether autopilot telemetry is live."""

    @abstractmethod
    def get_telemetry(self) -> dict[str, Any]:
        """Return latest dict with lat, lon, baro_alt_m, heading_deg, speed_mps, battery_pct, mode."""

    @abstractmethod
    def upload_mission(self, waypoints: list[dict[str, Any]]) -> tuple[bool, str]:
        """Validate and upload mission waypoints to autopilot."""

    @abstractmethod
    def execute_command(self, action: str) -> tuple[bool, str]:
        """Execute immediate flight-mode override: hold | rtl | land | resume."""

    @abstractmethod
    def get_geofence(self) -> dict[str, Any]:
        """Return active geofence configuration snapshot."""

    @abstractmethod
    def update_geofence(
        self,
        *,
        center_lat: float | None = None,
        center_lon: float | None = None,
        radius_m: float | None = None,
        mode: str | None = None,
        max_altitude_m: float | None = None,
    ) -> dict[str, Any]:
        """Update active geofence configuration at runtime and return new snapshot."""

    def close(self) -> None:
        """Clean up transport resources."""


class SimMavlinkBridge(BaseMavlinkBridge):
    """Physics-lite local FC simulator executing waypoints + HOLD/RTL/LAND."""

    def __init__(self, cfg: FieldNodeConfig) -> None:
        self._cfg = cfg
        self._home_lat = cfg.geofence_center_lat
        self._home_lon = cfg.geofence_center_lon
        self._lat = self._home_lat
        self._lon = self._home_lon
        self._alt = 9.5
        self._hdg = 0.0
        self._speed = 0.0
        self._battery = 96.0
        self._mode = "STANDBY"
        self._waypoints: list[dict[str, Any]] = []
        self._wp_idx = 0
        self._last_step_t = time.monotonic()
        self._gf_lock = threading.Lock()
        self._gf_mode = (getattr(cfg, "geofence_mode", "drone") or "drone").strip().lower()
        if self._gf_mode not in ("drone", "fixed"):
            self._gf_mode = "drone"
        self._gf_center_lat = float(cfg.geofence_center_lat)
        self._gf_center_lon = float(cfg.geofence_center_lon)
        self._gf_radius_m = float(cfg.geofence_radius_m)
        self._max_altitude_m = float(cfg.max_altitude_m)

    @property
    def is_connected(self) -> bool:
        return True

    def _step(self) -> None:
        now = time.monotonic()
        dt = min(1.0, max(0.05, now - self._last_step_t))
        self._last_step_t = now
        self._battery = max(15.0, self._battery - dt * 0.02)

        if self._mode == "HOLD":
            self._speed = 0.0
        elif self._mode == "LAND":
            self._alt = max(0.0, self._alt - 1.5 * dt)
            self._speed = 0.0
        elif self._mode == "RTL":
            dlat = self._home_lat - self._lat
            dlon = self._home_lon - self._lon
            dist = math.hypot(dlat, dlon)
            if dist < 0.00002:
                self._lat, self._lon = self._home_lat, self._home_lon
                self._speed = 0.0
            else:
                frac = min(1.0, (0.00005 * dt) / dist)
                self._lat += dlat * frac
                self._lon += dlon * frac
                self._hdg = (math.degrees(math.atan2(dlon, dlat)) + 360.0) % 360.0
                self._speed = 4.0
        elif self._mode == "AUTO" and self._waypoints:
            if self._wp_idx >= len(self._waypoints):
                self._mode = "HOLD"
                self._speed = 0.0
            else:
                wp = self._waypoints[self._wp_idx]
                tlat = float(wp["lat"])
                tlon = float(wp["lon"])
                talt = float(wp["alt_m"])
                dlat = tlat - self._lat
                dlon = tlon - self._lon
                dist = math.hypot(dlat, dlon)
                if dist < 0.000025:
                    self._lat, self._lon, self._alt = tlat, tlon, talt
                    self._wp_idx += 1
                    if self._wp_idx >= len(self._waypoints):
                        self._mode = "HOLD"
                        self._speed = 0.0
                    else:
                        self._speed = 3.4
                else:
                    frac = min(1.0, (0.000045 * dt) / dist)
                    self._lat += dlat * frac
                    self._lon += dlon * frac
                    self._alt += (talt - self._alt) * frac
                    self._hdg = (math.degrees(math.atan2(dlon, dlat)) + 360.0) % 360.0
                    self._speed = 3.4
        else:
            self._speed = 0.0

    def get_telemetry(self) -> dict[str, Any]:
        self._step()
        return {
            "lat": round(self._lat, 7),
            "lon": round(self._lon, 7),
            "baro_alt_m": round(self._alt, 2),
            "heading_deg": round(self._hdg, 1),
            "speed_mps": round(self._speed, 2),
            "battery_pct": round(self._battery, 1),
            "mode": self._mode,
        }

    def get_geofence(self) -> dict[str, Any]:
        with self._gf_lock:
            return {
                "mode": self._gf_mode,
                "center_lat": self._gf_center_lat,
                "center_lon": self._gf_center_lon,
                "radius_m": self._gf_radius_m,
                "max_altitude_m": self._max_altitude_m,
            }

    def update_geofence(
        self,
        *,
        center_lat: float | None = None,
        center_lon: float | None = None,
        radius_m: float | None = None,
        mode: str | None = None,
        max_altitude_m: float | None = None,
    ) -> dict[str, Any]:
        with self._gf_lock:
            if center_lat is not None:
                self._gf_center_lat = float(center_lat)
            if center_lon is not None:
                self._gf_center_lon = float(center_lon)
            if radius_m is not None:
                self._gf_radius_m = max(0.0, float(radius_m))
            if mode is not None:
                self._gf_mode = str(mode).strip().lower()
            if max_altitude_m is not None:
                self._max_altitude_m = float(max_altitude_m)
            return {
                "mode": self._gf_mode,
                "center_lat": self._gf_center_lat,
                "center_lon": self._gf_center_lon,
                "radius_m": self._gf_radius_m,
                "max_altitude_m": self._max_altitude_m,
            }

    def upload_mission(self, waypoints: list[dict[str, Any]]) -> tuple[bool, str]:
        with self._gf_lock:
            gf_mode = self._gf_mode
            c_lat = self._gf_center_lat
            c_lon = self._gf_center_lon
            rad = self._gf_radius_m
            max_alt = self._max_altitude_m
        if gf_mode == "drone" and (self._lat != 0.0 or self._lon != 0.0):
            c_lat, c_lon = self._lat, self._lon
        ok, reason = validate_mission(
            waypoints,
            max_alt_m=max_alt,
            center_lat=c_lat,
            center_lon=c_lon,
            radius_m=rad,
        )
        if not ok:
            return False, reason
        self._waypoints = list(waypoints)
        self._wp_idx = 0
        self._mode = "AUTO"
        return True, f"{reason} — uploaded to SimFC"

    def execute_command(self, action: str) -> tuple[bool, str]:
        act = action.lower()
        if act == "hold":
            self._mode = "HOLD"
            self._speed = 0.0
            return True, "UAV holding position (LOITER)"
        if act == "rtl":
            self._waypoints = []
            self._mode = "RTL"
            return True, "Returning to launch (Orta Bahce home)"
        if act == "land":
            self._waypoints = []
            self._mode = "LAND"
            self._speed = 0.0
            return True, "Immediate controlled landing initiated"
        if act == "resume":
            self._mode = (
                "AUTO" if (self._waypoints and self._wp_idx < len(self._waypoints)) else "STANDBY"
            )
            return True, f"Resumed flight in {self._mode}"
        return False, f"Unsupported action: {action}"


class PyMavlinkBridge(BaseMavlinkBridge):
    """Production pymavlink bridge for ArduPilot SiK/UDP links with proper mission handshake."""

    _HEARTBEAT_TIMEOUT_S = 5.0
    _STREAM_REFRESH_S = 10.0

    def __init__(
        self,
        cfg: FieldNodeConfig,
        conn: Any = None,
        mavutil_mod: Any = None,
        mission_step_timeout_s: float = 2.5,
    ) -> None:
        if mavutil_mod is None:
            from pymavlink import mavutil as _mavutil

            self._mavutil = _mavutil
        else:
            self._mavutil = mavutil_mod

        self._cfg = cfg
        self._lock = threading.Lock()
        self._mission_lock = threading.Lock()
        self._mission_rx_queue: queue.Queue[Any] = queue.Queue()
        self._stop = threading.Event()
        self._mission_step_timeout_s = max(0.2, float(mission_step_timeout_s))

        self._target_system = 0
        self._target_component = 0
        self._last_heartbeat_t = 0.0
        self._last_global_pos_t = 0.0
        self._last_stream_req_t = 0.0
        self._gps_fix_type = 0
        self._last_statustext = ""
        self._last_statustext_t = 0.0
        self._gf_mode = (getattr(cfg, "geofence_mode", "drone") or "drone").strip().lower()
        if self._gf_mode not in ("drone", "fixed"):
            self._gf_mode = "drone"
        self._gf_center_lat = float(cfg.geofence_center_lat)
        self._gf_center_lon = float(cfg.geofence_center_lon)
        self._gf_radius_m = float(cfg.geofence_radius_m)
        self._max_altitude_m = float(cfg.max_altitude_m)
        self._state: dict[str, Any] = {
            "lat": 0.0,
            "lon": 0.0,
            "baro_alt_m": 0.0,
            "heading_deg": 0.0,
            "speed_mps": 0.0,
            "battery_pct": 0.0,
            "mode": "DISCONNECTED",
            "gps_fix_type": 0,
        }

        self._conn = conn
        if self._conn is None:
            self._conn = self._open_connection()

        self._reader_thread = threading.Thread(
            target=self._reader_loop, name="mavlink-rx", daemon=True
        )
        self._hb_thread = threading.Thread(
            target=self._gcs_heartbeat_loop, name="mavlink-gcs-hb", daemon=True
        )
        self._reader_thread.start()
        self._hb_thread.start()
        print(f"[mavlink] PyMavlinkBridge started for {cfg.mavlink_uri} (waiting for autopilot heartbeat)")

    def _open_connection(self) -> Any | None:
        try:
            conn = self._mavutil.mavlink_connection(self._cfg.mavlink_uri, autoreconnect=True)
            print(f"[mavlink] Opened transport {self._cfg.mavlink_uri}")
            return conn
        except Exception as exc:
            print(f"[mavlink] Transport open failed for {self._cfg.mavlink_uri} ({exc}); will retry...")
            return None

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return (
                self._last_heartbeat_t > 0.0
                and (time.monotonic() - self._last_heartbeat_t) <= self._HEARTBEAT_TIMEOUT_S
            )

    def _request_telemetry_streams(self, conn: Any, target_sys: int, target_comp: int) -> None:
        """Ask ArduPilot for 4 Hz position, attitude/HUD, battery, and GPS fix messages."""
        mavlink_mod = self._mavutil.mavlink
        try:
            stream_all = getattr(mavlink_mod, "MAV_DATA_STREAM_ALL", 0)
            conn.mav.request_data_stream_send(target_sys, target_comp, stream_all, 4, 1)
        except Exception:
            pass

        cmd_interval = getattr(mavlink_mod, "MAV_CMD_SET_MESSAGE_INTERVAL", 511)
        for msg_id in (33, 74, 1, 24):  # GLOBAL_POSITION_INT, VFR_HUD, SYS_STATUS, GPS_RAW_INT
            try:
                conn.mav.command_long_send(
                    target_sys,
                    target_comp,
                    cmd_interval,
                    0,
                    msg_id,
                    250000,  # 4 Hz (250 ms)
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            except Exception:
                pass

    def _gcs_heartbeat_loop(self) -> None:
        """Send 1 Hz GCS HEARTBEAT so udpout peers (e.g. Windows Serial<->UDP bridge) learn our return addr."""
        mav_type_gcs = getattr(self._mavutil.mavlink, "MAV_TYPE_GCS", 6)
        mav_auto_invalid = getattr(self._mavutil.mavlink, "MAV_AUTOPILOT_INVALID", 8)
        while not self._stop.is_set():
            conn = self._conn
            if conn is not None:
                try:
                    conn.mav.heartbeat_send(mav_type_gcs, mav_auto_invalid, 0, 0, 0)
                except Exception:
                    pass
            self._stop.wait(1.0)

    def _reader_loop(self) -> None:
        mav_type_gcs = getattr(self._mavutil.mavlink, "MAV_TYPE_GCS", 6)
        while not self._stop.is_set():
            if self._conn is None:
                self._conn = self._open_connection()
                if self._conn is None:
                    self._stop.wait(2.0)
                    continue

            try:
                msg = self._conn.recv_match(blocking=True, timeout=0.5)
            except Exception as exc:
                print(f"[mavlink] recv_match error ({exc}); reconnecting...")
                self._conn = None
                self._stop.wait(1.0)
                continue

            if msg is None:
                now = time.monotonic()
                with self._lock:
                    if (
                        self._last_heartbeat_t > 0.0
                        and (now - self._last_heartbeat_t) > self._HEARTBEAT_TIMEOUT_S
                    ):
                        self._state["mode"] = "DISCONNECTED"
                continue

            mtype = msg.get_type()
            if mtype == "BAD_DATA":
                continue

            if mtype in ("MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK"):
                self._mission_rx_queue.put(msg)
                continue

            now = time.monotonic()
            request_streams_args: tuple[int, int] | None = None
            status_log: str | None = None
            hb_log: str | None = None
            with self._lock:
                if mtype == "HEARTBEAT":
                    if int(getattr(msg, "type", -1)) == mav_type_gcs:
                        continue
                    was_stale = (
                        self._last_heartbeat_t <= 0.0
                        or (now - self._last_heartbeat_t) > self._HEARTBEAT_TIMEOUT_S
                    )
                    self._last_heartbeat_t = now
                    src_sys = msg.get_srcSystem() if hasattr(msg, "get_srcSystem") else 0
                    src_comp = msg.get_srcComponent() if hasattr(msg, "get_srcComponent") else 0
                    if src_sys:
                        self._target_system = int(src_sys)
                    if src_comp:
                        self._target_component = int(src_comp)
                    mode_str = self._mavutil.mode_string_v10(msg)
                    if mode_str:
                        self._state["mode"] = mode_str
                    if was_stale:
                        hb_log = (
                            f"[mavlink] Autopilot HEARTBEAT connected: "
                            f"sys={self._target_system} comp={self._target_component} mode={self._state['mode']}"
                        )
                    no_recent_pos = (
                        self._last_global_pos_t <= 0.0
                        or (now - self._last_global_pos_t) >= self._STREAM_REFRESH_S
                    )
                    if self._target_system > 0 and (
                        was_stale
                        or (no_recent_pos and (now - self._last_stream_req_t) >= self._STREAM_REFRESH_S)
                    ):
                        self._last_stream_req_t = now
                        request_streams_args = (self._target_system, self._target_component)
                elif mtype == "STATUSTEXT":
                    text = str(getattr(msg, "text", "")).strip()
                    if text:
                        self._last_statustext = text
                        self._last_statustext_t = now
                        status_log = f"[mavlink:status] {text}"
                elif mtype == "GPS_RAW_INT":
                    fix_type = int(getattr(msg, "fix_type", 0))
                    self._gps_fix_type = fix_type
                    self._state["gps_fix_type"] = fix_type
                    if fix_type < 3:
                        self._state["lat"] = 0.0
                        self._state["lon"] = 0.0
                elif mtype == "GLOBAL_POSITION_INT":
                    self._last_global_pos_t = now
                    self._state["baro_alt_m"] = round(msg.relative_alt / 1000.0, 2)
                    if msg.hdg != 65535:
                        self._state["heading_deg"] = round(msg.hdg / 100.0, 1)
                    if self._gps_fix_type >= 3:
                        self._state["lat"] = round(msg.lat / 1e7, 7)
                        self._state["lon"] = round(msg.lon / 1e7, 7)
                    else:
                        self._state["lat"] = 0.0
                        self._state["lon"] = 0.0
                elif mtype == "VFR_HUD":
                    self._state["speed_mps"] = round(float(msg.groundspeed), 2)
                elif mtype == "SYS_STATUS" and msg.battery_remaining >= 0:
                    self._state["battery_pct"] = float(msg.battery_remaining)

            if hb_log is not None:
                print(hb_log)
            if status_log is not None:
                print(status_log)
            if request_streams_args is not None and self._conn is not None:
                self._request_telemetry_streams(self._conn, *request_streams_args)

    def get_telemetry(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self._state)
            if (
                self._last_heartbeat_t <= 0.0
                or (time.monotonic() - self._last_heartbeat_t) > self._HEARTBEAT_TIMEOUT_S
            ):
                out["mode"] = "DISCONNECTED"
            if self._gps_fix_type < 3:
                out["lat"] = 0.0
                out["lon"] = 0.0
            return out

    def _drain_mission_queue(self) -> None:
        while True:
            try:
                self._mission_rx_queue.get_nowait()
            except queue.Empty:
                break

    def get_geofence(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mode": self._gf_mode,
                "center_lat": self._gf_center_lat,
                "center_lon": self._gf_center_lon,
                "radius_m": self._gf_radius_m,
                "max_altitude_m": self._max_altitude_m,
            }

    def update_geofence(
        self,
        *,
        center_lat: float | None = None,
        center_lon: float | None = None,
        radius_m: float | None = None,
        mode: str | None = None,
        max_altitude_m: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if center_lat is not None:
                self._gf_center_lat = float(center_lat)
            if center_lon is not None:
                self._gf_center_lon = float(center_lon)
            if radius_m is not None:
                self._gf_radius_m = max(0.0, float(radius_m))
            if mode is not None:
                self._gf_mode = str(mode).strip().lower()
            if max_altitude_m is not None:
                self._max_altitude_m = float(max_altitude_m)
            return {
                "mode": self._gf_mode,
                "center_lat": self._gf_center_lat,
                "center_lon": self._gf_center_lon,
                "radius_m": self._gf_radius_m,
                "max_altitude_m": self._max_altitude_m,
            }

    def upload_mission(self, waypoints: list[dict[str, Any]]) -> tuple[bool, str]:
        with self._lock:
            gf_mode = self._gf_mode
            c_lat = self._gf_center_lat
            c_lon = self._gf_center_lon
            rad = self._gf_radius_m
            max_alt = self._max_altitude_m
            gps_fix_now = self._gps_fix_type
            cur_lat_now = float(self._state["lat"])
            cur_lon_now = float(self._state["lon"])
        if gf_mode == "drone" and gps_fix_now >= 3 and (cur_lat_now != 0.0 or cur_lon_now != 0.0):
            c_lat, c_lon = cur_lat_now, cur_lon_now
        ok, reason = validate_mission(
            waypoints,
            max_alt_m=max_alt,
            center_lat=c_lat,
            center_lon=c_lon,
            radius_m=rad,
        )
        if not ok:
            return False, reason

        conn = self._conn
        with self._lock:
            connected = (
                conn is not None
                and self._last_heartbeat_t > 0.0
                and (time.monotonic() - self._last_heartbeat_t) <= self._HEARTBEAT_TIMEOUT_S
                and self._target_system > 0
            )
            target_sys = self._target_system
            target_comp = self._target_component
            gps_fix = self._gps_fix_type
            cur_lat = float(self._state["lat"])
            cur_lon = float(self._state["lon"])

        if not connected or conn is None:
            return False, "Autopilot not connected (no heartbeat)"

        # ArduPilot seq=0 is always the Home placeholder
        if gps_fix >= 3 and (cur_lat != 0.0 or cur_lon != 0.0):
            home = (cur_lat, cur_lon, 0.0)
        else:
            home = (float(waypoints[0]["lat"]), float(waypoints[0]["lon"]), 0.0)

        items: list[tuple[float, float, float]] = [home] + [
            (float(wp["lat"]), float(wp["lon"]), float(wp["alt_m"])) for wp in waypoints
        ]

        mavlink_mod = self._mavutil.mavlink
        frame_rel = getattr(mavlink_mod, "MAV_FRAME_GLOBAL_RELATIVE_ALT_INT", 6)
        cmd_wp = getattr(mavlink_mod, "MAV_CMD_NAV_WAYPOINT", 16)
        mission_accepted = getattr(mavlink_mod, "MAV_MISSION_ACCEPTED", 0)

        with self._mission_lock:
            try:
                self._drain_mission_queue()
                conn.mav.mission_clear_all_send(target_sys, target_comp)
                # Tolerate optional MISSION_ACK for clear_all
                try:
                    self._mission_rx_queue.get(timeout=0.5)
                except queue.Empty:
                    pass

                self._drain_mission_queue()
                try:
                    conn.mav.mission_count_send(target_sys, target_comp, len(items), 0)
                except TypeError:
                    conn.mav.mission_count_send(target_sys, target_comp, len(items))

                timeouts = 0
                while True:
                    try:
                        msg = self._mission_rx_queue.get(timeout=self._mission_step_timeout_s)
                        timeouts = 0
                    except queue.Empty:
                        timeouts += 1
                        if timeouts >= 3:
                            return (
                                False,
                                f"MAVLink mission upload timed out waiting for autopilot ({timeouts} retries)",
                            )
                        continue

                    mtype = msg.get_type()
                    if mtype in ("MISSION_REQUEST_INT", "MISSION_REQUEST"):
                        seq = int(getattr(msg, "seq", -1))
                        if seq < 0 or seq >= len(items):
                            return False, f"Autopilot requested invalid mission seq={seq}"
                        lat, lon, alt_m = items[seq]
                        conn.mav.mission_item_int_send(
                            target_sys,
                            target_comp,
                            seq,
                            frame_rel,
                            cmd_wp,
                            0,
                            1,
                            0,
                            0,
                            0,
                            0,
                            int(round(lat * 1e7)),
                            int(round(lon * 1e7)),
                            float(alt_m),
                        )
                    elif mtype == "MISSION_ACK":
                        ack_type = int(getattr(msg, "type", -1))
                        if ack_type == mission_accepted:
                            return (
                                True,
                                f"Uploaded {len(waypoints)} WPs to ArduPilot (pilot switches to AUTO on RC)",
                            )
                        return False, f"ArduPilot rejected mission: ack={ack_type}"
            except Exception as exc:
                return False, f"MAVLink mission upload error: {exc}"

    def execute_command(self, action: str) -> tuple[bool, str]:
        mode_map = {"hold": "LOITER", "rtl": "RTL", "land": "LAND", "resume": "AUTO"}
        target_mode = mode_map.get(action.lower())
        if not target_mode:
            return False, f"Unsupported action: {action}"

        conn = self._conn
        if conn is None or not self.is_connected:
            return False, "Autopilot not connected (no heartbeat)"

        try:
            mapping = conn.mode_mapping()
            if not mapping or target_mode not in mapping:
                return False, f"Autopilot does not advertise mode {target_mode}"
            conn.set_mode(mapping[target_mode])

            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                with self._lock:
                    cur_mode = str(self._state.get("mode", "")).upper()
                if cur_mode == target_mode:
                    return True, f"Mode confirmed -> {target_mode}"
                time.sleep(0.05)

            with self._lock:
                cur_mode = str(self._state.get("mode", ""))
                st_text = self._last_statustext
                st_age = time.monotonic() - self._last_statustext_t
            detail = f" (FC: {st_text})" if (st_text and st_age <= 2.0) else ""
            return False, f"Sent mode {target_mode}, autopilot still reports {cur_mode}{detail}"
        except Exception as exc:
            return False, f"MAVLink mode error: {exc}"

    def close(self) -> None:
        self._stop.set()
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass


def create_mavlink_bridge(cfg: FieldNodeConfig) -> BaseMavlinkBridge:
    """Create configured MAVLink bridge; never silently falls back to SimMavlinkBridge."""
    if cfg.mavlink_uri.lower() == "sim":
        return SimMavlinkBridge(cfg)
    return PyMavlinkBridge(cfg)
