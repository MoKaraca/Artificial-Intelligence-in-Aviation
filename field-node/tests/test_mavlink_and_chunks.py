"""Unit tests for SimMavlinkBridge flight overrides and 5s chunk spooler."""

from dataclasses import replace
import json
from pathlib import Path
import queue
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.chunk_uploader import ChunkSpooler  # noqa: E402
from app.config import load_config  # noqa: E402
from app.main import apply_geofence_config_update  # noqa: E402
from app.mavlink_bridge import PyMavlinkBridge, SimMavlinkBridge, create_mavlink_bridge  # noqa: E402


def test_sim_mavlink_mission_and_overrides():
    cfg = load_config()
    bridge = SimMavlinkBridge(cfg)

    # Idle drone stays stationary in STANDBY at home coordinates
    t0 = bridge.get_telemetry()
    time.sleep(0.08)
    t1 = bridge.get_telemetry()
    assert t0["mode"] == "STANDBY"
    assert t0["speed_mps"] == 0.0
    assert t0["lat"] == round(cfg.geofence_center_lat, 7)
    assert t0["lon"] == round(cfg.geofence_center_lon, 7)
    assert (t1["lat"], t1["lon"], t1["speed_mps"], t1["mode"]) == (
        t0["lat"],
        t0["lon"],
        0.0,
        "STANDBY",
    )

    # Unsafe >100m mission must be rejected
    ok_bad, _ = bridge.upload_mission([{"seq": 0, "lat": 41.0255, "lon": 28.8895, "alt_m": 120.0}])
    assert ok_bad is False

    # Valid mission transitions to AUTO, flies once, then transitions to HOLD
    ok_good, _ = bridge.upload_mission([{"seq": 0, "lat": 41.0255, "lon": 28.8895, "alt_m": 35.0}])
    assert ok_good is True
    assert bridge._mode == "AUTO"
    t_done = bridge.get_telemetry()
    assert t_done["mode"] == "HOLD"
    assert t_done["speed_mps"] == 0.0
    assert t_done["baro_alt_m"] == 35.0

    # HOLD, RTL, LAND overrides
    assert bridge.execute_command("hold")[0] is True
    t_hold = bridge.get_telemetry()
    assert t_hold["mode"] == "HOLD"
    assert t_hold["speed_mps"] == 0.0

    assert bridge.execute_command("rtl")[0] is True
    assert bridge.get_telemetry()["mode"] == "RTL"

    assert bridge.execute_command("land")[0] is True
    t_land = bridge.get_telemetry()
    assert t_land["mode"] == "LAND"
    assert t_land["baro_alt_m"] <= 35.0


def test_chunk_spooler_writes_mp4_and_jsonl_sidecar(tmp_path: Path):
    spooler = ChunkSpooler(
        spool_dir=tmp_path,
        session_id="test-sess",
        fps=5,
        width=320,
        height=240,
        chunk_duration_s=1.0,  # 5 frames per chunk
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    telem = {"lat": 41.0255, "lon": 28.8895, "baro_alt_m": 9.2}

    finalized = None
    for idx in range(5):
        finalized = spooler.add_frame(frame, idx, 1796000000000 + idx * 1000, telem)

    assert finalized is not None
    video_path, sidecar_path, seq = finalized
    assert seq == 0
    assert video_path.is_file()
    assert video_path.stat().st_size > 100
    assert sidecar_path.is_file()

    lines = [json.loads(line) for line in sidecar_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 5
    assert lines[0]["frame_idx"] == 0
    assert lines[0]["capture_ts_ns"] == 1796000000000
    assert len(spooler.flush_ready_pairs()) == 1
    spooler.close()


def test_chunk_spooler_wall_clock_finalization(tmp_path: Path):
    spooler = ChunkSpooler(
        spool_dir=tmp_path,
        session_id="wall-sess",
        fps=100,
        width=160,
        height=120,
        chunk_duration_s=0.25,  # _frames_per_chunk = 25, should finalize early at 10 frames via wall clock
    )
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    telem = {"lat": 41.0255, "lon": 28.8895, "baro_alt_m": 15.0}

    for idx in range(9):
        assert spooler.add_frame(frame, idx, 1800000000000 + idx * 1000, telem) is None

    time.sleep(0.30)
    finalized = spooler.add_frame(frame, 9, 1800000009000, telem)
    assert finalized is not None
    video_path, sidecar_path, seq = finalized
    assert seq == 0
    assert video_path.is_file() and sidecar_path.is_file()
    spooler.close()


def test_chunk_spooler_resizes_and_prunes_backlog(tmp_path: Path):
    spooler = ChunkSpooler(
        spool_dir=tmp_path,
        session_id="prune-sess",
        fps=5,
        width=640,
        height=360,
        chunk_duration_s=1.0,  # 5 frames per chunk
        max_queued_chunks=2,
    )
    frame_1080p = np.zeros((1080, 1920, 3), dtype=np.uint8)
    telem = {"lat": 41.0255, "lon": 28.8895, "baro_alt_m": 15.0}

    for idx in range(20):  # 4 complete chunks -> prune oldest down to 2
        spooler.add_frame(frame_1080p, idx, 1800000000000 + idx * 1000, telem)

    pairs = spooler.flush_ready_pairs()
    assert len(pairs) == 2
    assert [seq for _, _, seq in pairs] == [2, 3]
    for video_path, sidecar_path, _ in pairs:
        assert video_path.is_file() and video_path.stat().st_size > 100
        assert sidecar_path.is_file()
    spooler.close()


class _FakeMsg:
    def __init__(self, mtype: str, src_sys: int = 1, src_comp: int = 1, **attrs: Any) -> None:
        self._mtype = mtype
        self._src_sys = src_sys
        self._src_comp = src_comp
        for k, v in attrs.items():
            setattr(self, k, v)

    def get_type(self) -> str:
        return self._mtype

    def get_srcSystem(self) -> int:
        return self._src_sys

    def get_srcComponent(self) -> int:
        return self._src_comp


class _FakeMav:
    def __init__(self, parent: "_FakeMavConn") -> None:
        self._parent = parent

    def heartbeat_send(self, *args: Any) -> None:
        self._parent.sent.append(("HEARTBEAT", args))

    def request_data_stream_send(self, *args: Any) -> None:
        self._parent.sent.append(("REQUEST_DATA_STREAM", args))

    def command_long_send(self, *args: Any) -> None:
        self._parent.sent.append(("COMMAND_LONG", args))

    def mission_clear_all_send(self, *args: Any) -> None:
        self._parent.sent.append(("MISSION_CLEAR_ALL", args))

    def mission_count_send(self, *args: Any) -> None:
        self._parent.sent.append(("MISSION_COUNT", args))
        count = int(args[2])
        self._parent.expected_count = count
        if self._parent.auto_handshake:
            self._parent.rx.put(_FakeMsg("MISSION_REQUEST_INT", seq=0))

    def mission_item_int_send(self, *args: Any) -> None:
        self._parent.sent.append(("MISSION_ITEM_INT", args))
        seq = int(args[2])
        if self._parent.auto_handshake:
            if seq + 1 < self._parent.expected_count:
                self._parent.rx.put(_FakeMsg("MISSION_REQUEST_INT", seq=seq + 1))
            else:
                self._parent.rx.put(_FakeMsg("MISSION_ACK", type=self._parent.ack_code))


class _FakeMavConn:
    def __init__(self, auto_handshake: bool = True, ack_code: int = 0) -> None:
        self.rx: queue.Queue[_FakeMsg] = queue.Queue()
        self.sent: list[tuple[str, tuple[Any, ...]]] = []
        self.mav = _FakeMav(self)
        self.auto_handshake = auto_handshake
        self.ack_code = ack_code
        self.expected_count = 0
        self.current_mode = "STABILIZE"
        self.set_mode_calls: list[int] = []
        self.closed = False

    def recv_match(self, blocking: bool = True, timeout: float = 0.5) -> _FakeMsg | None:
        try:
            return self.rx.get(timeout=timeout if blocking else 0.0)
        except queue.Empty:
            return None

    def mode_mapping(self) -> dict[str, int]:
        return {"STABILIZE": 0, "AUTO": 3, "LOITER": 5, "RTL": 6, "LAND": 9}

    def set_mode(self, mode_id: int) -> None:
        self.set_mode_calls.append(mode_id)
        inv = {v: k for k, v in self.mode_mapping().items()}
        if mode_id in inv:
            self.current_mode = inv[mode_id]
            self.rx.put(_FakeMsg("HEARTBEAT", type=2, mode=self.current_mode))

    def close(self) -> None:
        self.closed = True


def _fake_mavutil(conn: _FakeMavConn) -> Any:
    mavlink_consts = SimpleNamespace(
        MAV_TYPE_GCS=6,
        MAV_AUTOPILOT_INVALID=8,
        MAV_DATA_STREAM_ALL=0,
        MAV_CMD_SET_MESSAGE_INTERVAL=511,
        MAV_FRAME_GLOBAL_RELATIVE_ALT_INT=6,
        MAV_CMD_NAV_WAYPOINT=16,
        MAV_MISSION_ACCEPTED=0,
    )
    return SimpleNamespace(
        mavlink=mavlink_consts,
        mavlink_connection=lambda uri, autoreconnect=True: conn,
        mode_string_v10=lambda msg: str(getattr(msg, "mode", "")),
    )


def _wait_until(pred, timeout_s: float = 1.5) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_pymavlink_mission_upload_handshake_seq0_home_and_no_auto_arm():
    cfg = replace(load_config(), max_altitude_m=100.0, geofence_radius_m=250.0)
    conn = _FakeMavConn(auto_handshake=True, ack_code=0)
    bridge = PyMavlinkBridge(cfg, conn=conn, mavutil_mod=_fake_mavutil(conn), mission_step_timeout_s=0.5)
    try:
        conn.rx.put(_FakeMsg("HEARTBEAT", type=2, mode="LOITER"))
        conn.rx.put(_FakeMsg("GPS_RAW_INT", fix_type=3))
        conn.rx.put(
            _FakeMsg(
                "GLOBAL_POSITION_INT",
                lat=int(41.0255 * 1e7),
                lon=int(28.8895 * 1e7),
                relative_alt=0,
                hdg=9000,
            )
        )
        assert _wait_until(lambda: bridge.is_connected and bridge.get_telemetry()["lat"] != 0.0)

        # Reject altitude > MAX_ALTITUDE_M (100m)
        ok_hi, _ = bridge.upload_mission([{"lat": 41.0255, "lon": 28.8895, "alt_m": 120.0}])
        assert ok_hi is False

        # Reject outside geofence (250m)
        ok_far, _ = bridge.upload_mission([{"lat": 41.0355, "lon": 28.8895, "alt_m": 10.0}])
        assert ok_far is False

        # Valid 2-WP upload -> seq=0 Home + WP1 + WP2 (MISSION_COUNT=3)
        wps = [
            {"lat": 41.0256, "lon": 28.8896, "alt_m": 15.0},
            {"lat": 41.0257, "lon": 28.8897, "alt_m": 25.0},
        ]
        ok, msg = bridge.upload_mission(wps)
        assert ok is True
        assert "AUTO on RC" in msg

        counts = [args for name, args in conn.sent if name == "MISSION_COUNT"]
        assert counts[-1][2] == 3
        items = [args for name, args in conn.sent if name == "MISSION_ITEM_INT"]
        assert len(items) == 3
        assert items[0][2] == 0 and items[0][13] == 0.0  # Home placeholder alt=0
        assert items[1][2] == 1 and items[1][11] == int(round(41.0256 * 1e7)) and items[1][13] == 15.0
        assert items[2][2] == 2 and items[2][12] == int(round(28.8897 * 1e7)) and items[2][13] == 25.0

        # NEVER send AUTO or ARM during upload_mission
        assert conn.set_mode_calls == []
        cmd_longs = [args for name, args in conn.sent if name == "COMMAND_LONG"]
        assert all(args[2] != 400 for args in cmd_longs)  # MAV_CMD_COMPONENT_ARM_DISARM = 400

        # Non-zero MISSION_ACK must return failure
        conn.ack_code = 4  # MAV_MISSION_ERROR / rejected
        ok_rej, rej_msg = bridge.upload_mission(wps)
        assert ok_rej is False
        assert "ack=4" in rej_msg
    finally:
        bridge.close()


def test_pymavlink_gps_fix_hygiene():
    cfg = load_config()
    conn = _FakeMavConn()
    bridge = PyMavlinkBridge(cfg, conn=conn, mavutil_mod=_fake_mavutil(conn), mission_step_timeout_s=0.5)
    try:
        conn.rx.put(_FakeMsg("HEARTBEAT", type=2, mode="STABILIZE"))
        conn.rx.put(_FakeMsg("GPS_RAW_INT", fix_type=2))
        conn.rx.put(
            _FakeMsg(
                "GLOBAL_POSITION_INT",
                lat=int(41.0255 * 1e7),
                lon=int(28.8895 * 1e7),
                relative_alt=5000,
                hdg=18000,
            )
        )
        assert _wait_until(lambda: bridge.get_telemetry()["gps_fix_type"] == 2)
        t_no_fix = bridge.get_telemetry()
        assert t_no_fix["lat"] == 0.0
        assert t_no_fix["lon"] == 0.0
        assert t_no_fix["baro_alt_m"] == 5.0

        conn.rx.put(_FakeMsg("GPS_RAW_INT", fix_type=3))
        conn.rx.put(
            _FakeMsg(
                "GLOBAL_POSITION_INT",
                lat=int(41.0255123 * 1e7),
                lon=int(28.8895456 * 1e7),
                relative_alt=12000,
                hdg=18000,
            )
        )
        assert _wait_until(lambda: bridge.get_telemetry()["lat"] != 0.0)
        t_fix = bridge.get_telemetry()
        assert abs(t_fix["lat"] - 41.0255123) < 1e-6
        assert abs(t_fix["lon"] - 28.8895456) < 1e-6
    finally:
        bridge.close()


def test_pymavlink_execute_command_and_no_sim_fallback():
    cfg = replace(load_config(), mavlink_uri="udpout:127.0.0.1:14559")
    real_bridge = create_mavlink_bridge(cfg)
    try:
        assert isinstance(real_bridge, PyMavlinkBridge)
        assert not isinstance(real_bridge, SimMavlinkBridge)
        assert real_bridge.is_connected is False
    finally:
        real_bridge.close()

    conn = _FakeMavConn()
    bridge = PyMavlinkBridge(cfg, conn=conn, mavutil_mod=_fake_mavutil(conn), mission_step_timeout_s=0.5)
    try:
        conn.rx.put(_FakeMsg("HEARTBEAT", type=2, mode="STABILIZE"))
        assert _wait_until(lambda: bridge.is_connected)

        for action, expected in (("hold", "LOITER"), ("rtl", "RTL"), ("land", "LAND"), ("resume", "AUTO")):
            ok, msg = bridge.execute_command(action)
            assert ok is True, msg
            assert expected in msg
    finally:
        bridge.close()


def test_pymavlink_dynamic_geofence_centers_on_live_gps_and_ws_update():
    # Configured fixed center is Orta Bahce (41.0255, 28.8895) with 250m radius,
    # but mode="drone" centers dynamically on live GPS when fix_type >= 3.
    cfg = replace(
        load_config(),
        geofence_mode="drone",
        geofence_center_lat=41.0255,
        geofence_center_lon=28.8895,
        geofence_radius_m=250.0,
        max_altitude_m=100.0,
    )
    conn = _FakeMavConn(auto_handshake=True, ack_code=0)
    bridge = PyMavlinkBridge(cfg, conn=conn, mavutil_mod=_fake_mavutil(conn), mission_step_timeout_s=0.5)
    try:
        conn.rx.put(_FakeMsg("HEARTBEAT", type=2, mode="LOITER"))
        conn.rx.put(_FakeMsg("GPS_RAW_INT", fix_type=3))
        # Drone is ~1.1 km away from Orta Bahce
        drone_lat, drone_lon = 41.0355, 28.8995
        conn.rx.put(
            _FakeMsg(
                "GLOBAL_POSITION_INT",
                lat=int(drone_lat * 1e7),
                lon=int(drone_lon * 1e7),
                relative_alt=0,
                hdg=0,
            )
        )
        assert _wait_until(lambda: abs(bridge.get_telemetry()["lat"] - drone_lat) < 1e-5)

        # Waypoint near live drone GPS passes even though it is >1km from Orta Bahce
        ok, _ = bridge.upload_mission([{"lat": 41.0358, "lon": 28.8998, "alt_m": 20.0}])
        assert ok is True

        # Switch to fixed mode via WS helper -> same WP is now >1km from Orta Bahce -> rejected
        ok_cfg, _, snap = apply_geofence_config_update({"mode": "fixed", "radius_m": 250.0}, bridge)
        assert ok_cfg is True and snap["mode"] == "fixed" and snap["radius_m"] == 250.0
        ok_rej, rej_reason = bridge.upload_mission([{"lat": 41.0358, "lon": 28.8998, "alt_m": 20.0}])
        assert ok_rej is False and "geofence" in rej_reason.lower()

        # Invalid WS inputs rejected cleanly
        assert apply_geofence_config_update({"radius_m": -5}, bridge)[0] is False
        assert apply_geofence_config_update({"mode": "mars"}, bridge)[0] is False
        assert apply_geofence_config_update({"center_lat": 120.0}, bridge)[0] is False
        assert apply_geofence_config_update({"max_altitude_m": 0.0}, bridge)[0] is False

        # Disable local geofence with radius_m=0 -> WP accepted even in fixed mode
        ok_off, _, snap_off = apply_geofence_config_update({"radius_m": 0, "max_altitude_m": 80.0}, bridge)
        assert ok_off is True and snap_off["radius_m"] == 0.0 and snap_off["max_altitude_m"] == 80.0
        assert bridge.upload_mission([{"lat": 41.0358, "lon": 28.8998, "alt_m": 20.0}])[0] is True
    finally:
        bridge.close()
