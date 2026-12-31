"""Integration tests for FastAPI REST endpoints, SQLite WAL persistence, and WebSockets."""

import base64
from pathlib import Path
import sys
import threading
import time

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402

SAMPLE_POLYGON = [
    {"lat": 41.02585, "lon": 28.88910},
    {"lat": 41.02585, "lon": 28.88995},
    {"lat": 41.02520, "lon": 28.88995},
    {"lat": 41.02520, "lon": 28.88910},
]

TINY_JPEG_BYTES = base64.b64decode(
    "/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMU"
    "FRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU"
    "FBQUFBQUFBT/wAARCAAwAEADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUF"
    "BAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVW"
    "V1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi"
    "4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAEC"
    "AxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVm"
    "Z2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq"
    "8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD8+NH0uXW9XsdOgZEnvJ0t42kJChnYKCcAnGT6V29x8G5bS4lgn8YeE4Z4mKSRSamVZGBw"
    "QQUyCD2rnPh9/wAj74a/7Cdt/wCjVo+IP/I++Jf+wnc/+jWq6jqSrezhKytfa/U9fCwwlLAPE16XO+fl+Jqytfob/wDwqP8A6nTw"
    "h/4Nf/sKP+FR/wDU6eEP/Br/APYVwFFP2Vb/AJ+fgjP65l//AECf+TyO/wD+FR/9Tp4Q/wDBr/8AYUf8Kj/6nTwh/wCDX/7CuAoo"
    "9lW/5+fgg+uZf/0Cf+TyPQ7f4Ny3dxFBB4w8JzTysEjij1MszsTgAAJkkntXEazpcuiavfadOyPPZzvbyNGSVLIxUkZAOMj0rU+H"
    "3/I++Gv+wnbf+jVo+IP/ACPviX/sJ3P/AKNalTdSNb2c5XVr7W6mmKhhKuAWJoUuR8/L8Td1y36h8Pv+R98Nf9hO2/8ARq0fEH/k"
    "ffEv/YTuf/RrUfD7/kffDX/YTtv/AEatHxB/5H3xL/2E7n/0a1P/AJif+3f1M/8AmUf9xP8A207j9lf/AJLz4Y/7ev8A0lmr9Bq/"
    "Pn9lf/kvPhj/ALev/SWav0Gr9Z4Y/wBzn/if5RP5y44/5GVP/Av/AEqQV+fP7VH/ACXnxP8A9uv/AKSw1+g1fnz+1R/yXnxP/wBu"
    "v/pLDRxP/ucP8S/KQcD/APIyqf4H/wClROH+H3/I++Gv+wnbf+jVo+IP/I++Jf8AsJ3P/o1qPh9/yPvhr/sJ23/o1aPiD/yPviX/"
    "ALCdz/6Navyb/mJ/7d/U/o3/AJlH/cT/ANtD4ff8j74a/wCwnbf+jVo+IP8AyPviX/sJ3P8A6NasvR9Ul0TV7HUYFR57OdLiNZAS"
    "pZGDAHBBxketdvcfGSW7uJZ5/B/hOaeVi8ksmmFmdickkl8kk96VRVI1vaQjdWtvbqaYWeEq4B4avV5Hz83wt3VrdDzyiu//AOFu"
    "f9SX4Q/8FX/2dH/C3P8AqS/CH/gq/wDs6fta3/Pv8UZ/U8v/AOgv/wAkkcBRXf8A/C3P+pL8If8Agq/+zo/4W5/1JfhD/wAFX/2d"
    "Hta3/Pv8UH1PL/8AoL/8kkYHw+/5H3w1/wBhO2/9GrR8Qf8AkffEv/YTuf8A0a1dHb/GSW0uIp4PB/hOGeJg8csemFWRgcggh8gg"
    "964jWdUl1vV77UZ1RJ7yd7iRYwQoZ2LEDJJxk+tKmqkq3tJxsrW3v1NMVPCUsAsNQq875+b4WrLlt1P/2Q=="
)


def _make_client(tmp_path: Path, max_altitude_m: float = 100.0) -> TestClient:
    settings = Settings(
        data_dir=tmp_path,
        static_dir=tmp_path / "nonexistent-static",
        truenas_tailscale_ip="127.0.0.1",
        mediamtx_webrtc_url="http://127.0.0.1:8889/drone/",
        worker_auth_token="test-secret-token",
        auto_purge_chunks=False,
        max_altitude_m=max_altitude_m,
    )
    return TestClient(create_app(settings))


def test_health_config_and_mission_planning(tmp_path: Path):
    with _make_client(tmp_path) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["ok"] is True
        assert h.json()["worker_connected"] is False

        cfg = client.get("/api/config")
        assert cfg.status_code == 200
        assert cfg.json()["minAltitudeM"] == 5.0
        assert cfg.json()["maxAltitudeM"] == 100.0

        # Valid boustrophedon & octagon plans (including 50m dynamic altitude)
        for pat in ("boustrophedon", "octagon"):
            r = client.post(
                "/api/missions/plan",
                json={
                    "polygon": SAMPLE_POLYGON,
                    "pattern": pat,
                    "altitude_m": 50.0,
                    "overlap_pct": 30.0,
                },
            )
            assert r.status_code == 200
            data = r.json()
            assert data["pattern"] == pat
            assert len(data["waypoints"]) >= 2
            assert all(w["alt_m"] == 50.0 for w in data["waypoints"])

        # Default 10m boustrophedon over Orta Bahce produces multiple back-and-forth passes (>= 4 WPs)
        r10 = client.post(
            "/api/missions/plan",
            json={
                "polygon": SAMPLE_POLYGON,
                "pattern": "boustrophedon",
                "altitude_m": 10.0,
                "overlap_pct": 30.0,
            },
        )
        assert r10.status_code == 200
        assert len(r10.json()["waypoints"]) >= 4

        # >100m altitude must fail schema validation
        bad = client.post(
            "/api/missions/plan",
            json={"polygon": SAMPLE_POLYGON, "pattern": "octagon", "altitude_m": 105.0},
        )
        assert bad.status_code == 422

    # When MAX_ALTITUDE_M=10.0 is configured, server must reject 15m with 422
    with _make_client(tmp_path / "lowcap", max_altitude_m=10.0) as low_client:
        rejected = low_client.post(
            "/api/missions/plan",
            json={"polygon": SAMPLE_POLYGON, "pattern": "boustrophedon", "altitude_m": 15.0},
        )
        assert rejected.status_code == 422


def test_worker_ws_auth_telemetry_anomaly_mission_upload_and_chunks_slam(tmp_path: Path):
    with _make_client(tmp_path) as client:
        # 1. Wrong or missing token rejected with 4401
        try:
            with client.websocket_connect("/ws/worker?token=wrong-token") as ws_bad:
                ws_bad.receive_text()
                raise AssertionError("Expected unauthorized close")
        except WebSocketDisconnect as exc:
            assert exc.code == 4401

        # 2. Valid worker + UI WebSocket round-trip
        with client.websocket_connect("/ws/ui") as ws_ui:
            init_msg = ws_ui.receive_json()
            assert init_msg["type"] == "worker_status"
            assert init_msg["connected"] is False

            with client.websocket_connect("/ws/worker?token=test-secret-token") as ws_worker:
                assert ws_ui.receive_json()["connected"] is True

                ws_worker.send_json(
                    {
                        "type": "heartbeat",
                        "worker_id": "rtx5050-test",
                        "fps": 24.5,
                        "gpu_name": "RTX 5050",
                        "drone_connected": True,
                    }
                )
                hb_ui = ws_ui.receive_json()
                assert hb_ui["type"] == "worker_status"
                assert hb_ui["worker"]["fps"] == 24.5

                ws_worker.send_json(
                    {
                        "type": "telemetry",
                        "session_id": "flight-1",
                        "capture_ts_ns": 1796000000000,
                        "lat": 41.0255,
                        "lon": 28.8895,
                        "baro_alt_m": 9.8,
                        "heading_deg": 90.0,
                        "speed_mps": 3.0,
                        "battery_pct": 88.0,
                        "mode": "AUTO",
                    }
                )
                tel_ui = ws_ui.receive_json()
                assert tel_ui["type"] == "telemetry"
                assert tel_ui["data"]["baro_alt_m"] == 9.8

                ws_worker.send_json(
                    {
                        "type": "anomaly",
                        "id": "anom-test01",
                        "session_id": "flight-1",
                        "capture_ts_ns": 1796000000000,
                        "lat": 41.0256,
                        "lon": 28.8896,
                        "classification": "Irregular Crowd / Stampede",
                        "person_count": 16,
                        "aspect_ratio": 1.12,
                        "density": 1.9,
                        "risk_level": "high",
                        "snapshot_b64": base64.b64encode(TINY_JPEG_BYTES).decode("ascii"),
                    }
                )
                anom_ui = ws_ui.receive_json()
                assert anom_ui["type"] == "anomaly"
                snap_url = anom_ui["data"]["snapshot_url"]
                assert snap_url == "/api/snapshots/anom-test01.jpg"

                snap_resp = client.get(snap_url)
                assert snap_resp.status_code == 200
                assert snap_resp.content == TINY_JPEG_BYTES

                # 3. 2-way mission upload round-trip
                plan = client.post(
                    "/api/missions/plan",
                    json={"polygon": SAMPLE_POLYGON, "pattern": "octagon", "altitude_m": 10.0},
                ).json()

                upload_result: dict = {}

                def trigger_upload() -> None:
                    r = client.post("/api/missions/upload", json={"mission_id": plan["mission_id"]})
                    upload_result["status_code"] = r.status_code
                    upload_result["body"] = r.json()

                t = threading.Thread(target=trigger_upload)
                t.start()

                cmd = ws_worker.receive_json()
                assert cmd["type"] == "mission_upload"
                assert cmd["mission_id"] == plan["mission_id"]
                assert len(cmd["waypoints"]) == len(plan["waypoints"])

                ws_worker.send_json(
                    {
                        "type": "mission_ack",
                        "mission_id": plan["mission_id"],
                        "accepted": True,
                        "reason": "Uploaded to autopilot",
                        "waypoint_count": len(cmd["waypoints"]),
                    }
                )
                t.join(timeout=5.0)
                assert upload_result["status_code"] == 200
                assert upload_result["body"]["ok"] is True
                assert upload_result["body"]["status"] == "uploaded"

                msn_evt = ws_ui.receive_json()
                assert msn_evt["type"] == "mission_status"
                assert msn_evt["status"] == "uploaded"

        # 4. Chunk upload auth + storage
        bad_chunk = client.post(
            "/api/sessions/flight-1/chunks",
            data={"chunk_seq": "0"},
            files={
                "video": ("c.mp4", b"video", "video/mp4"),
                "sidecar": ("c.jsonl", b"{}\n", "application/x-ndjson"),
            },
        )
        assert bad_chunk.status_code == 401

        good_chunk = client.post(
            "/api/sessions/flight-1/chunks",
            headers={"Authorization": "Bearer test-secret-token"},
            data={"chunk_seq": "0"},
            files={
                "video": ("c.mp4", b"MP4BYTES", "video/mp4"),
                "sidecar": ("c.jsonl", b'{"frame_idx":0}\n', "application/x-ndjson"),
            },
        )
        assert good_chunk.status_code == 200
        assert good_chunk.json()["chunks_count"] == 1
        assert (tmp_path / "chunks" / "flight-1" / "chunk_00000.mp4").read_bytes() == b"MP4BYTES"

        # 5. SLAM poses auth + persistence
        bad_slam = client.post(
            "/api/sessions/flight-1/slam-poses",
            json={
                "poses": [
                    {
                        "capture_ts_ns": 1796000000000,
                        "lat": 41.0255,
                        "lon": 28.8895,
                        "x": 1.0,
                        "y": 2.0,
                        "z": 9.8,
                        "ate_m": 0.72,
                    }
                ]
            },
        )
        assert bad_slam.status_code == 401

        good_slam = client.post(
            "/api/sessions/flight-1/slam-poses",
            headers={"Authorization": "Bearer test-secret-token"},
            json={
                "poses": [
                    {
                        "capture_ts_ns": 1796000000000,
                        "lat": 41.0255,
                        "lon": 28.8895,
                        "x": 1.0,
                        "y": 2.0,
                        "z": 9.8,
                        "ate_m": 0.72,
                    }
                ]
            },
        )
        assert good_slam.status_code == 200
        assert good_slam.json()["ate_rmse_m"] == 0.72

        # 6. Drone flight-override command (no worker vs connected worker ACK)
        offline_cmd = client.post("/api/drone/command", json={"action": "hold"})
        assert offline_cmd.status_code == 200
        assert offline_cmd.json()["ok"] is False
        assert offline_cmd.json()["status"] == "no_worker"

        with client.websocket_connect("/ws/ui") as ws_ui2:
            ws_ui2.receive_json()  # initial worker_status
            with client.websocket_connect("/ws/worker?token=test-secret-token") as ws_worker2:
                ws_ui2.receive_json()  # worker_status connected=True
                cmd_result: dict = {}

                def trigger_cmd() -> None:
                    r = client.post("/api/drone/command", json={"action": "hold"})
                    cmd_result["status_code"] = r.status_code
                    cmd_result["body"] = r.json()

                ct = threading.Thread(target=trigger_cmd)
                ct.start()

                dcmd = ws_worker2.receive_json()
                assert dcmd["type"] == "drone_command"
                assert dcmd["action"] == "hold"

                ws_worker2.send_json(
                    {
                        "type": "command_ack",
                        "command_id": dcmd["command_id"],
                        "action": "hold",
                        "accepted": True,
                        "reason": "UAV holding position (LOITER)",
                    }
                )
                ct.join(timeout=5.0)
                assert cmd_result["status_code"] == 200
                assert cmd_result["body"]["ok"] is True
                assert cmd_result["body"]["status"] == "accepted"

                cmd_evt = ws_ui2.receive_json()
                assert cmd_evt["type"] == "drone_command_status"
                assert cmd_evt["action"] == "hold"
                assert cmd_evt["ok"] is True

        # 7. Session restore endpoint includes telemetry, anomalies, missions, chunks, slam
        time.sleep(0.05)
        state = client.get("/api/sessions/flight-1/state").json()
        assert len(state["telemetry"]) == 1
        assert len(state["anomalies"]) == 1
        assert len(state["chunks"]) == 1
        assert len(state["slam_poses"]) == 1
        assert state["ate_rmse_m"] == 0.72
        assert state["missions"][0]["status"] == "uploaded"


def test_gps_cutoff_replace_slam_and_dynamic_line_spacing(tmp_path: Path):
    with _make_client(tmp_path) as client:
        # 1. Dynamic manual line spacing & 0% overlap auto mode
        manual_plan = client.post(
            "/api/missions/plan",
            json={
                "polygon": SAMPLE_POLYGON,
                "pattern": "boustrophedon",
                "altitude_m": 10.0,
                "overlap_pct": 30.0,
                "line_spacing_m": 5.5,
            },
        )
        assert manual_plan.status_code == 200
        mp = manual_plan.json()
        assert mp["line_spacing_m"] == 5.5
        assert mp["swath_width_m"] > 10.0

        auto_zero = client.post(
            "/api/missions/plan",
            json={
                "polygon": SAMPLE_POLYGON,
                "pattern": "boustrophedon",
                "altitude_m": 8.0,
                "overlap_pct": 0.0,
                "hfov_deg": 90.0,
            },
        )
        assert auto_zero.status_code == 200
        az = auto_zero.json()
        assert abs(az["line_spacing_m"] - 16.0) < 0.05
        assert abs(az["swath_width_m"] - 16.0) < 0.05

        # 2. GPS cutoff toggle REST + WS broadcast
        with client.websocket_connect("/ws/ui") as ws_ui:
            ws_ui.receive_json()  # initial worker_status
            r_on = client.post(
                "/api/sessions/cut-01/gps-cutoff",
                json={"enabled": True, "cutoff_ts_ns": 1796000005000},
            )
            assert r_on.status_code == 200
            assert r_on.json()["gps_cutoff_ts_ns"] == 1796000005000
            evt_on = ws_ui.receive_json()
            assert evt_on == {
                "type": "gps_cutoff",
                "session_id": "cut-01",
                "gps_cutoff_ts_ns": 1796000005000,
            }

            r_get = client.get("/api/sessions/cut-01/gps-cutoff")
            assert r_get.status_code == 200
            assert r_get.json()["gps_cutoff_ts_ns"] == 1796000005000

            # 3. replace=True atomically replaces and deduplicates SLAM poses & computes OK-only ATE RMSE
            headers = {"Authorization": "Bearer test-secret-token"}
            r_first = client.post(
                "/api/sessions/cut-01/slam-poses",
                headers=headers,
                json={
                    "poses": [
                        {
                            "capture_ts_ns": 1796000001000,
                            "lat": 41.0255,
                            "lon": 28.8895,
                            "x": 0.0,
                            "y": 0.0,
                            "z": 10.0,
                            "ate_m": 0.5,
                            "tracking_state": "OK",
                        },
                        {
                            "capture_ts_ns": 1796000002000,
                            "lat": 41.0256,
                            "lon": 28.8896,
                            "x": 1.0,
                            "y": 1.0,
                            "z": 10.0,
                            "ate_m": 99.0,
                            "tracking_state": "LOST",
                        },
                    ],
                },
            )
            assert r_first.status_code == 200
            assert r_first.json()["ate_rmse_m"] == 0.5
            ws_ui.receive_json()  # slam_poses event

            r_replace = client.post(
                "/api/sessions/cut-01/slam-poses",
                headers=headers,
                json={
                    "replace": True,
                    "poses": [
                        {
                            "capture_ts_ns": 1796000003000,
                            "lat": 41.02551,
                            "lon": 28.88951,
                            "x": 0.5,
                            "y": 0.5,
                            "z": 10.0,
                            "ate_m": 0.25,
                            "tracking_state": "OK",
                        },
                        {
                            "capture_ts_ns": 1796000003000,
                            "lat": 41.02552,
                            "lon": 28.88952,
                            "x": 0.6,
                            "y": 0.6,
                            "z": 10.0,
                            "ate_m": 0.3,
                            "tracking_state": "OK",
                        },
                    ],
                },
            )
            assert r_replace.status_code == 200
            assert r_replace.json()["count"] == 1
            assert r_replace.json()["ate_rmse_m"] == 0.3
            evt_rep = ws_ui.receive_json()
            assert evt_rep["type"] == "slam_poses"
            assert evt_rep["replace"] is True
            assert len(evt_rep["poses"]) == 1

            r_off = client.post("/api/sessions/cut-01/gps-cutoff", json={"enabled": False})
            assert r_off.status_code == 200
            assert r_off.json()["gps_cutoff_ts_ns"] is None
            ws_ui.receive_json()

        st = client.get("/api/sessions/cut-01/state").json()
        assert st["gps_cutoff_ts_ns"] is None
        assert len(st["slam_poses"]) == 1
        assert st["slam_poses"][0]["lat"] == 41.02552
        assert st["ate_rmse_m"] == 0.3


def test_gps_vs_orbslam_comparison_export_and_saved_reports(tmp_path: Path):
    with _make_client(tmp_path) as client:
        base_ts = 1_798_000_000_000_000_000
        cutoff_ts = base_ts + 2 * 1_000_000_000
        headers = {"Authorization": "Bearer test-secret-token"}

        with client.websocket_connect("/ws/worker?token=test-secret-token") as ws_worker:
            for s in range(6):
                ts = base_ts + s * 1_000_000_000
                ws_worker.send_json(
                    {
                        "type": "telemetry",
                        "session_id": "cmp-01",
                        "capture_ts_ns": ts,
                        "lat": 41.0255 + s * 0.00002,
                        "lon": 28.8895,
                        "baro_alt_m": 10.0,
                        "heading_deg": 0.0,
                        "speed_mps": 2.2,
                        "battery_pct": 90.0,
                        "mode": "AUTO",
                    }
                )
            time.sleep(0.1)

        poses = [
            {
                "capture_ts_ns": base_ts + s * 1_000_000_000,
                "lat": 41.0255 + s * 0.00002 + (0.00003 if s > 2 else 0.0),
                "lon": 28.8895,
                "x": 0.0,
                "y": float(s) * 2.2,
                "z": 10.0,
                "ate_m": 0.0 if s <= 2 else 3.3,
                "tracking_state": "OK",
            }
            for s in range(6)
        ]
        r_slam = client.post(
            "/api/sessions/cmp-01/slam-poses",
            headers=headers,
            json={"poses": poses, "replace": True},
        )
        assert r_slam.status_code == 200

        r_cut = client.post(
            "/api/sessions/cmp-01/gps-cutoff",
            json={"enabled": True, "cutoff_ts_ns": cutoff_ts},
        )
        assert r_cut.status_code == 200

        comp = client.get("/api/sessions/cmp-01/comparison")
        assert comp.status_code == 200
        body = comp.json()
        assert body["summary"]["paired_seconds"] == 6
        assert body["summary"]["pre_cutoff_ate_2d_rmse_m"] == 0.0
        assert body["summary"]["post_cutoff_ate_2d_rmse_m"] > 2.0
        assert body["summary"]["rpe_1s_rmse_m"] is not None
        assert len(body["rows"]) == 6
        assert body["rows"][0]["gps_cutoff_active"] is False
        assert body["rows"][5]["gps_cutoff_active"] is True

        csv_resp = client.get("/api/sessions/cmp-01/comparison/export?format=csv")
        assert csv_resp.status_code == 200
        assert "text/csv" in csv_resp.headers["content-type"]
        lines = csv_resp.text.strip().splitlines()
        assert lines[0].startswith("elapsed_s,capture_ts_ns,timestamp_utc,gps_lat")
        assert len(lines) == 7

        save_resp = client.post("/api/sessions/cmp-01/comparison/save")
        assert save_resp.status_code == 200
        saved = save_resp.json()
        assert saved["ok"] is True

        list_resp = client.get("/api/reports")
        assert list_resp.status_code == 200
        names = [r["name"] for r in list_resp.json()["reports"]]
        assert saved["csv_file"] in names
        assert saved["json_file"] in names

        dl_csv = client.get(saved["csv_url"])
        assert dl_csv.status_code == 200
        assert "elapsed_s" in dl_csv.text


def test_anomaly_config_ws_contract_heartbeat_and_group_id(tmp_path: Path):
    with _make_client(tmp_path) as client:
        # 1. Validation rules
        assert client.post("/api/worker/anomaly-config", json={"min_people": 1}).status_code == 422
        assert client.post("/api/worker/anomaly-config", json={"min_people": 101}).status_code == 422
        assert client.post("/api/worker/anomaly-config", json={"box_expand": 0.2}).status_code == 422

        # 2. Offline worker response
        off = client.post("/api/worker/anomaly-config", json={"min_people": 3})
        assert off.status_code == 200
        assert off.json()["ok"] is False
        assert off.json()["status"] == "no_worker"

        # 3. Connected worker anomaly_config -> anomaly_config_ack + heartbeat sync + group_id event
        with client.websocket_connect("/ws/ui") as ws_ui:
            ws_ui.receive_json()  # initial worker_status
            with client.websocket_connect("/ws/worker?token=test-secret-token") as ws_worker:
                ws_ui.receive_json()  # worker_status connected=True

                res_box: dict = {}

                def send_cfg() -> None:
                    r = client.post(
                        "/api/worker/anomaly-config",
                        json={"min_people": 3, "color_bgr": "235,100,30"},
                    )
                    res_box["code"] = r.status_code
                    res_box["body"] = r.json()

                t = threading.Thread(target=send_cfg)
                t.start()

                pushed = ws_worker.receive_json()
                assert pushed["type"] == "anomaly_config"
                assert pushed["request_id"].startswith("req-")
                assert pushed["min_people"] == 3
                assert pushed["color_bgr"] == [235, 100, 30]

                ws_worker.send_json(
                    {
                        "type": "anomaly_config_ack",
                        "request_id": pushed["request_id"],
                        "accepted": True,
                        "reason": "Updated anomaly config",
                        "config": {
                            "enabled": True,
                            "min_people": 3,
                            "persist_s": 2.0,
                            "hold_s": 2.0,
                            "box_expand": 1.0,
                            "color_bgr": [235, 100, 30],
                        },
                    }
                )
                t.join(timeout=5.0)
                assert res_box["code"] == 200
                assert res_box["body"]["ok"] is True
                assert res_box["body"]["config"]["min_people"] == 3

                ui_cfg = ws_ui.receive_json()
                assert ui_cfg["type"] == "anomaly_config_status"
                assert ui_cfg["ok"] is True
                assert ui_cfg["config"]["min_people"] == 3

                # 4. Heartbeat keeps web UI synced
                ws_worker.send_json(
                    {
                        "type": "heartbeat",
                        "worker_id": "rtx5050-field",
                        "fps": 30.0,
                        "gpu_name": "RTX 5050",
                        "drone_connected": False,
                        "anomaly_enabled": False,
                        "anomaly_min_people": 7,
                        "anomaly_persist_s": 3.0,
                        "anomaly_hold_s": 1.5,
                        "anomaly_color_bgr": [235, 100, 30],
                    }
                )
                hb_ui = ws_ui.receive_json()
                assert hb_ui["type"] == "worker_status"
                assert hb_ui["anomaly_config"]["min_people"] == 7
                assert hb_ui["anomaly_config"]["enabled"] is False

                cur_cfg = client.get("/api/worker/anomaly-config").json()
                assert cur_cfg["config"]["min_people"] == 7
                assert cur_cfg["config"]["enabled"] is False

                # 5. Anomaly event with group_id, duration_s, and (0.0, 0.0) GPS
                ws_worker.send_json(
                    {
                        "type": "anomaly",
                        "session_id": "flight-cfg-01",
                        "group_id": 1,
                        "classification": "Colliding Group Anomaly",
                        "person_count": 5,
                        "duration_s": 2.4,
                        "risk_level": "high",
                        "aspect_ratio": 1.65,
                        "density": 2.1,
                        "lat": 0.0,
                        "lon": 0.0,
                        "capture_ts_ns": 1798200000000000000,
                    }
                )
                anom_ui = ws_ui.receive_json()
                assert anom_ui["type"] == "anomaly"
                assert anom_ui["data"]["group_id"] == 1
                assert anom_ui["data"]["duration_s"] == 2.4

        time.sleep(0.05)
        st = client.get("/api/sessions/flight-cfg-01/state").json()
        assert len(st["anomalies"]) == 1
        assert st["anomalies"][0]["group_id"] == 1
        assert st["anomalies"][0]["duration_s"] == 2.4
        assert st["anomalies"][0]["lat"] == 0.0


def test_geofence_config_ws_contract_and_heartbeat(tmp_path: Path):
    with _make_client(tmp_path) as client:
        # 1. Validation rules
        assert client.post("/api/worker/geofence-config", json={"mode": "bad"}).status_code == 422
        assert client.post("/api/worker/geofence-config", json={"radius_m": -1.0}).status_code == 422
        assert client.post("/api/worker/geofence-config", json={"max_altitude_m": 0}).status_code == 422
        assert client.post("/api/worker/geofence-config", json={"max_altitude_m": 501}).status_code == 422
        assert client.post("/api/worker/geofence-config", json={"center_lat": 95}).status_code == 422

        # 2. Offline worker response
        off = client.post("/api/worker/geofence-config", json={"radius_m": 1500.0})
        assert off.status_code == 200
        assert off.json()["ok"] is False
        assert off.json()["status"] == "no_worker"

        # 3. Connected worker geofence_config -> geofence_config_ack + heartbeat sync
        with client.websocket_connect("/ws/ui") as ws_ui:
            ws_ui.receive_json()  # initial worker_status
            with client.websocket_connect("/ws/worker?token=test-secret-token") as ws_worker:
                ws_ui.receive_json()  # worker_status connected=True

                res_box: dict = {}

                def send_gf() -> None:
                    r = client.post(
                        "/api/worker/geofence-config",
                        json={"mode": "fixed", "center_lat": 41.03, "center_lon": 28.89, "radius_m": 800.0, "max_altitude_m": 60.0},
                    )
                    res_box["code"] = r.status_code
                    res_box["body"] = r.json()

                t = threading.Thread(target=send_gf)
                t.start()

                pushed = ws_worker.receive_json()
                assert pushed["type"] == "geofence_config"
                assert pushed["request_id"].startswith("gf-")
                assert pushed["mode"] == "fixed"
                assert pushed["radius_m"] == 800.0

                ws_worker.send_json(
                    {
                        "type": "geofence_config_ack",
                        "request_id": pushed["request_id"],
                        "accepted": True,
                        "reason": "Updated geofence config",
                        "config": {
                            "mode": "fixed",
                            "center_lat": 41.03,
                            "center_lon": 28.89,
                            "radius_m": 800.0,
                            "max_altitude_m": 60.0,
                        },
                    }
                )
                t.join(timeout=5.0)
                assert res_box["code"] == 200
                assert res_box["body"]["ok"] is True
                assert res_box["body"]["config"]["mode"] == "fixed"
                assert res_box["body"]["config"]["radius_m"] == 800.0

                ui_gf = ws_ui.receive_json()
                assert ui_gf["type"] == "geofence_config_status"
                assert ui_gf["ok"] is True
                assert ui_gf["config"]["max_altitude_m"] == 60.0

                # 4. Heartbeat keeps web UI synced
                ws_worker.send_json(
                    {
                        "type": "heartbeat",
                        "worker_id": "rtx5050-field",
                        "fps": 25.0,
                        "gpu_name": "RTX 5050",
                        "drone_connected": True,
                        "geofence_mode": "drone",
                        "geofence_center_lat": 41.0255,
                        "geofence_center_lon": 28.8895,
                        "geofence_radius_m": 1500.0,
                        "max_altitude_m": 100.0,
                    }
                )
                hb_ui = ws_ui.receive_json()
                assert hb_ui["type"] == "worker_status"
                assert hb_ui["geofence_config"]["mode"] == "drone"
                assert hb_ui["geofence_config"]["radius_m"] == 1500.0

                cur = client.get("/api/worker/geofence-config").json()
                assert cur["config"]["mode"] == "drone"
                assert cur["config"]["radius_m"] == 1500.0
                assert cur["config"]["max_altitude_m"] == 100.0


def test_anomaly_gps_backfill_dedup_and_clear(tmp_path: Path):
    with _make_client(tmp_path) as client:
        with client.websocket_connect("/ws/ui") as ws_ui:
            ws_ui.receive_json()  # initial worker_status
            with client.websocket_connect("/ws/worker?token=test-secret-token") as ws_worker:
                ws_ui.receive_json()  # connected=True

                # Live drone telemetry provides valid airborne GPS
                ws_worker.send_json(
                    {
                        "type": "telemetry",
                        "session_id": "dedup-01",
                        "capture_ts_ns": 1_798_300_000_000_000_000,
                        "lat": 41.0291,
                        "lon": 28.8930,
                        "baro_alt_m": 10.0,
                        "heading_deg": 90.0,
                        "speed_mps": 1.2,
                        "battery_pct": 85.0,
                        "mode": "AUTO",
                    }
                )
                ws_ui.receive_json()  # telemetry

                # First anomaly arrives with (0, 0) GPS -> backfilled from telemetry
                ws_worker.send_json(
                    {
                        "type": "anomaly",
                        "session_id": "dedup-01",
                        "group_id": 7,
                        "classification": "Colliding Group Anomaly",
                        "person_count": 5,
                        "duration_s": 2.0,
                        "risk_level": "high",
                        "aspect_ratio": 1.5,
                        "density": 2.0,
                        "lat": 0.0,
                        "lon": 0.0,
                        "capture_ts_ns": 1_798_300_001_000_000_000,
                    }
                )
                e1 = ws_ui.receive_json()
                assert e1["type"] == "anomaly"
                assert e1["updated"] is False
                assert abs(e1["data"]["lat"] - 41.0291) < 1e-6
                assert abs(e1["data"]["lon"] - 28.8930) < 1e-6

                # Same group_id 5s later -> updated in place (no spam duplicate)
                ws_worker.send_json(
                    {
                        "type": "anomaly",
                        "session_id": "dedup-01",
                        "group_id": 7,
                        "classification": "Colliding Group Anomaly",
                        "person_count": 6,
                        "duration_s": 7.0,
                        "risk_level": "high",
                        "aspect_ratio": 1.6,
                        "density": 2.3,
                        "lat": 0.0,
                        "lon": 0.0,
                        "capture_ts_ns": 1_798_300_006_000_000_000,
                    }
                )
                e2 = ws_ui.receive_json()
                assert e2["type"] == "anomaly"
                assert e2["updated"] is True
                assert e2["data"]["id"] == e1["data"]["id"]
                assert e2["data"]["person_count"] == 6

                # Different group_id within 8m and 20s -> spatial dedup updates in place
                ws_worker.send_json(
                    {
                        "type": "anomaly",
                        "session_id": "dedup-01",
                        "group_id": 9,
                        "classification": "Colliding Group Anomaly",
                        "person_count": 7,
                        "duration_s": 3.0,
                        "risk_level": "high",
                        "aspect_ratio": 1.7,
                        "density": 2.5,
                        "lat": 41.02911,
                        "lon": 28.89301,
                        "capture_ts_ns": 1_798_300_010_000_000_000,
                    }
                )
                e3 = ws_ui.receive_json()
                assert e3["type"] == "anomaly"
                assert e3["updated"] is True
                assert e3["data"]["id"] == e1["data"]["id"]
                assert e3["data"]["person_count"] == 7

                st = client.get("/api/sessions/dedup-01/state").json()
                assert len(st["anomalies"]) == 1

                # DELETE clears session anomalies and broadcasts anomalies_cleared
                del_r = client.delete("/api/sessions/dedup-01/anomalies")
                assert del_r.status_code == 200
                assert del_r.json()["deleted"] == 1
                clr_evt = ws_ui.receive_json()
                assert clr_evt["type"] == "anomalies_cleared"
                assert clr_evt["session_id"] == "dedup-01"

        st_after = client.get("/api/sessions/dedup-01/state").json()
        assert st_after["anomalies"] == []


def test_slam_origin_reset_endpoint_and_ws(tmp_path: Path):
    with _make_client(tmp_path) as client:
        # No telemetry yet -> 400
        bad = client.post("/api/sessions/rst-01/slam-reset")
        assert bad.status_code == 400

        headers = {"Authorization": "Bearer test-secret-token"}
        with client.websocket_connect("/ws/ui") as ws_ui:
            ws_ui.receive_json()  # initial worker_status
            with client.websocket_connect("/ws/worker?token=test-secret-token") as ws_worker:
                ws_ui.receive_json()  # worker connected
                ws_worker.send_json(
                    {
                        "type": "telemetry",
                        "session_id": "rst-01",
                        "capture_ts_ns": 1_798_400_000_000_000_000,
                        "lat": 41.02925,
                        "lon": 28.89315,
                        "baro_alt_m": 12.4,
                        "heading_deg": 45.0,
                        "speed_mps": 0.5,
                        "battery_pct": 78.0,
                        "mode": "LOITER",
                    }
                )
                ws_ui.receive_json()  # telemetry
            ws_ui.receive_json()  # worker disconnected

            # Seed an old ground SLAM pose
            client.post(
                "/api/sessions/rst-01/slam-poses",
                headers=headers,
                json={
                    "poses": [
                        {
                            "capture_ts_ns": 1_798_399_990_000_000_000,
                            "lat": 41.0255,
                            "lon": 28.8895,
                            "x": 0.0,
                            "y": 0.0,
                            "z": 0.0,
                            "ate_m": 0.1,
                            "tracking_state": "OK",
                        }
                    ]
                },
            )
            ws_ui.receive_json()  # slam_poses
            assert len(client.get("/api/sessions/rst-01/state").json()["slam_poses"]) == 1

            # Trigger reset -> locks airborne GPS origin, clears old slam_poses, broadcasts slam_reset
            r = client.post("/api/sessions/rst-01/slam-reset")
            assert r.status_code == 200
            body = r.json()
            assert body["ok"] is True
            assert abs(body["slam_origin"]["lat"] - 41.02925) < 1e-6
            assert abs(body["slam_origin"]["lon"] - 28.89315) < 1e-6
            assert abs(body["slam_origin"]["alt_m"] - 12.4) < 1e-3

            evt = ws_ui.receive_json()
            assert evt["type"] == "slam_reset"
            assert evt["session_id"] == "rst-01"
            assert abs(evt["slam_origin"]["lat"] - 41.02925) < 1e-6

        got = client.get("/api/sessions/rst-01/slam-origin").json()
        assert abs(got["slam_origin"]["lat"] - 41.02925) < 1e-6
        st = client.get("/api/sessions/rst-01/state").json()
        assert st["slam_poses"] == []
        assert abs(st["slam_origin"]["alt_m"] - 12.4) < 1e-3
