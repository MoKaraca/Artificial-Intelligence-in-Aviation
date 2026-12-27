"""Mock RTX 5050 field compute node for Stage 3 end-to-end GCS testing."""

import argparse
import asyncio
import base64
import json
import math
import time
from urllib.parse import urlparse

import httpx
import websockets

# Valid 64x48 dark anomaly-preview JPEG (no Pillow dependency required)
TINY_JPEG_B64 = (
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


def to_ws_url(http_url: str, token: str, worker_id: str) -> str:
    parsed = urlparse(http_url.rstrip("/"))
    scheme = "wss" if parsed.scheme == "https" else "ws"
    return f"{scheme}://{parsed.netloc}/ws/worker?token={token}&worker_id={worker_id}"


async def run_mock_worker(
    server_url: str,
    token: str,
    session_id: str,
    send_mock_slam: bool,
    worker_id: str,
) -> None:
    server_url = server_url.rstrip("/")
    ws_url = to_ws_url(server_url, token, worker_id)
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    center_lat, center_lon = 41.0255, 28.8895
    active_waypoints: list[dict] = []
    wp_idx = 0
    chunk_seq = 0
    tick = 0
    flight_mode = "GUIDED"
    cur_lat, cur_lon, cur_alt = center_lat, center_lon, 9.8
    cur_speed = 3.4

    async with httpx.AsyncClient(timeout=15.0) as client:
        while True:
            try:
                print(f"[mock_worker] Connecting to {ws_url}")
                async with websockets.connect(ws_url, ping_interval=20, ping_timeout=20) as ws:
                    print("[mock_worker] Connected.")

                    async def recv_loop() -> None:
                        nonlocal active_waypoints, wp_idx, flight_mode, cur_speed
                        async for raw in ws:
                            msg = json.loads(raw)
                            msg_type = msg.get("type")
                            if msg_type == "mission_upload":
                                msn_id = msg["mission_id"]
                                wps = msg.get("waypoints", [])
                                over_alt = [w for w in wps if float(w.get("alt_m", 0)) > 10.0]
                                if not wps or over_alt:
                                    await ws.send(
                                        json.dumps(
                                            {
                                                "type": "mission_ack",
                                                "mission_id": msn_id,
                                                "accepted": False,
                                                "reason": "Safety gate rejected: altitude > 10m or empty",
                                                "waypoint_count": len(wps),
                                            }
                                        )
                                    )
                                    print(f"[mock_worker] Rejected mission {msn_id}")
                                else:
                                    active_waypoints = wps
                                    wp_idx = 0
                                    flight_mode = "AUTO"
                                    cur_speed = 3.4
                                    await ws.send(
                                        json.dumps(
                                            {
                                                "type": "mission_ack",
                                                "mission_id": msn_id,
                                                "accepted": True,
                                                "reason": "Safety gate OK (<=10m) — uploaded to mock FC",
                                                "waypoint_count": len(wps),
                                            }
                                        )
                                    )
                                    print(f"[mock_worker] Accepted mission {msn_id} ({len(wps)} WPs)")
                            elif msg_type == "drone_command":
                                cmd_id = msg["command_id"]
                                action = str(msg.get("action", "")).lower()
                                if action == "hold":
                                    flight_mode = "HOLD"
                                    cur_speed = 0.0
                                    reason = "UAV holding position (LOITER)"
                                elif action == "rtl":
                                    active_waypoints = []
                                    flight_mode = "RTL"
                                    cur_speed = 4.0
                                    reason = "Returning to launch (Orta Bahce home)"
                                elif action == "land":
                                    active_waypoints = []
                                    flight_mode = "LAND"
                                    cur_speed = 0.0
                                    reason = "Immediate controlled landing initiated"
                                elif action == "resume":
                                    flight_mode = "AUTO" if active_waypoints else "GUIDED"
                                    cur_speed = 3.4
                                    reason = "Mission resumed"
                                else:
                                    await ws.send(
                                        json.dumps(
                                            {
                                                "type": "command_ack",
                                                "command_id": cmd_id,
                                                "action": action,
                                                "accepted": False,
                                                "reason": f"Unsupported action: {action}",
                                            }
                                        )
                                    )
                                    continue

                                await ws.send(
                                    json.dumps(
                                        {
                                            "type": "command_ack",
                                            "command_id": cmd_id,
                                            "action": action,
                                            "accepted": True,
                                            "reason": reason,
                                        }
                                    )
                                )
                                print(f"[mock_worker] Executed command {action} -> mode={flight_mode}")

                    async def send_loop() -> None:
                        nonlocal wp_idx, chunk_seq, tick, cur_lat, cur_lon, cur_alt, cur_speed, flight_mode
                        while True:
                            ts_ns = time.time_ns()
                            if flight_mode == "HOLD":
                                speed = 0.0
                            elif flight_mode == "LAND":
                                cur_alt = max(0.0, cur_alt - 1.5)
                                speed = 0.0
                            elif flight_mode == "RTL":
                                dlat = center_lat - cur_lat
                                dlon = center_lon - cur_lon
                                dist = math.hypot(dlat, dlon)
                                if dist < 0.00003:
                                    cur_lat, cur_lon = center_lat, center_lon
                                    speed = 0.0
                                else:
                                    step = min(1.0, 0.00005 / dist)
                                    cur_lat += dlat * step
                                    cur_lon += dlon * step
                                    speed = 4.0
                            elif active_waypoints and flight_mode == "AUTO":
                                wp = active_waypoints[wp_idx % len(active_waypoints)]
                                cur_lat = float(wp["lat"])
                                cur_lon = float(wp["lon"])
                                cur_alt = float(wp["alt_m"])
                                wp_idx += 1
                                speed = 3.4
                            else:
                                angle = tick * 0.25
                                cur_lat = center_lat + 0.00022 * math.sin(angle)
                                cur_lon = center_lon + 0.00028 * math.cos(angle)
                                cur_alt = 9.8
                                speed = 3.4
                                flight_mode = "GUIDED"

                            cur_speed = speed
                            lat, lon, alt, mode = cur_lat, cur_lon, cur_alt, flight_mode

                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "heartbeat",
                                        "worker_id": worker_id,
                                        "fps": 25.0,
                                        "gpu_name": "Mock RTX 5050 Laptop",
                                        "drone_connected": True,
                                    }
                                )
                            )
                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "telemetry",
                                        "session_id": session_id,
                                        "capture_ts_ns": ts_ns,
                                        "lat": lat,
                                        "lon": lon,
                                        "baro_alt_m": alt,
                                        "heading_deg": (tick * 15) % 360,
                                        "speed_mps": cur_speed,
                                        "battery_pct": max(20.0, 96.0 - tick * 0.1),
                                        "mode": mode,
                                    }
                                )
                            )

                            # Alternate Normal Queue vs Irregular Crowd every 6 ticks
                            if tick % 6 == 3:
                                is_crowd = (tick // 6) % 2 == 1
                                await ws.send(
                                    json.dumps(
                                        {
                                            "type": "anomaly",
                                            "session_id": session_id,
                                            "capture_ts_ns": ts_ns,
                                            "lat": lat + 0.00003,
                                            "lon": lon - 0.00003,
                                            "classification": (
                                                "Irregular Crowd / Stampede Risk"
                                                if is_crowd
                                                else "Normal Queue Formation"
                                            ),
                                            "person_count": 18 if is_crowd else 9,
                                            "aspect_ratio": 1.15 if is_crowd else 4.2,
                                            "density": 1.85 if is_crowd else 0.45,
                                            "risk_level": "high" if is_crowd else "low",
                                            "snapshot_b64": TINY_JPEG_B64,
                                        }
                                    )
                                )

                            # Upload mock 5s chunk every 10 seconds
                            if tick % 10 == 5:
                                sidecar_line = json.dumps(
                                    {
                                        "frame_idx": tick,
                                        "capture_ts_ns": ts_ns,
                                        "lat": lat,
                                        "lon": lon,
                                        "baro_alt_m": alt,
                                    }
                                )
                                files = {
                                    "video": (
                                        f"chunk_{chunk_seq:05d}.mp4",
                                        b"\x00\x00\x00\x18ftypmp42MOCK_CHUNK",
                                        "video/mp4",
                                    ),
                                    "sidecar": (
                                        f"chunk_{chunk_seq:05d}.jsonl",
                                        (sidecar_line + "\n").encode("utf-8"),
                                        "application/x-ndjson",
                                    ),
                                }
                                r = await client.post(
                                    f"{server_url}/api/sessions/{session_id}/chunks",
                                    data={"chunk_seq": str(chunk_seq)},
                                    files=files,
                                    headers=headers,
                                )
                                print(f"[mock_worker] Chunk {chunk_seq} -> HTTP {r.status_code}")

                                if send_mock_slam:
                                    slam_payload = {
                                        "poses": [
                                            {
                                                "capture_ts_ns": ts_ns,
                                                "lat": lat + 0.000005,
                                                "lon": lon - 0.000005,
                                                "x": round(math.sin(tick * 0.2) * 12.0, 3),
                                                "y": round(math.cos(tick * 0.2) * 12.0, 3),
                                                "z": round(alt, 2),
                                                "ate_m": round(0.65 + 0.15 * abs(math.sin(tick)), 3),
                                                "tracking_state": "OK",
                                            }
                                        ]
                                    }
                                    sr = await client.post(
                                        f"{server_url}/api/sessions/{session_id}/slam-poses",
                                        json=slam_payload,
                                        headers=headers,
                                    )
                                    print(f"[mock_worker] SLAM pose -> HTTP {sr.status_code}")

                                chunk_seq += 1

                            tick += 1
                            await asyncio.sleep(1.0)

                    await asyncio.gather(recv_loop(), send_loop())
            except Exception as exc:
                print(f"[mock_worker] Disconnected ({exc}); retrying in 3s...")
                await asyncio.sleep(3.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mock RTX 5050 field worker for BLM3010 GCS")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="GCS HTTP URL")
    parser.add_argument("--token", default="", help="WORKER_AUTH_TOKEN")
    parser.add_argument("--session", default="demo-01", help="Flight session ID")
    parser.add_argument("--worker-id", default="mock-rtx5050", help="Worker identifier")
    parser.add_argument(
        "--send-mock-slam",
        action="store_true",
        help="Also post simulated delayed ORB-SLAM3 poses",
    )
    args = parser.parse_args()
    asyncio.run(
        run_mock_worker(
            server_url=args.server,
            token=args.token,
            session_id=args.session,
            send_mock_slam=args.send_mock_slam,
            worker_id=args.worker_id,
        )
    )


if __name__ == "__main__":
    main()
