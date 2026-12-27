"""WebSocket connection registry and mission command bridge."""

import asyncio
from datetime import datetime, timezone
from typing import Any
from fastapi import WebSocket


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class WsManager:
    """Tracks connected browser UI clients and the active field compute worker."""

    def __init__(self) -> None:
        self._ui_clients: set[WebSocket] = set()
        self._worker_ws: WebSocket | None = None
        self._worker_meta: dict[str, Any] = {}
        self._pending_acks: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._pending_cmd_acks: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._pending_anomaly_cfg_acks: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._pending_geofence_cfg_acks: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._anomaly_config: dict[str, Any] = {
            "enabled": True,
            "min_people": 5,
            "persist_s": 2.0,
            "hold_s": 2.0,
            "box_expand": 1.0,
            "color_bgr": [235, 100, 30],
        }
        self._geofence_config: dict[str, Any] = {
            "mode": "drone",
            "center_lat": 41.0255,
            "center_lon": 28.8895,
            "radius_m": 1500.0,
            "max_altitude_m": 100.0,
        }

    @property
    def worker_connected(self) -> bool:
        return self._worker_ws is not None

    @property
    def anomaly_config(self) -> dict[str, Any]:
        return {
            **self._anomaly_config,
            "color_bgr": list(self._anomaly_config.get("color_bgr", [235, 100, 30])),
        }

    @property
    def geofence_config(self) -> dict[str, Any]:
        return dict(self._geofence_config)

    def worker_status_payload(self) -> dict[str, Any]:
        return {
            "type": "worker_status",
            "connected": self._worker_ws is not None,
            "worker": dict(self._worker_meta) if self._worker_ws is not None else None,
            "anomaly_config": self.anomaly_config,
            "geofence_config": self.geofence_config,
        }

    async def register_ui(self, ws: WebSocket) -> None:
        self._ui_clients.add(ws)
        await ws.send_json(self.worker_status_payload())

    def unregister_ui(self, ws: WebSocket) -> None:
        self._ui_clients.discard(ws)

    async def broadcast_ui(self, payload: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self._ui_clients):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._ui_clients.discard(ws)

    async def register_worker(self, ws: WebSocket, worker_id: str = "rtx5050-field") -> None:
        self._worker_ws = ws
        self._worker_meta = {
            "worker_id": worker_id,
            "fps": 0.0,
            "gpu_name": "",
            "drone_connected": False,
            "connected_at": _utc_now(),
            "last_heartbeat": _utc_now(),
        }
        await self.broadcast_ui(self.worker_status_payload())

    async def update_worker_heartbeat(self, data: dict[str, Any]) -> None:
        meta_update: dict[str, Any] = {
            "worker_id": str(data.get("worker_id") or self._worker_meta.get("worker_id", "field")),
            "fps": float(data.get("fps", 0.0)),
            "gpu_name": str(data.get("gpu_name", "")),
            "drone_connected": bool(data.get("drone_connected", False)),
            "last_heartbeat": _utc_now(),
        }
        if "anomaly_enabled" in data:
            val = bool(data["anomaly_enabled"])
            self._anomaly_config["enabled"] = val
            meta_update["anomaly_enabled"] = val
        if "anomaly_min_people" in data and data["anomaly_min_people"] is not None:
            try:
                val = int(data["anomaly_min_people"])
                self._anomaly_config["min_people"] = val
                meta_update["anomaly_min_people"] = val
            except (TypeError, ValueError):
                pass
        if "anomaly_persist_s" in data and data["anomaly_persist_s"] is not None:
            try:
                val = float(data["anomaly_persist_s"])
                self._anomaly_config["persist_s"] = val
                meta_update["anomaly_persist_s"] = val
            except (TypeError, ValueError):
                pass
        if "anomaly_hold_s" in data and data["anomaly_hold_s"] is not None:
            try:
                val = float(data["anomaly_hold_s"])
                self._anomaly_config["hold_s"] = val
                meta_update["anomaly_hold_s"] = val
            except (TypeError, ValueError):
                pass
        if "anomaly_box_expand" in data and data["anomaly_box_expand"] is not None:
            try:
                val = float(data["anomaly_box_expand"])
                self._anomaly_config["box_expand"] = val
                meta_update["anomaly_box_expand"] = val
            except (TypeError, ValueError):
                pass
        if isinstance(data.get("anomaly_color_bgr"), list) and len(data["anomaly_color_bgr"]) == 3:
            try:
                bgr = [max(0, min(255, int(c))) for c in data["anomaly_color_bgr"]]
                self._anomaly_config["color_bgr"] = bgr
                meta_update["anomaly_color_bgr"] = bgr
            except (TypeError, ValueError):
                pass
        if data.get("geofence_mode") in ("drone", "fixed"):
            val = str(data["geofence_mode"])
            self._geofence_config["mode"] = val
            meta_update["geofence_mode"] = val
        if "geofence_center_lat" in data and data["geofence_center_lat"] is not None:
            try:
                val = float(data["geofence_center_lat"])
                self._geofence_config["center_lat"] = val
                meta_update["geofence_center_lat"] = val
            except (TypeError, ValueError):
                pass
        if "geofence_center_lon" in data and data["geofence_center_lon"] is not None:
            try:
                val = float(data["geofence_center_lon"])
                self._geofence_config["center_lon"] = val
                meta_update["geofence_center_lon"] = val
            except (TypeError, ValueError):
                pass
        if "geofence_radius_m" in data and data["geofence_radius_m"] is not None:
            try:
                val = float(data["geofence_radius_m"])
                self._geofence_config["radius_m"] = val
                meta_update["geofence_radius_m"] = val
            except (TypeError, ValueError):
                pass
        if "max_altitude_m" in data and data["max_altitude_m"] is not None:
            try:
                val = float(data["max_altitude_m"])
                self._geofence_config["max_altitude_m"] = val
                meta_update["max_altitude_m"] = val
            except (TypeError, ValueError):
                pass
        self._worker_meta.update(meta_update)
        await self.broadcast_ui(self.worker_status_payload())

    async def unregister_worker(self, ws: WebSocket) -> None:
        if self._worker_ws is ws:
            self._worker_ws = None
            self._worker_meta = {}
            for fut in self._pending_acks.values():
                if not fut.done():
                    fut.set_result({"accepted": False, "reason": "Field worker disconnected"})
            self._pending_acks.clear()
            for fut in self._pending_cmd_acks.values():
                if not fut.done():
                    fut.set_result({"accepted": False, "reason": "Field worker disconnected"})
            self._pending_cmd_acks.clear()
            for fut in self._pending_anomaly_cfg_acks.values():
                if not fut.done():
                    fut.set_result(
                        {
                            "accepted": False,
                            "reason": "Field worker disconnected",
                            "config": self.anomaly_config,
                        }
                    )
            self._pending_anomaly_cfg_acks.clear()
            for fut in self._pending_geofence_cfg_acks.values():
                if not fut.done():
                    fut.set_result(
                        {
                            "accepted": False,
                            "reason": "Field worker disconnected",
                            "config": self.geofence_config,
                        }
                    )
            self._pending_geofence_cfg_acks.clear()
            await self.broadcast_ui(self.worker_status_payload())

    def resolve_mission_ack(self, ack: dict[str, Any]) -> None:
        mission_id = str(ack.get("mission_id") or "")
        fut = self._pending_acks.get(mission_id)
        if fut and not fut.done():
            fut.set_result(
                {
                    "accepted": bool(ack.get("accepted", False)),
                    "reason": str(ack.get("reason", "")),
                    "waypoint_count": int(ack.get("waypoint_count", 0)),
                }
            )

    def resolve_command_ack(self, ack: dict[str, Any]) -> None:
        command_id = str(ack.get("command_id") or "")
        fut = self._pending_cmd_acks.get(command_id)
        if fut and not fut.done():
            fut.set_result(
                {
                    "accepted": bool(ack.get("accepted", False)),
                    "reason": str(ack.get("reason", "")),
                    "action": str(ack.get("action", "")),
                }
            )

    def resolve_anomaly_config_ack(self, ack: dict[str, Any]) -> None:
        cfg = ack.get("config")
        if isinstance(cfg, dict):
            self._anomaly_config.update(cfg)
            if isinstance(cfg.get("color_bgr"), list) and len(cfg["color_bgr"]) == 3:
                self._anomaly_config["color_bgr"] = [
                    max(0, min(255, int(c))) for c in cfg["color_bgr"]
                ]
        request_id = str(ack.get("request_id") or "")
        fut = self._pending_anomaly_cfg_acks.get(request_id)
        if fut and not fut.done():
            fut.set_result(
                {
                    "accepted": bool(ack.get("accepted", False)),
                    "reason": str(ack.get("reason", "")),
                    "config": self.anomaly_config,
                }
            )

    def resolve_geofence_config_ack(self, ack: dict[str, Any]) -> None:
        cfg = ack.get("config")
        if isinstance(cfg, dict):
            self._geofence_config.update(cfg)
        request_id = str(ack.get("request_id") or "")
        fut = self._pending_geofence_cfg_acks.get(request_id)
        if fut and not fut.done():
            fut.set_result(
                {
                    "accepted": bool(ack.get("accepted", False)),
                    "reason": str(ack.get("reason", "")),
                    "config": self.geofence_config,
                }
            )

    async def send_mission_to_worker(
        self, mission_id: str, waypoints: list[dict[str, Any]], timeout_s: float = 8.0
    ) -> dict[str, Any]:
        if self._worker_ws is None:
            return {"ok": False, "status": "no_worker", "error": "No field worker connected"}

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_acks[mission_id] = fut
        try:
            await self._worker_ws.send_json(
                {
                    "type": "mission_upload",
                    "mission_id": mission_id,
                    "waypoints": waypoints,
                }
            )
            ack = await asyncio.wait_for(fut, timeout=timeout_s)
            return {
                "ok": ack["accepted"],
                "status": "uploaded" if ack["accepted"] else "rejected",
                "reason": ack.get("reason", ""),
                "waypoint_count": ack.get("waypoint_count", len(waypoints)),
            }
        except asyncio.TimeoutError:
            return {"ok": False, "status": "timeout", "error": "Timed out waiting for worker ACK"}
        finally:
            self._pending_acks.pop(mission_id, None)

    async def send_drone_command(
        self, command_id: str, action: str, timeout_s: float = 8.0
    ) -> dict[str, Any]:
        if self._worker_ws is None:
            return {"ok": False, "status": "no_worker", "error": "No field worker connected"}

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_cmd_acks[command_id] = fut
        try:
            await self._worker_ws.send_json(
                {
                    "type": "drone_command",
                    "command_id": command_id,
                    "action": action,
                }
            )
            ack = await asyncio.wait_for(fut, timeout=timeout_s)
            return {
                "ok": ack["accepted"],
                "status": "accepted" if ack["accepted"] else "rejected",
                "action": action,
                "reason": ack.get("reason", ""),
            }
        except asyncio.TimeoutError:
            return {"ok": False, "status": "timeout", "error": "Timed out waiting for worker ACK"}
        finally:
            self._pending_cmd_acks.pop(command_id, None)

    async def send_anomaly_config(
        self, request_id: str, patch: dict[str, Any], timeout_s: float = 8.0
    ) -> dict[str, Any]:
        if self._worker_ws is None:
            return {
                "ok": False,
                "status": "no_worker",
                "error": "No field worker connected",
                "config": self.anomaly_config,
            }

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_anomaly_cfg_acks[request_id] = fut
        try:
            payload = {"type": "anomaly_config", "request_id": request_id, **patch}
            await self._worker_ws.send_json(payload)
            ack = await asyncio.wait_for(fut, timeout=timeout_s)
            return {
                "ok": ack["accepted"],
                "status": "accepted" if ack["accepted"] else "rejected",
                "reason": ack.get("reason", ""),
                "config": ack.get("config", self.anomaly_config),
            }
        except asyncio.TimeoutError:
            return {
                "ok": False,
                "status": "timeout",
                "error": "Timed out waiting for worker ACK",
                "config": self.anomaly_config,
            }
        finally:
            self._pending_anomaly_cfg_acks.pop(request_id, None)

    async def send_geofence_config(
        self, request_id: str, patch: dict[str, Any], timeout_s: float = 8.0
    ) -> dict[str, Any]:
        if self._worker_ws is None:
            return {
                "ok": False,
                "status": "no_worker",
                "error": "No field worker connected",
                "config": self.geofence_config,
            }

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_geofence_cfg_acks[request_id] = fut
        try:
            payload = {"type": "geofence_config", "request_id": request_id, **patch}
            await self._worker_ws.send_json(payload)
            ack = await asyncio.wait_for(fut, timeout=timeout_s)
            return {
                "ok": ack["accepted"],
                "status": "accepted" if ack["accepted"] else "rejected",
                "reason": ack.get("reason", ""),
                "config": ack.get("config", self.geofence_config),
            }
        except asyncio.TimeoutError:
            return {
                "ok": False,
                "status": "timeout",
                "error": "Timed out waiting for worker ACK",
                "config": self.geofence_config,
            }
        finally:
            self._pending_geofence_cfg_acks.pop(request_id, None)
