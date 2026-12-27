"""Lightweight Windows Serial<->UDP MAVLink bridge for SiK telemetry radios.

Forwards raw MAVLink bytes bidirectionally between an ArduPilot SiK USB radio
(e.g., COM3 @ 57600 baud) and UDP 0.0.0.0:14550 (reached by WSL2 Docker via
host.docker.internal:14550). Optionally mirrors autopilot telemetry to a second
UDP port (default 127.0.0.1:14551) so Mission Planner can stay open as backup.
"""

from __future__ import annotations

import argparse
import socket
import threading
import time

import serial  # type: ignore[import-untyped]


class SerialUdpMavlinkBridge:
    """Bidirectional raw-byte bridge between a serial port and UDP peers."""

    def __init__(
        self,
        port: str,
        baud: int = 57600,
        udp_bind: str = "0.0.0.0",
        udp_port: int = 14550,
        mirror_host: str = "127.0.0.1",
        mirror_port: int = 14551,
    ) -> None:
        self._port = port
        self._baud = int(baud)
        self._udp_bind = udp_bind
        self._udp_port = int(udp_port)
        self._mirror_addr = (mirror_host, int(mirror_port)) if int(mirror_port) > 0 else None

        self._stop = threading.Event()
        self._ser_lock = threading.Lock()
        self._ser: serial.Serial | None = None
        self._peer_lock = threading.Lock()
        self._peers: dict[tuple[str, int], float] = {}
        self._peer_ttl_s = 15.0
        self._serial_stall_s = 8.0

        self._stat_lock = threading.Lock()
        self._rx_bytes = 0
        self._rx_pkts = 0
        self._tx_bytes = 0
        self._tx_pkts = 0

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((self._udp_bind, self._udp_port))
        self._sock.settimeout(0.25)

    def _serial_loop(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            ser: serial.Serial | None = None
            try:
                ser = serial.Serial(self._port, self._baud, timeout=0.05, write_timeout=0.5)
                with self._ser_lock:
                    self._ser = ser
                backoff = 1.0
                print(
                    f"[bridge] Serial CONNECTED: {self._port}@{self._baud} "
                    f"<-> UDP {self._udp_bind}:{self._udp_port}"
                    + (
                        f" (mirror -> {self._mirror_addr[0]}:{self._mirror_addr[1]})"
                        if self._mirror_addr
                        else ""
                    )
                )
                last_rx_t = time.monotonic()
                while not self._stop.is_set():
                    data = ser.read(4096)
                    now = time.monotonic()
                    if not data:
                        if (now - last_rx_t) >= self._serial_stall_s:
                            print(
                                f"[bridge] Serial RX stalled for {self._serial_stall_s:.0f}s; "
                                f"reopening {self._port}..."
                            )
                            break
                        continue
                    last_rx_t = now
                    with self._peer_lock:
                        stale = [
                            addr for addr, ts in self._peers.items() if (now - ts) > self._peer_ttl_s
                        ]
                        for addr in stale:
                            del self._peers[addr]
                        targets = set(self._peers.keys())
                    if self._mirror_addr is not None:
                        targets.add(self._mirror_addr)
                    for target in targets:
                        try:
                            self._sock.sendto(data, target)
                        except OSError:
                            pass
                    with self._stat_lock:
                        self._rx_bytes += len(data)
                        self._rx_pkts += 1
            except (serial.SerialException, OSError) as exc:
                print(f"[bridge] Serial disconnected ({exc}); retrying in {backoff:.1f}s...")
                time.sleep(backoff)
                backoff = min(3.0, backoff * 1.5)
            finally:
                with self._ser_lock:
                    self._ser = None
                if ser is not None:
                    try:
                        ser.close()
                    except Exception:
                        pass

    def _udp_loop(self) -> None:
        while not self._stop.is_set():
            try:
                data, addr = self._sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                if self._stop.is_set():
                    break
                continue

            if not data:
                continue

            with self._peer_lock:
                is_new = addr not in self._peers
                self._peers[addr] = time.monotonic()
            if is_new:
                print(f"[bridge] UDP peer connected: {addr[0]}:{addr[1]}")

            with self._ser_lock:
                ser = self._ser
                if ser is not None and ser.is_open:
                    try:
                        ser.write(data)
                        with self._stat_lock:
                            self._tx_bytes += len(data)
                            self._tx_pkts += 1
                    except (serial.SerialException, OSError):
                        pass

    def _stats_loop(self) -> None:
        interval_s = 5.0
        while not self._stop.wait(interval_s):
            with self._ser_lock:
                ser_ok = self._ser is not None and self._ser.is_open
            with self._peer_lock:
                now = time.monotonic()
                active_peers = [
                    f"{a[0]}:{a[1]}"
                    for a, ts in sorted(self._peers.items())
                    if (now - ts) <= self._peer_ttl_s
                ]
                peer_str = ",".join(active_peers) if active_peers else "none"
            with self._stat_lock:
                rxb, rxp, txb, txp = self._rx_bytes, self._rx_pkts, self._tx_bytes, self._tx_pkts
                self._rx_bytes = self._rx_pkts = self._tx_bytes = self._tx_pkts = 0
            print(
                f"[bridge] {self._port}@{self._baud} <-> UDP :{self._udp_port} | "
                f"serial={'CONNECTED' if ser_ok else 'DISCONNECTED'} | peers={peer_str} | "
                f"rx={rxb / interval_s:.0f} B/s ({rxp / interval_s:.1f} pkt/s) "
                f"tx={txb / interval_s:.0f} B/s ({txp / interval_s:.1f} pkt/s)"
            )

    def run_forever(self) -> None:
        threads = [
            threading.Thread(target=self._serial_loop, name="serial-rx", daemon=True),
            threading.Thread(target=self._udp_loop, name="udp-rx", daemon=True),
            threading.Thread(target=self._stats_loop, name="bridge-stats", daemon=True),
        ]
        for t in threads:
            t.start()
        print(
            f"[bridge] Starting {self._port}@{self._baud} <-> UDP {self._udp_bind}:{self._udp_port}"
            " (Ctrl+C to stop)"
        )
        try:
            while not self._stop.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\n[bridge] Shutting down...")
        finally:
            self.close()

    def close(self) -> None:
        self._stop.set()
        with self._ser_lock:
            if self._ser is not None:
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
        try:
            self._sock.close()
        except OSError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Windows Serial<->UDP MAVLink bridge for ArduPilot SiK telemetry radios."
    )
    parser.add_argument("--port", required=True, help="Serial COM port, e.g. COM3")
    parser.add_argument("--baud", type=int, default=57600, help="Serial baud rate (default: 57600)")
    parser.add_argument("--udp-bind", default="0.0.0.0", help="UDP bind address (default: 0.0.0.0)")
    parser.add_argument("--udp-port", type=int, default=14550, help="UDP port (default: 14550)")
    parser.add_argument(
        "--mirror-host", default="127.0.0.1", help="Backup GCS mirror host (default: 127.0.0.1)"
    )
    parser.add_argument(
        "--mirror-port",
        type=int,
        default=14551,
        help="Backup GCS mirror UDP port for Mission Planner (0 to disable, default: 14551)",
    )
    args = parser.parse_args()

    bridge = SerialUdpMavlinkBridge(
        port=args.port,
        baud=args.baud,
        udp_bind=args.udp_bind,
        udp_port=args.udp_port,
        mirror_host=args.mirror_host,
        mirror_port=args.mirror_port,
    )
    bridge.run_forever()


if __name__ == "__main__":
    main()
