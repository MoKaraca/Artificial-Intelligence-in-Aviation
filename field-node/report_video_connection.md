# HM30 Video Connection & Low-Latency Integration Report

**Date:** 2026-12-24  
**Target Stack:** SIYI HM30 (Ethernet) → `field-node` (WSL2 + Docker + RTX 5050) → Tailscale → TrueNAS GCS / MediaMTX  
**Status:** Verified live (`HTTP 200` on GCS, sustained `~30.0 FPS` ingest, `37/37` tests passing, direct Tailscale link)

---

## 1. Overview & Architecture

```mermaid
flowchart LR
    CAM["SIYI HM30 Bundled IP Cam<br/>192.168.144.25:8554/main.264<br/>H.265 (HEVC) 1280x720 @ 30 FPS"]
    AIR["HM30 Air Unit<br/>192.168.144.11"]
    GND["HM30 Ground Unit<br/>192.168.144.12"]
    NIC["Windows Ethernet<br/>192.168.144.129/24 (Private, Metric 500)"]
    FN["WSL2 Docker: ara-proje-field-node<br/>RTX 5050<br/>FFmpeg CUDA NVDEC → Async YOLO11-L-P2 + RT-DETR-L + Sparse LK<br/>→ h264_nvenc ULL (1-slot queues)"]
    TS["Tailscale Direct Tunnel<br/><FIELD_TAILSCALE_IP> ↔ <TRUENAS_TAILSCALE_IP><br/>(direct 172.28.80.36:40923)"]
    GCS["TrueNAS MediaMTX + GCS<br/>rtsp://<TRUENAS_TAILSCALE_IP>:8554/drone<br/>http://<TRUENAS_TAILSCALE_IP>:8000 (WebRTC)"]

    CAM --> AIR --> GND --> NIC --> FN --> TS --> GCS
```

---

## 2. Hardware & Network Discovery

### HM30 Ethernet Subnet (`192.168.144.0/24`)
| Component | IP Address | Status |
| :--- | :--- | :--- |
| Windows Host (`Ethernet`, Realtek PCIe GbE, InterfaceIndex `2`) | `192.168.144.129/24` (DHCP, 100 Mbps) | Up |
| HM30 Ground Unit (gateway) | `192.168.144.12` | Ping OK |
| HM30 Air Unit | `192.168.144.11` | Ping OK |
| HM30 Bundled IP Camera (Camera A) | `192.168.144.25` | Ping OK |
| Camera B (not present) | `192.168.144.26` | Unreachable |

### RTSP Stream Probe
- **Working URL:** `rtsp://192.168.144.25:8554/main.264` (LIVE555 Streaming Media)
- **Native stream:** `hevc` (H.265), `1280x720`, `yuv420p`, **`30/1` FPS**
- **Rejected/closed:** Port `554` closed; `/video1`, `/video2`, `/video0`, `/sub.264`, `/live`, `/` returned `404 Stream Not Found`
- **Socket timeout flag:** Container FFmpeg `6.1.1` uses `-timeout` (microseconds) rather than `-stimeout`
- **Hardware decode/encode probe (RTX 5050):** `-hwaccel cuda` (`HWACCEL_CUDA_OK`), `hevc_cuvid` (`HEVC_CUVID_OK`), and `h264_nvenc -zerolatency 1 -rc-lookahead 0` (`NVENC_ZL_OK`) all succeeded
- **Initial VLC check:** Launching VLC with `--no-one-instance --rtsp-tcp --network-caching=200` confirmed the live stream worked, but VLC's demux/decode pipeline produced high latency. The temporary VLC test processes were stopped before moving the stream into `field-node`.

---

## 3. Latency Bottlenecks Identified & Fixes Implemented

All code edits were applied in the authoritative repo (`field-node/`) and synced to both the Windows mirror (`<USER_DOWNLOADS>/field-node\field-node`) and WSL2 runtime (`~/field-node`). No `git commit` or `git push` was performed.

### 3.1 `app/video_ingest.py` — Zero-Buffer FFmpeg RTSP Ingest (`FfmpegRtspVideoSource`)
Replaced untuned OpenCV `VideoCapture` RTSP reads (CPU decode + default FFmpeg buffering) with a dedicated zero-buffer FFmpeg subprocess reader:
- Flags: `-fflags nobuffer+discardcorrupt -flags low_delay -flags2 fast -probesize 65536 -analyzeduration 100000 -max_delay 0 -reorder_queue_size 0 -timeout 3000000`
- Hardware decode: `-hwaccel cuda` (codec-agnostic across H.265/H.264; cached probe via `ffmpeg -hide_banner -hwaccels`)
- **Automatic UDP → TCP fallback:** Tries `udp` first (`2.5s` timeout); falls back cleanly to `tcp` when no packets arrive (e.g., WSL2 NAT or firewall blocking inbound UDP)
- Auto-reconnect on RF stalls/EOF and `1`-slot drop-oldest `PrefetchVideoSource` mailbox (`queue_size=1`, `drop_oldest=True`) for live `rtsp://` streams

### 3.2 `app/detector.py` — Decoupled Async AI + Sparse LK Tracking (`AsyncDetectorWrapper`)
Decoupled dual-model TensorRT inference (`01_yolo11l_p2_sliced_best_map50.engine` + `02_rtdetr_l_1080p_best_map50.engine`, `~136–163 ms`) from the live video path:
- Background worker thread (`detector-worker`) consumes only the **single latest frame** from a 1-slot mailbox (overwriting older unconsumed frames)
- Video thread never waits on TensorRT: it seeds `SparseLKPropagator(max_level=3)` when fresh detections arrive and propagates bounding boxes across intermediate live frames with optical flow
- Forces `detect_interval=1` inside the wrapped `YoloDetector` so the background worker runs real TensorRT on every frame it grabs

### 3.3 `app/rtsp_streamer.py` — Zero-Backlog NVENC ULL Output
- Reduced outbound encoder queue from `maxsize=2` → **`maxsize=1`** (immediately drops stale frames)
- Added `-zerolatency 1 -rc-lookahead 0` alongside `-preset p1 -tune ull -rc vbr -cq 23 -pix_fmt yuv420p -bf 0 -g 15 -fps_mode passthrough -flush_packets 1`
- Made publish transport configurable via `rtsp_transport` (`RTSP_PUBLISH_TRANSPORT`, default `tcp`)

### 3.4 `app/main.py` — Non-Blocking Live Loop
- Moved `video_src.read()` to `asyncio.to_thread` so waiting for live camera frames does not stall WebSocket/telemetry/chunk loops
- Removed artificial `frame_period` pacing sleep for live `://` streams (`await asyncio.sleep(0.0)`)
- Updated periodic `[pipeline]` logs to print both `loop=...ms` and `ai=...ms`
- Added clean `detector.close()` shutdown in `finally:`

### 3.5 `app/config.py` — New Runtime Configuration & CLI Flags
Added environment variables and `FieldNodeConfig` fields:
- `RTSP_TRANSPORT` (`auto` | `udp` | `tcp`, default `auto`) + `--rtsp-transport`
- `RTSP_HWACCEL` (`auto` | `cuda` | `none`, default `auto`)
- `ASYNC_DETECTOR` (`auto` | `true` | `false`, default `auto` — enabled automatically on live `://` streams) + `--async-detector` / `--no-async-detector`
- `RTSP_PUBLISH_TRANSPORT` (`tcp` | `udp`, default `tcp`)

### 3.6 `tests/test_async_pipeline.py` — Unit Test Coverage
Added tests verifying:
- CLI overrides for `--rtsp-transport` and `--async-detector` / `--no-async-detector`
- `FfmpegRtspVideoSource._build_cmd()` low-latency flags and `-hwaccel cuda` toggle
- `create_video_source()` RTSP wiring (`FfmpegRtspVideoSource` + 1-slot `drop_oldest` mailbox)
- `AsyncDetectorWrapper` non-blocking return (`< 30 ms` against an `80 ms` mock detector) and Sparse LK propagation on shifted frames

### 3.7 WSL2 `~/field-node/.env` (backup at `~/field-node/.env.bak`)
Updated to native HM30 parameters while keeping anomaly detection, ORB-SLAM3 chunk recording, and simulated MAVLink enabled:
```env
VIDEO_SOURCE=rtsp://192.168.144.25:8554/main.264
VIDEO_WIDTH=1280
VIDEO_HEIGHT=720
VIDEO_FPS=30
RTSP_TRANSPORT=auto
RTSP_HWACCEL=auto
ASYNC_DETECTOR=auto
RTSP_PUBLISH_TRANSPORT=tcp
DETECTOR_MODE=yolo
ANOMALY_DETECTION_ENABLED=true
CHUNK_RECORDING_ENABLED=true
MAVLINK_URI=sim
```

---

## 4. Windows Networking & Tailscale Root-Cause Fix

### Problem
Opening `http://<TRUENAS_TAILSCALE_IP>:8000` timed out (`ERR_CONNECTION_TIMED_OUT`). Diagnosis showed:
1. Plugging in the HM30 Ethernet cable gave `Ethernet` (gateway `192.168.144.12`, no internet) **`InterfaceMetric 35`**, which outranked `Wi-Fi` (gateway `<ROUTER_GATEWAY_IP>`, **`InterfaceMetric 50`**). Windows attempted to route internet/Tailscale traffic through the HM30.
2. Tailscale was logged out (`unexpected state: NoState`, IP `169.254.83.107`), unable to reach `controlplane.tailscale.com`.

### Fix Applied
Executed in Administrator PowerShell to keep `192.168.144.x` on HM30 Ethernet while routing internet/Tailscale over Wi-Fi, and set Ethernet to `Private`:
```powershell
Set-NetIPInterface -InterfaceIndex 2 -InterfaceMetric 500
Set-NetIPInterface -InterfaceIndex 9 -InterfaceMetric 10
Set-NetConnectionProfile -InterfaceIndex 2 -NetworkCategory Private
```
Then signed back in to Tailscale, restoring a direct peer-to-peer connection:
- `Ethernet` (Index `2`): `InterfaceMetric 500`, `NetworkCategory: Private`
- `Wi-Fi` (Index `9`): `InterfaceMetric 10`
- `truenas-scale` (`<TRUENAS_TAILSCALE_IP>`): `active; direct 172.28.80.36:40923`

---

## 5. Verification & Live Metrics

| Check | Result |
| :--- | :--- |
| Container unit tests (`pytest -q` in `ara-proje-field-node:cuda`) | **`37 passed in 5.46s`** |
| TrueNAS GCS dashboard (`http://<TRUENAS_TAILSCALE_IP>:8000`) | **`HTTP 200`** |
| Tailscale peer status (`<TRUENAS_TAILSCALE_IP>`) | **`active; direct 172.28.80.36:40923`** |
| Sustained frame count | **`17,640+` frames** processed continuously |
| Actual wall-clock frame rate (`frame=16860 → 17640`) | **`30.01 FPS`** (`780 frames / 25.995s`) |
| Video loop latency (`loop=...ms`) | **`3.4–12.5 ms`** on fast frames (`~35–58 ms` bursts when LK/encode/copy align) |
| Background dual-model TensorRT time (`ai=...ms`) | **`~136–163 ms`** (non-blocking) |
| ORB-SLAM3 chunk uploads | **`392+` chunks** uploaded cleanly (`10–45 KB` each) |
| Container resources (`ara-proje-field-node`) | **`206.7%` CPU**, **`1.51 GiB / 7.562 GiB` RAM** |
| FFmpeg RTSP output errors | **`0`** `Non-monotonic DTS` warnings |

> **Notes:**
> - **UDP fallback:** Inside WSL2 NAT, `RTSP_TRANSPORT=auto` timed out on UDP after `2.5s` and fell back cleanly to zero-buffer TCP with `-hwaccel cuda`. If direct UDP ingest is ever required to avoid RF TCP retransmission stalls, enable WSL2 mirrored networking (`networkingMode=mirrored` in `%USERPROFILE%\.wslconfig`) as a future option.
> - **Displayed `fps=` EMA:** Individual loop iterations reading from the 1-slot prefetch queue sometimes log instantaneous `fps=` values of `50–110`; actual wall-clock timestamps confirm a steady `30.0 FPS` matching the HM30 camera.

---

## 6. Quick Field-Deployment Checklist

1. **Attach antennas** to HM30 Air & Ground Units, power on, and verify solid RF link.
2. **Connect HM30 Ground Unit LAN → Laptop Ethernet.**
3. **Confirm routing & firewall (if metrics ever reset):**
   ```powershell
   Get-NetRoute -DestinationPrefix '0.0.0.0/0' | Select InterfaceAlias, InterfaceIndex, NextHop, InterfaceMetric
   ```
   Ensure `Wi-Fi` has a **lower** `InterfaceMetric` than `Ethernet` (e.g., `10` vs `500`), and `Ethernet` is `Private`.
4. **Confirm Tailscale is active** and `truenas-scale` (`<TRUENAS_TAILSCALE_IP>`) is reachable.
5. **Start Docker Desktop**, then launch `field-node` from WSL2:
   ```bash
   cd ~/field-node
   docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
   ```
6. **Open GCS WebRTC dashboard:** `http://<TRUENAS_TAILSCALE_IP>:8000`
7. **Check live health & latency:**
   ```bash
   docker logs -f --tail 40 ara-proje-field-node
   docker stats --no-stream ara-proje-field-node
   ```
