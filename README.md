# Aerial Human Anomaly Detection & TEKNOFEST 2026 Aviation AI

> **YTÜ `BLM3010` Ara Proje 1** (Yıldız Technical University, Computer Engineering — Dr. Erkan Uslu) & **TEKNOFEST 2026 Aviation AI (Mission 1)**.
> Real-time UAV human/vehicle/landing-pad detection, temporal crowd-anomaly detection, autonomous coverage planning, and delayed headless **C++ ORB-SLAM3** localization across a custom quadcopter, an **RTX 5050 Laptop Ground Station**, and a **TrueNAS SCALE** web server.

<p align="center">
  <a href="docs/media/flight-demo.mp4">
    <img src="docs/media/flight-demo.gif" alt="Custom quadcopter campus hover test (click for 720p MP4)" width="78%" />
  </a>
  <br />
  <sub>Campus flight test (click GIF to open <code>docs/media/flight-demo.mp4</code>, 12 s 720p H.264 highlight).</sub>
</p>

<p align="center">
  <img src="docs/media/drone-platform.jpg" alt="Custom quadcopter UAV platform" width="46%" />
  &nbsp;
  <img src="docs/media/gcs-live-flight.png" alt="Live monochrome GCS telemetry, WebRTC downlink, and GPS vs ORB-SLAM3 trails" width="49%" />
</p>

---

## Repository Branches

This repository is cleanly split into **3 dedicated branches**, one per subsystem:

| Branch | Role | Contents |
| --- | --- | --- |
| **[`laptop_ground_station`](https://github.com/MoKaraca/Artificial-Intelligence-in-Aviation/tree/laptop_ground_station)** *(default)* | Field Compute Node & System Hub | `field-node/` (CUDA NVDEC, Async TRT+LK, NVENC ULL, SiK MAVLink bridge, safety gate, `640×360` SLAM chunks), `best_models/`, flight media |
| **[`p2-YOLOV11-RT-DETR-l`](https://github.com/MoKaraca/Artificial-Intelligence-in-Aviation/tree/p2-YOLOV11-RT-DETR-l)** | Detection Models & Training | `src/aviation_ai/`, `scripts/`, `configs/`, `Model Architecture/`, `best_models/`, TEKNOFEST 2026 specs & dataset audit |
| **[`web_server`](https://github.com/MoKaraca/Artificial-Intelligence-in-Aviation/tree/web_server)** | TrueNAS GCS & ORB-SLAM3 Server | `gcs-app/` (FastAPI + monochrome React/Leaflet GCS), `slam-worker/` (headless C++ ORB-SLAM3 + Sim(3)), TrueNAS Docker Compose & MediaMTX configs |

---

## End-to-End Hardware & Network Architecture

```mermaid
flowchart LR
    CAM["SIYI HM30 Camera<br/>(192.168.144.25:8554/main.264, H.265 1280×720 @ 30 FPS)"]
    SIK["ArduPilot SiK Radio<br/>(USB Serial COMx @ 57600 baud)"]
    WIN["Laptop Host<br/>(mavlink_serial_bridge.py UDP :14550 + Mirror :14551)"]
    FN["field-node Docker (RTX 5050)<br/>NVDEC + Async TRT & Sparse LK + NVENC ULL + 640×360 Chunks"]
    TS["Private VPN / Campus LAN<br/>(<FIELD_TAILSCALE_IP> → <TRUENAS_TAILSCALE_IP>)"]
    GCS["TrueNAS gcs-app + MediaMTX<br/>(web_server branch)"]
    SLAM["TrueNAS ara-proje-slam<br/>(Headless C++ ORB-SLAM3 + Sim(3))"]

    CAM --> WIN
    SIK --> WIN
    WIN --> FN
    FN --> TS
    TS --> GCS
    GCS --> SLAM
```

### Network Endpoints & Subnets

| Subsystem | Endpoint / Port | Transport / Role |
| --- | --- | --- |
| **SIYI HM30 Camera A** *(factory default)* | `rtsp://192.168.144.25:8554/main.264` | H.265 (HEVC), `1280×720 @ 30 FPS` via LIVE555 |
| **HM30 Ground / Air Unit** *(factory default)* | `192.168.144.12` / `192.168.144.11` | `192.168.144.0/24` Ethernet subnet (metric `500`, Private) |
| **SiK Serial↔UDP MAVLink Bridge** | `host.docker.internal:14550` | Bidirectional MAVLink from USB Serial (Mission Planner mirror `:14551`) |
| **TrueNAS GCS + WebSocket** | `http://<TRUENAS_TAILSCALE_IP>:8000` | `/ws/worker` telemetry, live config (`anomaly_config`, `geofence_config`), `1.5 s` chunk upload |
| **MediaMTX RTSP Publish** | `rtsp://<TRUENAS_TAILSCALE_IP>:8554/drone` | Low-latency H.264 NVENC ULL operator stream (TCP publish default) |

See [`field-node/report_video_connection.md`](field-node/report_video_connection.md) for HM30 discovery, Windows `InterfaceMetric` routing notes, and latency logs.

---

## Models & Pipeline Summary (`best_models/`)

All production `.pt` checkpoints are included directly in [`best_models/`](best_models/) (see [`best_models/MODELS_GUIDE.md`](best_models/MODELS_GUIDE.md) for SHA-256 checksums, preprocessing, and full integration code; GPU-specific TensorRT `.engine` files are gitignored). For training scripts, architecture ablations, and dataset audits, visit the **[`p2-YOLOV11-RT-DETR-l`](https://github.com/MoKaraca/Artificial-Intelligence-in-Aviation/tree/p2-YOLOV11-RT-DETR-l)** branch.

| Checkpoint | Runtime Role | Precision | Verified Validation Benchmark | Size |
| --- | --- | --- | --- | ---: |
| `01_yolo11l_p2_sliced_best_map50.pt` | **Stream A:** `2× 1080×1080` sliced `YOLO11l-P2` | FP16 `.engine` (`batch=2`) | **`0.87623 mAP@50`** / **`0.69295 mAP@50:95`** (`8,676` slices) | `52.71 MB` |
| `02_rtdetr_l_1080p_best_map50.pt` | **Stream B:** Full-frame `RT-DETR-l` | **FP32 `.engine`** (`half=False`) | **`0.89274 mAP@50`** / **`0.62896 mAP@50:95`** (`4,338` frames) | `63.35 MB` |
| `03_pad_obstacle_classifier_mobilenetv3.pt` | **Gate 3:** `MobileNetV3-Small` pad classifier | PyTorch FP32 (`224×224`) | **`98.48%`** val accuracy (`2,033` FCP/FAL crops) | `5.92 MB` |

### Verified RTX 5050 Runtime Benchmarks

| Configuration | Latency | Effective FPS | Notes |
| --- | ---: | ---: | --- |
| **PyTorch `.pt` Dual-Stream** (`1080p`) | `229.4 ms` mean | `4.36 FPS` | Reference (`570` boxes / `40` frames) |
| **TensorRT Mixed** (`YOLO11l-P2` FP16 + `RT-DETR-l` FP32) | **`94.0 ms` mean** | **`10.64 FPS`** | **`2.44×` speedup** (`recall=0.9982`, `mean_iou=0.9936`) |
| **Live SIYI HM30 Async Docker** (`720p`) | `3.4–12.5 ms` loop | **`30.01 FPS`** | NVDEC + Async TRT + Sparse LK + NVENC ULL + `640×360` chunks |
| **ORB-SLAM3 Chunk Size** (`1.5 s` window) | `~1.55 s` cadence | — | `10–45 KB` (`720p`) / `76–242 KB` (`1080p`), `~95×` smaller than `1080p mp4v` |

### Live WebSocket Contracts (`/ws/worker`)

- **`anomaly_config` / `anomaly_config_ack`:** Dynamically update `enabled`, `min_people` (`2..100`), `persist_s`, `hold_s`, `box_expand`, and `color_bgr` mid-flight from the GCS `ANOMALIES` tab.
- **`geofence_config` / `geofence_config_ack`:** Dynamically update `mode` (`"drone"` | `"fixed"`), `radius_m` (`0` disables local fence), `center_lat`/`center_lon`, and `max_altitude_m` (`0 < x ≤ 500`) from the GCS `MISSION` tab.
- **`heartbeat`:** Continuously syncs FPS, GPU info, drone link state, active anomaly config, and active geofence config back to the browser UI.

---

## Regulations & Flight Safety Policy

- **Campus UAV Limit (YTÜ `BLM3010` Ara Proje 1):** Custom quadcopter platform `≤ 500 g` takeoff weight, planned campus flight ceiling `≤ 10 m` AGL (`MAX_ALTITUDE_M` is configurable `5–100 m` in software; set to `10.0` for low-altitude campus flights).
- **Arming Policy (*Upload Waypoints Only*):** `field-node` **never** sends `ARM` or `SET_MODE AUTO` during mission upload. The safety pilot arms, takes off manually in `LOITER`/`ALT_HOLD`, and engages `AUTO` from the RC transmitter (maintaining manual RC override at all times).
- **Dynamic Geofence Safety Gate (`field-node/app/safety_gate.py`):** Validates every uploaded waypoint against `MAX_ALTITUDE_M` and a configurable geofence (`GEOFENCE_MODE=drone` centers dynamically on live 3D GPS `fix_type >= 3`; `fixed` uses configured center coordinates; `GEOFENCE_RADIUS_M=0` disables the local software fence when relying on the autopilot's native fence).
- **TEKNOFEST 2026 §2.1.1 Compliance:** Cross-class bike+rider suppression keeps bicycle/motorcycle + rider as a single `vehicle` (`cls=0`) detection.
- **Privacy & Security:** All personal IPs, credentials, `.env` files, and local pool paths are excluded or replaced with placeholders (`<TRUENAS_TAILSCALE_IP>`, `<POOL_NAME>`, `WORKER_AUTH_TOKEN`).

---

## YTÜ Campus Aerial Dataset

> **Dataset Link:** `[DATASET_LINK_COMING_SOON]` — *Placeholder for the custom aerial image dataset captured at Yıldız Technical University (Davutpaşa Campus).*

Once published, this section will link directly to the annotated campus dataset (splits, class mapping, and capture altitude metadata). For our TEKNOFEST 2026 Mission 1 dataset audit and class remapping (`0: vehicle`, `1: human`, `2: fcp`, `3: fal`), see the [`p2-YOLOV11-RT-DETR-l`](https://github.com/MoKaraca/Artificial-Intelligence-in-Aviation/tree/p2-YOLOV11-RT-DETR-l) branch.

---

## Quick Start (`field-node` on RTX 5050 Laptop)

### Prerequisites
- Windows 10/11 with **Docker Desktop (WSL2 backend)**
- **NVIDIA Driver** + **NVIDIA Container Toolkit** (`nvidia-smi` working inside WSL2)
- Private network link (Tailscale or campus LAN) able to reach your `web_server` instance

### 1. Build & Configure

```bash
cd field-node
mkdir -p videos models
cp ../best_models/*.pt models/
cp .env.example .env
# Edit .env: set GCS_HTTP_URL, MEDIAMTX_RTSP_URL, WORKER_AUTH_TOKEN, VIDEO_SOURCE, MAVLINK_URI
docker compose -f docker-compose.yml -f docker-compose.gpu.yml build
```

### 2. Optional: Export TensorRT `.engine` Files (`2.44×` Speedup)

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm --no-deps \
  -v ./models:/models_rw:rw field-node \
  python -m app.export_trt \
    --primary /models_rw/01_yolo11l_p2_sliced_best_map50.pt \
    --secondary /models_rw/02_rtdetr_l_1080p_best_map50.pt \
    --frames 40
```

Keep **`"rtdetr"`** in `YOLO_SECONDARY_WEIGHTS` and keep **`YOLO_SECONDARY_HALF=false`** (FP32) — RT-DETR FP16 drops recall to `0.9193`.

### 3. Launch Live Field Node

```cmd
:: Optional: start Windows SiK USB MAVLink bridge (forwards to UDP :14550, Mission Planner mirror :14551)
field-node\scripts\run_mavlink_bridge.bat --port COM3 --baud 57600
```

```bash
# Start GPU field node container
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
docker logs -f --tail 40 ara-proje-field-node
```

### 4. Run Unit Tests

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm --no-deps field-node pytest -q tests/
# Latest verified run: 44/44 passed
```

---

## Branch Layout (`laptop_ground_station`)

```text
.
├── README.md                          # Project overview & field-node guide (this file)
├── docs/media/                        # Flight demo GIF/MP4, drone photo & live GCS screenshot
├── best_models/                       # Production .pt checkpoints & MODELS_GUIDE.md
└── field-node/                        # Dockerized RTX 5050 compute node (app/, scripts/, tests/)
```

For the web server (`gcs-app` + `mediamtx` + C++ `ORB-SLAM3`), switch to **[`web_server`](https://github.com/MoKaraca/Artificial-Intelligence-in-Aviation/tree/web_server)**.
For model training, datasets, and ablations, switch to **[`p2-YOLOV11-RT-DETR-l`](https://github.com/MoKaraca/Artificial-Intelligence-in-Aviation/tree/p2-YOLOV11-RT-DETR-l)**.
