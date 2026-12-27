# TrueNAS Web Server (GCS + MediaMTX + ORB-SLAM3) — `web_server`

This branch contains the complete server-side Ground Control Station stack deployed on **TrueNAS SCALE** as two independent Custom Apps sharing one ZFS dataset:
1. **`ara-proje-gcs`:** FastAPI + SQLite WAL + monochrome React/Leaflet UI (`gcs-app/`) paired with **MediaMTX** RTSP→WebRTC relay (`docker-compose.gcs.yml`, `mediamtx.yml`).
2. **`ara-proje-slam` *(UI On/Off Toggle)*:** Persistent headless **C++ `ORB-SLAM3`** worker (`slam-worker/`) consuming delayed `640×360` H.264 chunks + JSONL sidecars and posting Umeyama `Sim(3)` aligned trajectories (`docker-compose.slam.yml`).

<p align="center">
  <img src="docs/media/gcs-live-flight.png" alt="Live monochrome GCS web UI with WebRTC downlink, telemetry, and GPS vs ORB-SLAM3 trails" width="90%" />
  <br />
  <sub>Live campus flight test: monochrome React/Leaflet GCS receiving WebRTC downlink, MAVLink telemetry, and real-time ORB-SLAM3 comparison.</sub>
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

## Server Architecture

```mermaid
flowchart LR
    FN["RTX 5050 field-node<br/>(laptop_ground_station branch)"]
    MTX["MediaMTX<br/>RTSP :8554 → WebRTC :8889 / :8189"]
    GCS["gcs-app (FastAPI + SQLite WAL)<br/>HTTP/WS :8000"]
    UI["Operator Browser<br/>(Monochrome React + Leaflet)"]
    DATA["Shared ZFS Dataset<br/>(/data/sqlite, chunks, snapshots, reports, slam_vocab)"]
    SLAM["ara-proje-slam (C++ ORB-SLAM3)<br/>Sim(3) Alignment + ATE/RPE"]

    FN -- "RTSP H.264" --> MTX
    MTX -- "WebRTC" --> UI
    FN -- "WS /ws/worker + 1.5s chunks" --> GCS
    GCS -- "WS /ws/ui" --> UI
    GCS <--> DATA
    DATA <--> SLAM
    SLAM -- "POST /api/sessions/{id}/slam-poses" --> GCS
```

### Key Features
- **Coverage Path Planning (`gcs-app/backend/app/cpp_planner.py`):** Boustrophedon and Octagon planners with manual gap (`1–50 m`) or camera-auto swath spacing and live swath-band preview.
- **Flight Override Bar:** `HOLD` (`LOITER`), `RTL`, and `LAND` emergency overrides over `/ws/worker` (no auto-`ARM` or auto-`AUTO` button — pilot always controls arming and `AUTO` engagement from RC).
- **Dynamic Field-Node Control:** Live `anomaly_config` (`min_people`, `persist_s`, `hold_s`, `box_expand`, `color_bgr`) and `geofence_config` (`drone`/`fixed`, `radius_m`, `max_altitude_m`) panels with ACK verification and heartbeat sync.
- **GPS Cutoff & 1 Hz Accuracy Comparison:** Safe software `Cut GPS` freezes `Sim(3)` strictly on pre-cutoff frames, switches live tracking to ORB-SLAM3 dead-reckoning, displays optional `Ghost GPS`, computes `2D ATE RMSE` & `1s RPE RMSE` at `1 Hz`, and saves CSV/JSON reports under `/data/reports/`.
- **Headless C++ `ORB-SLAM3` (`slam-worker/`):** `mono_stream_runner.cc` (`Pangolin v0.6`, auto-resize `640×360`, `FRAME_STRIDE=2`) + stateful Atlas sub-map stitching (`SubmapStitchState`) eliminating `LOST→INIT→OK` teleports.

---

## REST & WebSocket API Summary

| Method / Path | Purpose |
| --- | --- |
| `GET /api/health` | Service status, connected field worker, active session |
| `GET /api/config` | WebRTC URL, altitude bounds, default map center |
| `POST /api/missions/plan` | Generate Boustrophedon / Octagon WGS84 waypoints |
| `POST /api/missions/upload` | Forward mission waypoints to field node (`Upload Waypoints Only`) |
| `POST /api/drone/command` | Send `hold` / `rtl` / `land` / `resume` override |
| `GET / POST /api/worker/anomaly-config` | Read / update dynamic anomaly thresholds (`anomaly_config` WS contract) |
| `GET / POST /api/worker/geofence-config` | Read / update dynamic geofence (`geofence_config` WS contract) |
| `POST /api/sessions/{id}/chunks` | Authenticated upload of `chunk_XXXXX.mp4` + `chunk_XXXXX.jsonl` |
| `POST /api/sessions/{id}/slam-poses` | Authenticated ORB-SLAM3 pose ingestion (`replace` or incremental) |
| `GET / POST /api/sessions/{id}/gps-cutoff` | Read / toggle simulated software GPS cutoff |
| `GET /api/sessions/{id}/comparison` | Live 1 Hz GPS vs. ORB-SLAM3 comparison metrics & rows (`export?format=csv|json`, `save`) |
| `WS /ws/worker` | Token-authenticated field-node channel |
| `WS /ws/ui` | Browser live-state broadcast channel |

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

## TrueNAS SCALE Deployment

1. **Prepare dataset directories** under `${DATA_ROOT}` (e.g., `/mnt/<POOL_NAME>/ara-proje/`):
   ```bash
   mkdir -p data/{sqlite,chunks,snapshots,reports,slam_vocab} config compose
   cp .env.example compose/.env
   cp mediamtx.yml config/mediamtx.yml
   cp slam-worker/config/camera.yaml config/camera.yaml
   # Edit compose/.env: set TRUENAS_TAILSCALE_IP, DATA_ROOT, and a random WORKER_AUTH_TOKEN
   ```
   *(Place `ORBvoc.txt` from `UZ-SLAMLab/ORB_SLAM3` inside `data/slam_vocab/ORBvoc.txt` — excluded from Git due to its `139 MB` size.)*

2. **Build local Docker images on TrueNAS:**
   ```bash
   docker build -t ara-proje-gcs-app:latest ./gcs-app
   docker build -f ./slam-worker/Dockerfile.orbslam3 -t ara-proje-slam-worker:latest ./slam-worker
   ```

3. **Start as two TrueNAS Custom Apps (UI start/stop toggle for SLAM):**
   - Custom App 1 (`ara-proje-gcs`): `docker-compose.gcs.yml`
   - Custom App 2 (`ara-proje-slam`): `docker-compose.slam.yml`

> **Networking note:** In TrueNAS Custom Apps with isolated Docker bridges, point `GCS_HTTP_URL` inside `ara-proje-slam` to `http://<TRUENAS_TAILSCALE_IP>:8000` (not `host.docker.internal`).

---

## Verification & Tests

```bash
# GCS backend tests (10/10 passing)
cd gcs-app && pytest -q tests

# GCS frontend build (tsc -b && vite build)
cd gcs-app/frontend && npm ci && npm run build

# SLAM worker alignment & tracking tests (12/12 passing)
cd slam-worker && pytest -q tests
```

---

## Branch Layout (`web_server`)

```text
.
├── README.md                    # TrueNAS server & API guide (this file)
├── docker-compose.gcs.yml       # Custom App 1: gcs-app + mediamtx
├── docker-compose.slam.yml      # Custom App 2: toggleable C++ ORB-SLAM3 worker
├── mediamtx.yml                 # RTSP → WebRTC relay config template
├── .env.example                 # Sanitized environment template
├── docs/media/gcs-live-flight.png
├── gcs-app/                     # FastAPI backend, React/Leaflet frontend, mock_worker, tests
└── slam-worker/                 # Headless C++ ORB-SLAM3 runner, Sim(3) alignment, camera.yaml, tests
```
