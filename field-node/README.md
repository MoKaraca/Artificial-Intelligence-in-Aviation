# Field Compute Node (`field-node`)

OS-agnostic Dockerized inference, tracking, anomaly detection, and MAVLink telemetry node (CPU or NVIDIA CUDA/NVDEC/NVENC) linking a **SIYI HM30** or recorded MP4 video feed and an **ArduPilot SiK radio** (or simulator) to the TrueNAS Ground Control Station (`GCS_HTTP_URL`) and MediaMTX (`MEDIAMTX_RTSP_URL`).

For the full system architecture diagram, `best_models/` validation metrics, training codebase guide, and complete `.env` / CLI reference, see the repository root [README.md](../README.md), [best_models/MODELS_GUIDE.md](../best_models/MODELS_GUIDE.md), and the live HM30 integration report [report_video_connection.md](report_video_connection.md).

---

## 1. RTX 5050 GPU + Dual-Stream TensorRT Mode (`YOLO11l-P2` + `RT-DETR-l`)

1. Create local runtime directories, copy the trained Mission 1 weights, and create `.env`:
   ```bash
   mkdir -p videos models
   cp ../best_models/*.pt models/
   cp .env.example .env
   ```
2. Edit `.env`:
   - Set `WORKER_AUTH_TOKEN` to match your GCS server `.env`.
   - Keep `YOLO_WEIGHTS=/models/01_yolo11l_p2_sliced_best_map50.pt`, `YOLO_SECONDARY_WEIGHTS=/models/02_rtdetr_l_1080p_best_map50.pt`, and `YOLO_SECONDARY_HALF=false` (FP32).
   - Set `VIDEO_SOURCE` to `rtsp://192.168.144.25:8554/main.264` (HM30 live, `1280×720 @ 30 FPS`) or `/videos/<clip>.mp4` (recorded, e.g. `1920×1080 @ 30 FPS`).
3. Build the CUDA image and optionally compile TensorRT `.engine` files on your GPU (`2.44×` faster: `94.0 ms` / `10.64 FPS` vs `229.4 ms` / `4.36 FPS` in PyTorch `.pt` with `0.9982` recall parity):
   ```bash
   docker compose -f docker-compose.yml -f docker-compose.gpu.yml build
   docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm --no-deps \
     -v ./models:/models_rw:rw field-node \
     python -m app.export_trt \
       --primary /models_rw/01_yolo11l_p2_sliced_best_map50.pt \
       --secondary /models_rw/02_rtdetr_l_1080p_best_map50.pt \
       --frames 40
   ```
4. Launch the GPU container:
   ```bash
   docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
   ```

> **Applying `.env` edits:** No rebuild is needed — run `docker compose down` and `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d`.

---

## 2. Live SIYI HM30 & Windows SiK MAVLink Bridge

- **HM30 Video (`report_video_connection.md`):** On live `rtsp://` streams, `FfmpegRtspVideoSource` uses zero-buffer `-hwaccel cuda` decode with automatic UDP→TCP fallback, and `AsyncDetectorWrapper` runs dual-model TensorRT on a background worker while `SparseLKPropagator` tracks boxes at **`30.01 FPS`** sustained (`3.4–12.5 ms` loop, `~136–163 ms` async AI, `0` DTS warnings). Ensure `Wi-Fi` has a lower Windows `InterfaceMetric` than `Ethernet` (e.g., `10` vs `500`, Ethernet `Private`) so Tailscale stays online.
- **SiK USB Telemetry Bridge (`scripts/`):** Launch on Windows to forward raw MAVLink bytes between your SiK radio and WSL2 Docker (`host.docker.internal:14550`), with optional Mission Planner mirroring (`127.0.0.1:14551`):
  ```cmd
  scripts\run_mavlink_bridge.bat --port COM3 --baud 57600
  ```
  `run_mavlink_bridge.bat` auto-detects `PYTHON_EXE`, local `.venv`, or `python` on `PATH`.

---

## 3. Other Run Modes

- **Zero-Inference ORB-SLAM3 Test Mode:** Set `DETECTOR_MODE=none` (`NullDetector`) to verify `~29.0–29.4 FPS` passthrough and compact `1.5 s` `640×360` H.264 chunks with zero AI latency.
- **CPU Bench Mode (Synthetic Video + Sim FC):** Copy `.env.example` to `.env`, keep `DETECTOR_MODE=sim` and `VIDEO_SOURCE=synthetic`, and run `docker compose up --build`. `SimMavlinkBridge` stays stationary in `STANDBY` until an `AUTO` mission is uploaded.

---

## 4. Common Parameter Tweaks (`.env`)

- **Video input & transport**: `VIDEO_SOURCE`, `RTSP_TRANSPORT=auto|udp|tcp`, `RTSP_HWACCEL=auto|cuda|none`, `ASYNC_DETECTOR=auto|true|false`, `RTSP_PUBLISH_TRANSPORT=tcp|udp`
- **Target classes & cutoffs**: `YOLO_TARGET_CLASSES=1` (`human` only) or `all`; `YOLO_CLASS_CONF_THRESHOLDS=0:0.30,1:0.25,2:0.35,3:0.35`
- **Keyframe vs. Sparse LK speed**: `YOLO_DETECT_INTERVAL=1` (sync every frame) or `2–3` (Sparse LK interpolation)
- **ORB-SLAM3 compact chunks**: `CHUNK_RECORDING_ENABLED=true`, `CHUNK_DURATION_S=1.5`, `CHUNK_WIDTH=640`, `CHUNK_HEIGHT=360`
- **Clean label overlays**: `SHOW_CONF=true`, `SHOW_TRACK_IDS=false`, `DRAW_TRACK_TRAILS=false`
- **Colliding-chain anomaly (blue box)**: `ANOMALY_DETECTION_ENABLED=true`, `ANOMALY_MODE=chain`, `ANOMALY_MIN_PEOPLE=5`, `ANOMALY_PERSIST_S=2.0`, `ANOMALY_GRACE_S=1.0`, `ANOMALY_HOLD_S=2.0`, `ANOMALY_BOX_EXPAND=1.0`, `ANOMALY_COLOR_BGR=235,100,30`, `ANOMALY_TIME_SOURCE=auto` (or `dbscan` for legacy DBSCAN+PCA)
- **Safety gate & geofence**: `MAX_ALTITUDE_M=100.0` (`10.0` for low campus tests), `GEOFENCE_MODE=drone|fixed`, `GEOFENCE_RADIUS_M=1500.0` (`0` to disable locally)

---

## 5. Unit Tests

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm --no-deps field-node pytest -q tests/
```

Last verified result: **`37 passed in 5.46s`**.
