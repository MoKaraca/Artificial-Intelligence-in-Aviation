# `BLM3010` Stage 5 — Toggleable Monocular SLAM Worker (`ara-proje-slam`)

TrueNAS Custom App 2 sharing `/mnt/<POOL_NAME>/ara-proje/data` and `/mnt/<POOL_NAME>/ara-proje/config` with `ara-proje-gcs`.

- **Input:** `{DATA_DIR}/chunks/<session_id>/chunk_XXXXX.mp4` + `chunk_XXXXX.jsonl` (`capture_ts_ns`, GPS, barometric `h`).
- **Processing:** OpenCV Monocular ORB Visual Odometry (`OrbVoTracker`) or compiled C++ `ORB-SLAM3` -> Umeyama `Sim(3)` GPS alignment -> `ATE RMSE` & `RPE` keyed to original `capture_ts_ns`.
- **Output:** `POST {GCS_HTTP_URL}/api/sessions/{session_id}/slam-poses`, immediately updating the Leaflet orange dashed trajectory and telemetry `SLAM ATE`.
