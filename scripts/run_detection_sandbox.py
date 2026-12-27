"""Local Windows test runner for normal detection and colliding-chain anomaly detection.

Edit the CONFIG block below to change your MP4 video path or any detection/anomaly setting,
then run with your project .venv:
    ..\\.venv\\Scripts\\python.exe run_test.py

Live window hotkeys:
    a          Toggle anomaly detection ON / OFF
    + or =     Increase ANOMALY_MIN_PEOPLE by 1
    -          Decrease ANOMALY_MIN_PEOPLE by 1 (minimum 2)
    [ / ]      Decrease / increase human confidence threshold by 0.05
    Space      Pause / resume video
    n          Step forward 1 frame while paused
    r          Restart video from START_SECOND
    q / Esc    Quit
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

# ==============================================================================
# CONFIG — Edit your video path and all parameters here
# ==============================================================================
VIDEO_PATH = "path/to/video.mp4"  # Override via --video <path>
START_SECOND = 0.0            # Seek directly to this timestamp in the MP4
MAX_FRAMES = 0                # 0 = play until end of video
VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080

# Shared repository modules & local (gitignored) model weights
REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
MODELS_DIR = REPO_ROOT / "best_models"
PRIMARY_WEIGHTS = str(MODELS_DIR / "01_yolo11l_p2_sliced_best_map50.pt")
SECONDARY_WEIGHTS = str(MODELS_DIR / "02_rtdetr_l_1080p_best_map50.pt")

# Detection settings
USE_SECONDARY_RTDETR = True   # True = dual-stream YOLO11l-P2 + RT-DETR-l; False = faster YOLO11l-P2 only
USE_SLICING = True
INCLUDE_FULL_FRAME = True
YOLO_IMGSZ = 1088
DETECT_INTERVAL = 1           # 1 = run detector every frame; 2-3 = faster with Sparse LK between keyframes
YOLO_TRACKER = "bytetrack.yaml"
TARGET_CLASSES: tuple[int, ...] | None = (1,)  # (1,) = human only; None = all classes (vehicle/human/fcp/fal)
CLASS_CONF_THRESHOLDS: dict[int, float] = {0: 0.70, 1: 0.70, 2: 0.70, 3: 0.70}

# Anomaly detection settings
ANOMALY_ENABLED = True
ANOMALY_MODE = "chain"        # "chain" (colliding human boxes) or "dbscan" (legacy altitude DBSCAN+PCA)
ANOMALY_MIN_PEOPLE = 5        # 5 = more than 4 people colliding in a chain (lower/raise anytime)
ANOMALY_PERSIST_S = 2.0       # Seconds the colliding chain must persist before turning into ANOMALY
ANOMALY_GRACE_S = 1.0         # Brief flicker tolerance window (seconds) before resetting timer
ANOMALY_HOLD_S = 2.0          # Seconds to keep a confirmed ANOMALY fixed in the same place
ANOMALY_BOX_EXPAND = 1.0      # 1.0 = strict raw bounding-box collision; >1.0 expands boxes symmetrically
ANOMALY_TIME_SOURCE = "video" # "video" = MP4 frame time (frame_idx / fps); "wall" = real stopwatch

# Display & recording settings
SHOW_CONF = True
SHOW_TRACK_IDS = False
DRAW_TRACK_TRAILS = False
DEBUG_SLICE_OVERLAY = False
SHOW_WINDOW = True
WINDOW_MAX_WIDTH = 1280
ANOMALY_COLOR_BGR = (235, 100, 30)  # Blue in OpenCV BGR format
SAVE_OUTPUT_MP4 = False
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
# ==============================================================================

if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from aviation_ai.detection.anomaly_classifier import (  # noqa: E402
    AnomalyCluster,
    CollisionChainAnomalyTracker,
    annotate_frame,
    classify_clusters,
)
from aviation_ai.detection.detector import YoloDetector  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local MP4 sandbox for testing human detection and colliding-chain anomaly detection."
    )
    parser.add_argument("--video", type=str, default=None, help="Override VIDEO_PATH.")
    parser.add_argument("--start-second", type=float, default=None, help="Override START_SECOND.")
    parser.add_argument("--max-frames", type=int, default=None, help="Override MAX_FRAMES (0 = full video).")
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV preview window.")
    parser.add_argument("--save", action="store_true", help="Save annotated MP4 + JSON anomaly event log.")
    parser.add_argument("--no-anomaly", action="store_true", help="Start with anomaly detection OFF.")
    parser.add_argument("--min-people", type=int, default=None, help="Override ANOMALY_MIN_PEOPLE.")
    parser.add_argument("--persist-s", type=float, default=None, help="Override ANOMALY_PERSIST_S.")
    parser.add_argument("--hold-s", type=float, default=None, help="Override ANOMALY_HOLD_S.")
    parser.add_argument("--conf", type=float, default=None, help="Override human confidence threshold.")
    parser.add_argument("--no-secondary", action="store_true", help="Disable Stream B RT-DETR-l.")
    parser.add_argument("--detect-interval", type=int, default=None, help="Override DETECT_INTERVAL.")
    return parser.parse_args()


def _draw_footer_bar(
    img: np.ndarray,
    anomaly_enabled: bool,
    anomaly_mode: str,
    min_people: int,
    persist_s: float,
    human_conf: float,
    paused: bool,
) -> np.ndarray:
    h, w = img.shape[:2]
    bar_h = 34
    canvas = img.copy()
    cv2.rectangle(canvas, (0, h - bar_h), (w, h), (15, 18, 25), -1)
    anom_txt = f"ON ({anomaly_mode}: >={min_people} ppl, {persist_s:.1f}s)" if anomaly_enabled else "OFF"
    pause_txt = "  [PAUSED]" if paused else ""
    text = (
        f"ANOMALY:{anom_txt}  CONF:{human_conf:.2f}{pause_txt}   |   "
        "[a] anomaly  [+/-] min_people  [[/]] conf  [Space] pause  [n] step  [r] restart  [q] quit"
    )
    cv2.putText(
        canvas,
        text,
        (12, h - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (226, 232, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _recolor_anomaly_boxes(
    img: np.ndarray,
    clusters: list[AnomalyCluster],
    color_bgr: tuple[int, int, int],
) -> None:
    """Redraw anomaly boxes and label pills in-place using a custom BGR color."""
    frame_h, frame_w = img.shape[:2]
    for c in clusters:
        x1, y1, x2, y2 = c.bbox_xyxy
        if c.duration_s > 0.0:
            cv2.rectangle(img, (x1, y1), (x2, y2), color_bgr, 3)
            tag = f"ANOMALY ({c.person_count} humans | {c.duration_s:.1f}s)"
            (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.60, 2)
            pill_h = th + baseline + 6
            py2 = max(pill_h, y1)
            py1 = max(0, py2 - pill_h)
            px2 = min(frame_w - 1, x1 + tw + 10)
            px1 = max(0, min(x1, px2 - tw - 10))
            cv2.rectangle(img, (px1, py1), (px2, py2), color_bgr, -1)
            cv2.putText(
                img,
                tag,
                (px1 + 4, py2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        elif c.risk_level == "high":
            cv2.rectangle(img, (x1, y1), (x2, y2), color_bgr, 2)
            tag = f"{c.classification} ({c.person_count} pax | AR {c.aspect_ratio:.2f})"
            cv2.rectangle(img, (x1, max(0, y1 - 22)), (min(frame_w - 1, x1 + 310), y1), color_bgr, -1)
            cv2.putText(
                img,
                tag,
                (x1 + 5, max(14, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )


def _open_capture(video_path: str, start_second: float) -> tuple[cv2.VideoCapture, float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if src_fps <= 0.0 or src_fps > 240.0:
        src_fps = 30.0
    if start_second > 0.0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_second * 1000.0)
    return cap, src_fps


def _build_chain_tracker(
    min_people: int,
    persist_s: float,
    hold_s: float,
) -> CollisionChainAnomalyTracker:
    return CollisionChainAnomalyTracker(
        min_people=min_people,
        persist_s=persist_s,
        grace_s=ANOMALY_GRACE_S,
        box_expand=ANOMALY_BOX_EXPAND,
        hold_s=hold_s,
    )


def main() -> None:
    args = _parse_args()

    video_path = args.video or VIDEO_PATH
    start_second = START_SECOND if args.start_second is None else max(0.0, float(args.start_second))
    max_frames = MAX_FRAMES if args.max_frames is None else max(0, int(args.max_frames))
    show_window = SHOW_WINDOW and not args.headless
    save_output = SAVE_OUTPUT_MP4 or args.save
    anomaly_enabled = ANOMALY_ENABLED and not args.no_anomaly
    anomaly_mode = ANOMALY_MODE.strip().lower()
    min_people = max(2, ANOMALY_MIN_PEOPLE if args.min_people is None else int(args.min_people))
    persist_s = max(0.0, ANOMALY_PERSIST_S if args.persist_s is None else float(args.persist_s))
    hold_s = max(0.0, ANOMALY_HOLD_S if args.hold_s is None else float(args.hold_s))
    use_secondary = USE_SECONDARY_RTDETR and not args.no_secondary
    detect_interval = max(1, DETECT_INTERVAL if args.detect_interval is None else int(args.detect_interval))

    thresholds = dict(CLASS_CONF_THRESHOLDS)
    if args.conf is not None:
        thresholds[1] = max(0.05, min(0.95, float(args.conf)))

    if not Path(video_path).is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    print(f"[sandbox] Video: {video_path} (start={start_second:.1f}s, max_frames={max_frames or 'all'})")
    print(
        f"[sandbox] Detection: secondary={'RT-DETR-l' if use_secondary else 'off'} "
        f"slicing={USE_SLICING} full_frame={INCLUDE_FULL_FRAME} imgsz={YOLO_IMGSZ} "
        f"detect_interval={detect_interval} target_classes={TARGET_CLASSES or 'all'} "
        f"human_conf={thresholds.get(1, 0.70):.2f}"
    )
    print(
        f"[sandbox] Anomaly: {'ON' if anomaly_enabled else 'OFF'} mode={anomaly_mode} "
        f"min_people={min_people} persist={persist_s:.1f}s grace={ANOMALY_GRACE_S:.1f}s "
        f"hold={hold_s:.1f}s expand={ANOMALY_BOX_EXPAND:.2f} clock={ANOMALY_TIME_SOURCE}"
    )

    detector = YoloDetector(
        weights_path=PRIMARY_WEIGHTS,
        imgsz=YOLO_IMGSZ,
        tracker=YOLO_TRACKER,
        use_slicing=USE_SLICING,
        include_full_frame=INCLUDE_FULL_FRAME,
        detect_interval=detect_interval,
        max_tile_batch=2,
        secondary_weights=SECONDARY_WEIGHTS if use_secondary else "",
        secondary_weight=1.0,
        secondary_half=False,
        class_conf_thresholds=thresholds,
        target_classes=TARGET_CLASSES,
    )
    print(f"[sandbox] Loaded: {detector.device_label}")

    chain_tracker = _build_chain_tracker(min_people, persist_s, hold_s)
    cap, src_fps = _open_capture(video_path, start_second)

    writer: cv2.VideoWriter | None = None
    out_mp4_path: Path | None = None
    out_json_path: Path | None = None
    if save_output:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = Path(video_path).stem
        out_mp4_path = OUTPUT_DIR / f"{stem}_{stamp}.mp4"
        out_json_path = OUTPUT_DIR / f"{stem}_{stamp}_events.json"
        writer = cv2.VideoWriter(
            str(out_mp4_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            src_fps,
            (VIDEO_WIDTH, VIDEO_HEIGHT),
        )
        print(f"[sandbox] Saving MP4 -> {out_mp4_path}")

    window_name = "Detection & Anomaly Sandbox"
    if show_window:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        disp_h = int(round(VIDEO_HEIGHT * (WINDOW_MAX_WIDTH / float(VIDEO_WIDTH))))
        cv2.resizeWindow(window_name, WINDOW_MAX_WIDTH, disp_h)

    frame_idx = 0
    processed = 0
    anomaly_frames = 0
    latencies_ms: list[float] = []
    event_log: list[dict[str, Any]] = []
    track_history: dict[int, deque[tuple[float, float]]] = {}
    ema_fps = src_fps
    paused = False
    step_once = False
    last_annotated: np.ndarray | None = None
    wall_start = time.monotonic()

    try:
        while True:
            if max_frames > 0 and processed >= max_frames:
                break

            if not paused or step_once:
                step_once = False
                t0 = time.perf_counter()
                ok, raw_frame = cap.read()
                if not ok or raw_frame is None:
                    print("[sandbox] Reached end of video.")
                    break
                if raw_frame.shape[1] != VIDEO_WIDTH or raw_frame.shape[0] != VIDEO_HEIGHT:
                    raw_frame = cv2.resize(raw_frame, (VIDEO_WIDTH, VIDEO_HEIGHT))

                boxes = detector.detect(raw_frame, frame_idx)
                latencies_ms.append(detector.last_inference_ms)

                if DRAW_TRACK_TRAILS:
                    active_ids: set[int] = set()
                    for b in boxes:
                        if b.track_id is not None:
                            active_ids.add(b.track_id)
                            hist = track_history.setdefault(b.track_id, deque(maxlen=25))
                            hist.append(b.center_px)
                    for stale_id in [tid for tid in track_history if tid not in active_ids]:
                        del track_history[stale_id]

                video_time_s = start_second + (frame_idx / src_fps)
                now_s = (
                    (frame_idx / src_fps)
                    if ANOMALY_TIME_SOURCE == "video"
                    else (time.monotonic() - wall_start)
                )

                if anomaly_enabled:
                    if anomaly_mode == "chain":
                        clusters = chain_tracker.update(boxes, VIDEO_WIDTH, VIDEO_HEIGHT, now_s)
                    else:
                        clusters = classify_clusters(boxes, VIDEO_WIDTH, VIDEO_HEIGHT, alt_m=10.0)
                else:
                    clusters = []

                if clusters:
                    anomaly_frames += 1
                    for c in clusters:
                        event_log.append(
                            {
                                "frame_idx": frame_idx,
                                "video_time_s": round(video_time_s, 2),
                                "classification": c.classification,
                                "person_count": c.person_count,
                                "duration_s": c.duration_s,
                                "bbox_xyxy": list(c.bbox_xyxy),
                            }
                        )

                annotated = annotate_frame(
                    raw_frame,
                    boxes,
                    clusters,
                    {"mode": "SANDBOX", "baro_alt_m": 10.0},
                    ema_fps,
                    track_history=track_history if DRAW_TRACK_TRAILS else None,
                    slice_rects=(
                        detector.last_slice_rects if (DEBUG_SLICE_OVERLAY and USE_SLICING) else None
                    ),
                    inference_ms=detector.last_inference_ms,
                    show_track_ids=SHOW_TRACK_IDS,
                    show_conf=SHOW_CONF,
                    hide_anomaly_members=(anomaly_enabled and anomaly_mode == "chain"),
                )
                if clusters:
                    _recolor_anomaly_boxes(annotated, clusters, ANOMALY_COLOR_BGR)
                last_annotated = annotated

                if writer is not None:
                    writer.write(annotated)

                dt = max(1e-4, time.perf_counter() - t0)
                ema_fps = 0.9 * ema_fps + 0.1 * (1.0 / dt) if processed > 0 else (1.0 / dt)

                if frame_idx == 0 or (frame_idx + 1) % 30 == 0 or (max_frames > 0 and processed + 1 == max_frames):
                    print(
                        f"[sandbox] frame={frame_idx + 1} t={video_time_s:.1f}s "
                        f"fps={ema_fps:.1f} latency={detector.last_inference_ms:.1f}ms "
                        f"humans={len(boxes)} anomalies={len(clusters)}"
                    )

                frame_idx += 1
                processed += 1

            if show_window:
                if last_annotated is not None:
                    display = _draw_footer_bar(
                        last_annotated,
                        anomaly_enabled=anomaly_enabled,
                        anomaly_mode=anomaly_mode,
                        min_people=min_people,
                        persist_s=persist_s,
                        human_conf=thresholds.get(1, 0.70),
                        paused=paused,
                    )
                    cv2.imshow(window_name, display)

                key = cv2.waitKey(30 if paused else 1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused
                elif key == ord("n") and paused:
                    step_once = True
                elif key == ord("a"):
                    anomaly_enabled = not anomaly_enabled
                    chain_tracker.reset()
                    print(f"[sandbox] Anomaly detection -> {'ON' if anomaly_enabled else 'OFF'}")
                elif key in (ord("+"), ord("=")):
                    min_people += 1
                    chain_tracker = _build_chain_tracker(min_people, persist_s, hold_s)
                    print(f"[sandbox] ANOMALY_MIN_PEOPLE -> {min_people}")
                elif key == ord("-"):
                    min_people = max(2, min_people - 1)
                    chain_tracker = _build_chain_tracker(min_people, persist_s, hold_s)
                    print(f"[sandbox] ANOMALY_MIN_PEOPLE -> {min_people}")
                elif key == ord("]"):
                    thresholds[1] = min(0.95, round(thresholds.get(1, 0.70) + 0.05, 2))
                    detector._class_conf_thresholds[1] = thresholds[1]
                    print(f"[sandbox] Human confidence -> {thresholds[1]:.2f}")
                elif key == ord("["):
                    thresholds[1] = max(0.05, round(thresholds.get(1, 0.70) - 0.05, 2))
                    detector._class_conf_thresholds[1] = thresholds[1]
                    print(f"[sandbox] Human confidence -> {thresholds[1]:.2f}")
                elif key == ord("r"):
                    cap.release()
                    cap, src_fps = _open_capture(video_path, start_second)
                    chain_tracker.reset()
                    track_history.clear()
                    frame_idx = 0
                    wall_start = time.monotonic()
                    paused = False
                    print(f"[sandbox] Restarted video from {start_second:.1f}s")

                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()

    if out_json_path is not None:
        payload = {
            "config": {
                "video_path": video_path,
                "start_second": start_second,
                "use_secondary_rtdetr": use_secondary,
                "detect_interval": detect_interval,
                "class_conf_thresholds": thresholds,
                "anomaly_enabled": anomaly_enabled,
                "anomaly_mode": anomaly_mode,
                "anomaly_min_people": min_people,
                "anomaly_persist_s": persist_s,
                "anomaly_grace_s": ANOMALY_GRACE_S,
                "anomaly_hold_s": hold_s,
                "anomaly_box_expand": ANOMALY_BOX_EXPAND,
                "anomaly_time_source": ANOMALY_TIME_SOURCE,
            },
            "summary": {
                "frames_processed": processed,
                "anomaly_frames": anomaly_frames,
                "event_entries": len(event_log),
            },
            "events": event_log,
        }
        out_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[sandbox] Saved events -> {out_json_path}")

    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    avg_fps = (1000.0 / avg_ms) if avg_ms > 0.0 else 0.0
    print(
        f"[sandbox] Done | frames={processed} avg_latency={avg_ms:.1f}ms "
        f"avg_fps={avg_fps:.2f} anomaly_frames={anomaly_frames}"
    )


if __name__ == "__main__":
    main()
