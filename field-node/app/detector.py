"""Pluggable object detector supporting SimDetector and SAHI-sliced YOLOv11-P2 + WBF + tracking."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from .anomaly_classifier import DetectionBox
from .config import FieldNodeConfig
from .lk_propagator import SparseLKPropagator
from .slicing import (
    DEFAULT_CLASS_CONF_THRESHOLDS,
    SPEC_CLASS_NAMES,
    clamp_box,
    compute_adaptive_slices,
    wbf_and_dedup,
)


class BaseDetector(ABC):
    """Abstract detector returning object bounding boxes on a BGR frame."""

    device_label: str = "CPU"
    last_inference_ms: float = 0.0
    last_slice_rects: list[tuple[int, int, int, int]]

    def __init__(self) -> None:
        self.last_inference_ms = 0.0
        self.last_slice_rects = []

    @abstractmethod
    def detect(self, frame_bgr: np.ndarray, frame_idx: int) -> list[DetectionBox]:
        """Run inference on a single BGR frame."""


class SimDetector(BaseDetector):
    """Deterministic crowd/queue simulator exercising DBSCAN + PCA without GPU weights."""

    device_label = "SimDetector (No Weights)"

    def detect(self, frame_bgr: np.ndarray, frame_idx: int) -> list[DetectionBox]:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        # Switch between structured queue (every odd window) and irregular crowd (even window)
        phase = (frame_idx // 125) % 2
        boxes: list[DetectionBox] = []
        if phase == 0:
            # Ordered queue along a gentle diagonal line (~1.1m spacing on ground)
            start_x = w * 0.28 + 20.0 * math.sin(frame_idx * 0.03)
            base_y = h * 0.52
            for i in range(9):
                cx = start_x + i * 56.0
                cy = base_y + i * 7.0
                boxes.append(DetectionBox(cx - 12, cy - 18, cx + 12, cy + 18, 0.91, track_id=i + 1))
        else:
            # Dense isotropic crowd near center
            cx0 = w * 0.54 + 15.0 * math.cos(frame_idx * 0.04)
            cy0 = h * 0.48
            for i in range(14):
                ang = (2.0 * math.pi * i) / 7.0
                ring = 20.0 if i < 7 else 44.0
                cx = cx0 + ring * math.cos(ang)
                cy = cy0 + ring * math.sin(ang)
                boxes.append(DetectionBox(cx - 12, cy - 18, cx + 12, cy + 18, 0.89, track_id=101 + i))
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        return boxes


class NullDetector(BaseDetector):
    """Zero-inference passthrough detector for fast ORB-SLAM3 / RTSP benchmarking."""

    device_label = "Passthrough (0-Inference)"

    def detect(self, frame_bgr: np.ndarray, frame_idx: int) -> list[DetectionBox]:
        self.last_inference_ms = 0.0
        self.last_slice_rects = []
        return []


class YoloDetector(BaseDetector):
    """Dual-stream YOLO11-P2 (sliced) + optional RT-DETR-l (full-frame) with WBF and tracking."""

    @staticmethod
    def _load_ultralytics_model(weights_path: str) -> Any:
        if "rtdetr" in str(weights_path).lower():
            from ultralytics import RTDETR

            return RTDETR(weights_path)
        from ultralytics import YOLO

        return YOLO(weights_path, task="detect")

    @staticmethod
    def _build_precision_kwargs(
        weights_path: str,
        half_flag: bool,
        device: str,
        default_cfg_dict: Mapping[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        ext = str(weights_path).lower().rsplit(".", 1)[-1] if "." in str(weights_path) else "pt"
        use_half = bool(half_flag and device.startswith("cuda"))
        if ext in ("engine", "onnx"):
            return ext, {}
        if "quantize" in default_cfg_dict:
            return ext, {"quantize": 16 if use_half else None}
        if "half" in default_cfg_dict:
            return ext, {"half": use_half}
        return ext, {}

    @staticmethod
    def _read_engine_batch(weights_path: str) -> int | None:
        """Read static batch size from an Ultralytics TensorRT .engine JSON metadata header."""
        try:
            with Path(weights_path).open("rb") as f:
                raw_len = f.read(4)
                if len(raw_len) < 4:
                    return None
                meta_len = int.from_bytes(raw_len, "little", signed=False)
                if meta_len <= 0 or meta_len > 1_048_576:
                    return None
                meta = json.loads(f.read(meta_len).decode("utf-8"))
            batch = meta.get("batch")
            return int(batch) if isinstance(batch, int) and batch > 0 else None
        except Exception:
            return None

    def __init__(
        self,
        weights_path: str,
        conf: float = 0.35,
        imgsz: int = 1088,
        tracker: str = "bytetrack.yaml",
        use_slicing: bool = True,
        include_full_frame: bool = True,
        slice_size: int = 1080,
        slice_overlap: int = 240,
        tile_overlap_4k: float = 0.20,
        conf_floor: float = 0.15,
        iou_nms: float = 0.65,
        half: bool = True,
        wbf_iou_thr: float = 0.58,
        containment_thr: float = 0.85,
        suppress_riders: bool = True,
        class_conf_thresholds: Mapping[int, float] | None = None,
        target_classes: Sequence[int] | None = None,
        detect_interval: int = 1,
        max_tile_batch: int = 3,
        secondary_weights: str = "",
        secondary_weight: float = 1.0,
        secondary_half: bool = False,
    ) -> None:
        super().__init__()
        import torch
        from ultralytics.cfg import DEFAULT_CFG_DICT

        self._torch = torch
        self._last_keyframe_idx: int | None = None
        self._conf = float(conf)
        self._imgsz = int(imgsz)
        self._use_slicing = bool(use_slicing)
        self._include_full_frame = bool(include_full_frame)
        self._slice_size = int(slice_size)
        self._slice_overlap = int(slice_overlap)
        self._tile_overlap_4k = float(tile_overlap_4k)
        self._conf_floor = float(conf_floor)
        self._iou_nms = float(iou_nms)
        self._wbf_iou_thr = float(wbf_iou_thr)
        self._containment_thr = float(containment_thr)
        self._suppress_riders = bool(suppress_riders)
        self._class_conf_thresholds = (
            dict(class_conf_thresholds) if class_conf_thresholds else dict(DEFAULT_CLASS_CONF_THRESHOLDS)
        )
        self._target_classes = tuple(int(c) for c in target_classes) if target_classes else None
        self._detect_interval = max(1, int(detect_interval))
        self._max_tile_batch = max(1, int(max_tile_batch))
        self._secondary_weight = float(secondary_weight)
        self._lk = SparseLKPropagator()

        tracker_norm = (tracker or "").strip()
        self._tracker: str | None = None if tracker_norm.lower() in ("", "none") else tracker_norm
        self._device = "cuda:0" if torch.cuda.is_available() else "cpu"

        self._model = self._load_ultralytics_model(weights_path)
        self._weights_ext, self._precision_kwargs = self._build_precision_kwargs(
            weights_path, half, self._device, DEFAULT_CFG_DICT
        )
        self._primary_engine_batch = (
            self._read_engine_batch(weights_path) if self._weights_ext == "engine" else None
        )

        sec_path = (secondary_weights or "").strip()
        self._secondary_model = self._load_ultralytics_model(sec_path) if sec_path else None
        self._secondary_weights_ext, self._secondary_precision_kwargs = (
            self._build_precision_kwargs(sec_path, secondary_half, self._device, DEFAULT_CFG_DICT)
            if sec_path
            else ("", {})
        )

        model_names = getattr(self._model, "names", None) or {}
        self._class_names: dict[int, str] = (
            {int(k): str(v) for k, v in model_names.items()}
            if model_names
            else dict(SPEC_CLASS_NAMES)
        )

        self._post_tracker = None
        if self._tracker:
            from ultralytics.trackers.track import TRACKER_MAP
            from ultralytics.utils import IterableSimpleNamespace, YAML
            from ultralytics.utils.checks import check_yaml

            trk_cfg = IterableSimpleNamespace(**YAML.load(check_yaml(self._tracker)))
            trk_cfg.device = self._device
            if getattr(trk_cfg, "with_reid", False) and getattr(trk_cfg, "model", None) == "auto":
                trk_cfg.with_reid = False
            self._post_tracker = TRACKER_MAP[trk_cfg.tracker_type](args=trk_cfg)

        tracker_tag = self._tracker.replace(".yaml", "") if self._tracker else "detect-only"
        if self._detect_interval > 1:
            tracker_tag = f"{tracker_tag}+LK/{self._detect_interval}"
        slice_tag = f"sahi-{self._imgsz}" if self._use_slicing else f"full-{self._imgsz}"
        backend_tag = self._weights_ext.upper()
        if self._secondary_model is not None:
            sec_tag = "RTDETR" if "rtdetr" in sec_path.lower() else "SEC"
            if self._secondary_weights_ext == "engine":
                sec_tag = f"{sec_tag}-TRT"
            backend_tag = f"{backend_tag}+{sec_tag}"
        base_label = (
            f"YOLO-{backend_tag} ({torch.cuda.get_device_name(0)})"
            if self._device.startswith("cuda")
            else f"YOLO-{backend_tag} (CPU)"
        )
        self.device_label = f"{base_label} [{slice_tag}·{tracker_tag}]"
        self._warmup_models()
        print(
            f"[detector] Loaded {weights_path} ({backend_tag}) on {self._device} | "
            f"secondary={sec_path or 'none'} (w={self._secondary_weight}, half={secondary_half}) | "
            f"slicing={self._use_slicing} full_frame={self._include_full_frame} "
            f"imgsz={self._imgsz} conf_floor={self._conf_floor} iou_nms={self._iou_nms} "
            f"wbf_iou={self._wbf_iou_thr} tracker={tracker_tag} "
            f"detect_interval={self._detect_interval} max_tile_batch={self._max_tile_batch} "
            f"class_thrs={self._class_conf_thresholds} target_classes={self._target_classes or 'all'}"
        )

    def _warmup_models(self) -> None:
        """Run one dummy inference pass per model so first real frame has no CUDA/TRT init stall."""
        dummy = np.zeros((self._imgsz, self._imgsz, 3), dtype=np.uint8)
        primary_batch = self._primary_engine_batch or (2 if self._use_slicing else 1)
        primary_src: Any = [dummy] * primary_batch if primary_batch > 1 else dummy
        with self._torch.inference_mode():
            self._model.predict(
                source=primary_src,
                imgsz=self._imgsz,
                rect=False,
                conf=self._conf_floor,
                iou=self._iou_nms,
                device=self._device,
                verbose=False,
                **self._precision_kwargs,
            )
            if self._secondary_model is not None:
                self._secondary_model.predict(
                    source=dummy,
                    imgsz=self._imgsz,
                    rect=(self._secondary_weights_ext != "engine"),
                    conf=self._conf_floor,
                    iou=self._iou_nms,
                    device=self._device,
                    verbose=False,
                    **self._secondary_precision_kwargs,
                )

    def _extract_candidates(
        self,
        result: Any,
        offset_xy: tuple[int, int],
        frame_w: int,
        frame_h: int,
        model_weight: float = 1.0,
    ) -> list[dict[str, Any]]:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy()
        ox, oy = offset_xy

        candidates: list[dict[str, Any]] = []
        for b, sc, cid in zip(xyxy, confs, clss):
            clamped = clamp_box(
                [float(b[0]) + ox, float(b[1]) + oy, float(b[2]) + ox, float(b[3]) + oy],
                width=frame_w,
                height=frame_h,
            )
            if clamped is None:
                continue
            candidates.append(
                {
                    "cls": int(cid),
                    "score": float(sc),
                    "box": clamped,
                    "model_weight": float(model_weight),
                }
            )
        return candidates

    def detect(self, frame_bgr: np.ndarray, frame_idx: int) -> list[DetectionBox]:
        t0 = time.perf_counter()
        if frame_bgr is None or frame_bgr.size == 0:
            self.last_inference_ms = 0.0
            self.last_slice_rects = []
            return []

        h, w = frame_bgr.shape[:2]

        # Intermediate frame: propagate tracked boxes (or return [] on empty scenes) via Sparse LK
        if (
            self._detect_interval > 1
            and self._last_keyframe_idx is not None
            and (frame_idx - self._last_keyframe_idx) < self._detect_interval
            and self._lk.is_initialized
            and not self._lk.is_scene_change(frame_bgr)
        ):
            propagated = self._lk.propagate(frame_bgr) if self._lk.has_active_tracks else []
            self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
            return propagated

        raw_candidates: list[dict[str, Any]] = []

        with self._torch.inference_mode():
            if self._use_slicing:
                slices = compute_adaptive_slices(
                    w,
                    h,
                    slice_size=self._slice_size,
                    min_overlap=self._slice_overlap,
                    overlap_4k=self._tile_overlap_4k,
                )
                self.last_slice_rects = slices
                tile_imgs = [frame_bgr[ty1:ty2, tx1:tx2] for (tx1, ty1, tx2, ty2) in slices]
                tile_offsets = [(tx1, ty1) for (tx1, ty1, _, _) in slices]

                # For single-model ONNX CUDA, keep constant 1088x1088 (rect=False) and fuse full-frame into the same batch
                # to avoid cuDNN exhaustive algo re-search (~5s penalty on shape switches).
                if (
                    self._include_full_frame
                    and self._secondary_model is None
                    and self._weights_ext == "onnx"
                ):
                    batch_sources = tile_imgs + [frame_bgr]
                    batch_offsets = tile_offsets + [(0, 0)]
                    run_separate_full = False
                else:
                    batch_sources = tile_imgs
                    batch_offsets = tile_offsets
                    run_separate_full = self._include_full_frame

                tile_step = (
                    self._primary_engine_batch
                    if (self._weights_ext == "engine" and self._primary_engine_batch)
                    else self._max_tile_batch
                )
                for start in range(0, len(batch_sources), tile_step):
                    sub_imgs = batch_sources[start : start + tile_step]
                    sub_offsets = batch_offsets[start : start + tile_step]
                    orig_len = len(sub_imgs)
                    predict_imgs = sub_imgs
                    if (
                        self._weights_ext == "engine"
                        and self._primary_engine_batch
                        and orig_len < self._primary_engine_batch
                    ):
                        predict_imgs = list(sub_imgs) + [sub_imgs[-1]] * (
                            self._primary_engine_batch - orig_len
                        )
                    tile_results = self._model.predict(
                        source=predict_imgs,
                        imgsz=self._imgsz,
                        rect=False,
                        conf=self._conf_floor,
                        iou=self._iou_nms,
                        device=self._device,
                        verbose=False,
                        **self._precision_kwargs,
                    )
                    for offset_xy, tres in zip(sub_offsets, tile_results[:orig_len]):
                        raw_candidates.extend(
                            self._extract_candidates(
                                tres, offset_xy=offset_xy, frame_w=w, frame_h=h, model_weight=1.0
                            )
                        )

                if run_separate_full:
                    sec_model = self._secondary_model if self._secondary_model is not None else self._model
                    sec_ext = (
                        self._secondary_weights_ext if self._secondary_model is not None else self._weights_ext
                    )
                    sec_pkw = (
                        self._secondary_precision_kwargs
                        if self._secondary_model is not None
                        else self._precision_kwargs
                    )
                    sec_weight = self._secondary_weight if self._secondary_model is not None else 1.0
                    if (
                        sec_model is self._model
                        and self._weights_ext == "engine"
                        and self._primary_engine_batch
                        and self._primary_engine_batch > 1
                    ):
                        full_src: Any = [frame_bgr] * self._primary_engine_batch
                        full_rect = False
                    else:
                        full_src = frame_bgr
                        full_rect = sec_ext != "engine"
                    full_results = sec_model.predict(
                        source=full_src,
                        imgsz=self._imgsz,
                        rect=full_rect,
                        conf=self._conf_floor,
                        iou=self._iou_nms,
                        device=self._device,
                        verbose=False,
                        **sec_pkw,
                    )
                    if full_results:
                        raw_candidates.extend(
                            self._extract_candidates(
                                full_results[0],
                                offset_xy=(0, 0),
                                frame_w=w,
                                frame_h=h,
                                model_weight=sec_weight,
                            )
                        )
            else:
                self.last_slice_rects = []
                if (
                    self._weights_ext == "engine"
                    and self._primary_engine_batch
                    and self._primary_engine_batch > 1
                ):
                    prim_src: Any = [frame_bgr] * self._primary_engine_batch
                    prim_rect = False
                else:
                    prim_src = frame_bgr
                    prim_rect = self._weights_ext != "engine"
                full_results = self._model.predict(
                    source=prim_src,
                    imgsz=self._imgsz,
                    rect=prim_rect,
                    conf=self._conf_floor,
                    iou=self._iou_nms,
                    device=self._device,
                    verbose=False,
                    **self._precision_kwargs,
                )
                if full_results:
                    raw_candidates.extend(
                        self._extract_candidates(
                            full_results[0], offset_xy=(0, 0), frame_w=w, frame_h=h, model_weight=1.0
                        )
                    )
                if self._secondary_model is not None:
                    sec_results = self._secondary_model.predict(
                        source=frame_bgr,
                        imgsz=self._imgsz,
                        rect=(self._secondary_weights_ext != "engine"),
                        conf=self._conf_floor,
                        iou=self._iou_nms,
                        device=self._device,
                        verbose=False,
                        **self._secondary_precision_kwargs,
                    )
                    if sec_results:
                        raw_candidates.extend(
                            self._extract_candidates(
                                sec_results[0],
                                offset_xy=(0, 0),
                                frame_w=w,
                                frame_h=h,
                                model_weight=self._secondary_weight,
                            )
                        )

        fused = wbf_and_dedup(
            raw_candidates,
            frame_shape=(h, w),
            iou_thr=self._wbf_iou_thr,
            containment_thr=self._containment_thr,
            suppress_riders=self._suppress_riders,
            class_conf_thresholds=self._class_conf_thresholds,
        )

        if self._target_classes is not None:
            fused = [d for d in fused if d["cls"] in self._target_classes]

        track_ids: list[int | None] = [None] * len(fused)
        if self._post_tracker is not None:
            from ultralytics.engine.results import Boxes

            if fused:
                det_arr = np.asarray(
                    [
                        [d["box"][0], d["box"][1], d["box"][2], d["box"][3], d["score"], float(d["cls"])]
                        for d in fused
                    ],
                    dtype=np.float32,
                )
            else:
                det_arr = np.empty((0, 6), dtype=np.float32)

            tracks = self._post_tracker.update(Boxes(det_arr, orig_shape=(h, w)), frame_bgr)
            if len(tracks) > 0:
                for row in tracks:
                    orig_idx = int(row[7])
                    if 0 <= orig_idx < len(fused):
                        track_ids[orig_idx] = int(row[4])

        out: list[DetectionBox] = []
        for d, tid in zip(fused, track_ids):
            cid = int(d["cls"])
            x1, y1, x2, y2 = d["box"]
            out.append(
                DetectionBox(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    conf=float(d["score"]),
                    label=self._class_names.get(cid, SPEC_CLASS_NAMES.get(cid, str(cid))),
                    track_id=tid,
                    cls_id=cid,
                )
            )

        if self._detect_interval > 1:
            self._lk.sync_from_detections(frame_bgr, out)
        self._last_keyframe_idx = frame_idx

        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        return out


class AsyncDetectorWrapper(BaseDetector):
    """Decouples heavy AI inference from the video thread using latest-frame mailbox + Sparse LK."""

    def __init__(
        self,
        inner: BaseDetector,
        lk_max_level: int = 3,
    ) -> None:
        super().__init__()
        import threading

        self._inner = inner
        self._lk = SparseLKPropagator(max_level=lk_max_level)
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._pending_item: tuple[np.ndarray, int] | None = None
        self._latest_result: tuple[int, np.ndarray, list[DetectionBox], float, list[tuple[int, int, int, int]]] | None = None
        self._last_worker_frame_idx: int = -1
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="detector-worker",
            daemon=True,
        )
        self.device_label = f"{inner.device_label} [async+LK]"
        self._thread.start()

    def _worker_loop(self) -> None:
        import cv2

        while not self._stop_event.is_set():
            with self._cond:
                while self._pending_item is None and not self._stop_event.is_set():
                    self._cond.wait(timeout=0.1)
                if self._stop_event.is_set():
                    break
                work_frame, work_idx = self._pending_item
                self._pending_item = None

            try:
                boxes = self._inner.detect(work_frame, work_idx)
                work_gray = (
                    cv2.cvtColor(work_frame, cv2.COLOR_BGR2GRAY)
                    if work_frame.ndim == 3
                    else work_frame
                )
                det_ms = float(self._inner.last_inference_ms)
                det_slices = list(self._inner.last_slice_rects)
            except Exception as exc:
                print(f"[detector:async] worker error: {exc}")
                continue

            with self._cond:
                self._latest_result = (work_idx, work_gray, boxes, det_ms, det_slices)

    def detect(self, frame_bgr: np.ndarray, frame_idx: int) -> list[DetectionBox]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        # Overwrite the 1-slot mailbox with the freshest frame so the worker never processes stale data
        with self._cond:
            self._pending_item = (frame_bgr.copy(), frame_idx)
            self._cond.notify()
            new_result = self._latest_result
            if new_result is not None and new_result[0] != self._last_worker_frame_idx:
                self._last_worker_frame_idx = new_result[0]
            else:
                new_result = None

        if new_result is not None:
            det_idx, det_gray, det_boxes, det_ms, det_slices = new_result
            self.last_inference_ms = det_ms
            self.last_slice_rects = det_slices
            self._lk.sync_from_detections(det_gray, det_boxes)
            if frame_idx != det_idx and self._lk.has_active_tracks:
                return self._lk.propagate(frame_bgr)
            return list(det_boxes)

        if self._lk.is_initialized:
            if self._lk.is_scene_change(frame_bgr):
                return []
            if self._lk.has_active_tracks:
                return self._lk.propagate(frame_bgr)
        return []

    def close(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._pending_item = None
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def create_detector(cfg: FieldNodeConfig) -> BaseDetector:
    """Instantiate configured detector, falling back to SimDetector if YOLO fails to load."""
    if cfg.detector_mode in ("none", "off", "passthrough"):
        print("[detector] DETECTOR_MODE=none -> NullDetector (0-inference passthrough)")
        return NullDetector()
    async_pref = (cfg.async_detector or "auto").strip().lower()
    use_async = (
        True
        if async_pref == "true"
        else False
        if async_pref == "false"
        else ("://" in cfg.video_source)
    )
    if cfg.detector_mode == "yolo":
        try:
            inner = YoloDetector(
                cfg.yolo_weights,
                conf=cfg.yolo_conf,
                imgsz=cfg.yolo_imgsz,
                tracker=cfg.yolo_tracker,
                use_slicing=cfg.use_slicing,
                include_full_frame=cfg.include_full_frame,
                slice_size=cfg.slice_size,
                slice_overlap=cfg.slice_overlap,
                tile_overlap_4k=cfg.tile_overlap_4k,
                conf_floor=cfg.yolo_conf_floor,
                iou_nms=cfg.yolo_iou_nms,
                half=cfg.yolo_half,
                wbf_iou_thr=cfg.wbf_iou_thr,
                containment_thr=cfg.containment_thr,
                suppress_riders=cfg.suppress_riders,
                class_conf_thresholds=cfg.class_conf_thresholds,
                target_classes=cfg.target_classes,
                detect_interval=1 if use_async else cfg.detect_interval,
                max_tile_batch=cfg.max_tile_batch,
                secondary_weights=cfg.yolo_secondary_weights,
                secondary_weight=cfg.yolo_secondary_weight,
                secondary_half=cfg.yolo_secondary_half,
            )
            if use_async:
                print("[detector] Wrapping YOLO in AsyncDetectorWrapper (decoupled latest-frame + Sparse LK)")
                return AsyncDetectorWrapper(inner)
            return inner
        except Exception as exc:
            print(f"[detector] YOLO init failed ({exc}); falling back to SimDetector.")
    return SimDetector()
