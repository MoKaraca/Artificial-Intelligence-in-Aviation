"""
Production Mission 1 detector wrapper integrating:
  - Custom BiFPN_Add / CoordAttn safe registration (`register_ultralytics_modules()`)
  - Resolution-adaptive routing:
      * `slice_1080p=True` (default): 2 native `1080x1080` slices (`imgsz=1088`) on 1080p,
        or `3x2` overlapping tiles on 4K, paired with 1 full-frame `RT-DETR-l` (or primary) pass.
      * `slice_1080p=False`: `SINGLE_RECT_1920` (<=2560px) vs `TILED_2X2_PLUS_FULL` (>2560px).
  - Optional horizontal-flip TTA gated by LatencyGovernor `policy["allow_tta"]`
  - Optional two-model WBF ensemble + anti-duplicate containment + cross-class rider suppression
  - Optional legacy class-ID remapping (`0:insan,1:tasit,2:uai,3:uap` -> Spec `0..3`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import torch
from ultralytics import RTDETR, YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT

from aviation_ai.mission1.postprocess import (
    SINGLE_RECT_1920,
    SLICE_1080P_2X1088_PLUS_FULL,
    TILED_4K_3X2_PLUS_FULL,
    generate_slices_1080p,
    generate_tiles_2x2,
    generate_tiles_3x2,
    select_inference_mode,
    weighted_boxes_fusion_and_dedup,
)
from aviation_ai.models import register_ultralytics_modules
from aviation_ai.server.schemas import LEGACY_TO_SPEC_CLS


class Mission1Detector:
    """
    Callable Mission 1 object detector compatible with `CompetitionServerClient(detector_fn=...)`
    and standalone evaluation (`scripts/eval_mission1.py`).
    """

    already_fused: bool = True

    def __init__(
        self,
        weights: str | Path,
        secondary_weights: str | Path | None = None,
        secondary_weight: float = 1.0,
        device: str = "0",
        half: bool = True,
        conf_floor: float = 0.15,
        iou_nms: float = 0.65,
        single_imgsz: int = 1920,
        tile_imgsz: int = 1280,
        slice_1080p: bool = True,
        slice_imgsz: int = 1088,
        full_imgsz: int = 1088,
        tile_overlap: float = 0.20,
        enable_tta: bool = False,
        legacy_class_map: bool = False,
        wbf_iou_thr: float = 0.58,
        containment_thr: float = 0.85,
        suppress_riders: bool = True,
        return_low_conf_for_tracking: bool = False,
        class_conf_thresholds: Mapping[int, float] | None = None,
    ):
        register_ultralytics_modules()

        self.device = str(device)
        use_cuda = self.device != "cpu" and torch.cuda.is_available()
        if self.device != "cpu" and not torch.cuda.is_available():
            self.device = "cpu"
        self.half = bool(half and use_cuda)

        self.conf_floor = float(conf_floor)
        self.iou_nms = float(iou_nms)
        self.single_imgsz = int(single_imgsz)
        self.tile_imgsz = int(tile_imgsz)
        self.slice_1080p = bool(slice_1080p)
        self.slice_imgsz = int(slice_imgsz)
        self.full_imgsz = int(full_imgsz)
        self.tile_overlap = float(tile_overlap)
        self.enable_tta = bool(enable_tta)
        self.legacy_class_map = bool(legacy_class_map)
        self.wbf_iou_thr = float(wbf_iou_thr)
        self.containment_thr = float(containment_thr)
        self.suppress_riders = bool(suppress_riders)
        self.return_low_conf_for_tracking = bool(return_low_conf_for_tracking)
        self.class_conf_thresholds = dict(class_conf_thresholds) if class_conf_thresholds else None
        self.secondary_weight = float(secondary_weight)

        self.primary_model = self._load_ultralytics_model(weights)
        self.secondary_model = self._load_ultralytics_model(secondary_weights) if secondary_weights else None
        self._precision_kwargs = (
            {"quantize": 16 if self.half else None}
            if "quantize" in DEFAULT_CFG_DICT
            else {"half": self.half}
        )

    @staticmethod
    def _load_ultralytics_model(weights_path: str | Path) -> YOLO | RTDETR:
        path_str = str(weights_path)
        if "rtdetr" in Path(path_str).name.lower() or "rtdetr" in path_str.lower():
            return RTDETR(path_str)
        return YOLO(path_str)

    def _extract_boxes(
        self,
        result: Any,
        offset_xy: tuple[int, int] = (0, 0),
        model_weight: float = 1.0,
        flip_w: int | None = None,
    ) -> list[dict[str, Any]]:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy()

        ox, oy = offset_xy
        out: list[dict[str, Any]] = []
        for b, sc, c in zip(xyxy, confs, clss):
            x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            if flip_w is not None:
                x1, x2 = float(flip_w) - x2, float(flip_w) - x1
            x1 += ox
            y1 += oy
            x2 += ox
            y2 += oy
            if x2 <= x1 or y2 <= y1:
                continue
            cls_id = int(c)
            if self.legacy_class_map:
                cls_id = LEGACY_TO_SPEC_CLS.get(cls_id, cls_id)
            out.append(
                {
                    "cls": cls_id,
                    "score": float(sc),
                    "box": [x1, y1, x2, y2],
                    "model_weight": model_weight,
                }
            )
        return out

    def _predict_full_frame(
        self,
        model: YOLO,
        frame_bgr: np.ndarray,
        imgsz: int,
        model_weight: float = 1.0,
        allow_tta: bool = False,
    ) -> list[dict[str, Any]]:
        h, w = frame_bgr.shape[:2]
        raw_dets: list[dict[str, Any]] = []
        res_list = model.predict(
            source=frame_bgr,
            imgsz=imgsz,
            rect=True,
            conf=self.conf_floor,
            iou=self.iou_nms,
            device=self.device,
            verbose=False,
            **self._precision_kwargs,
        )
        if res_list:
            raw_dets.extend(self._extract_boxes(res_list[0], model_weight=model_weight))

        if allow_tta:
            flipped = cv2.flip(frame_bgr, 1)
            f_res = model.predict(
                source=flipped,
                imgsz=imgsz,
                rect=True,
                conf=self.conf_floor,
                iou=self.iou_nms,
                device=self.device,
                verbose=False,
                **self._precision_kwargs,
            )
            if f_res:
                raw_dets.extend(
                    self._extract_boxes(f_res[0], model_weight=model_weight * 0.85, flip_w=w)
                )
        return raw_dets

    def _predict_tiles(
        self,
        model: YOLO,
        frame_bgr: np.ndarray,
        tiles: list[tuple[int, int, int, int]],
        imgsz: int,
        model_weight: float = 1.0,
    ) -> list[dict[str, Any]]:
        if not tiles:
            return []
        tile_imgs = [frame_bgr[ty1:ty2, tx1:tx2] for (tx1, ty1, tx2, ty2) in tiles]
        tile_res = model.predict(
            source=tile_imgs,
            imgsz=imgsz,
            rect=False,
            conf=self.conf_floor,
            iou=self.iou_nms,
            device=self.device,
            verbose=False,
            **self._precision_kwargs,
        )
        raw_dets: list[dict[str, Any]] = []
        for (tx1, ty1, _, _), tres in zip(tiles, tile_res):
            raw_dets.extend(
                self._extract_boxes(tres, offset_xy=(tx1, ty1), model_weight=model_weight)
            )
        return raw_dets

    def __call__(
        self,
        frame_bgr: np.ndarray,
        policy: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        allow_tta = self.enable_tta and (policy is None or bool(policy.get("allow_tta", True)))
        gov_mode = policy.get("mode", "FULL") if policy else "FULL"
        mode = select_inference_mode(w, h, slice_1080p=self.slice_1080p)

        all_candidates: list[dict[str, Any]] = []
        if mode == SLICE_1080P_2X1088_PLUS_FULL:
            slices = generate_slices_1080p(w, h, slice_size=1080, min_overlap=240)
            all_candidates.extend(
                self._predict_tiles(self.primary_model, frame_bgr, slices, imgsz=self.slice_imgsz, model_weight=1.0)
            )
            if self.secondary_model is not None and gov_mode != "EMERGENCY":
                all_candidates.extend(
                    self._predict_full_frame(
                        self.secondary_model,
                        frame_bgr,
                        imgsz=self.full_imgsz,
                        model_weight=self.secondary_weight,
                        allow_tta=False,
                    )
                )
            else:
                all_candidates.extend(
                    self._predict_full_frame(
                        self.primary_model,
                        frame_bgr,
                        imgsz=self.full_imgsz,
                        model_weight=1.0,
                        allow_tta=allow_tta,
                    )
                )
        elif mode == TILED_4K_3X2_PLUS_FULL:
            tiles = generate_tiles_3x2(w, h, overlap=self.tile_overlap)
            all_candidates.extend(
                self._predict_tiles(self.primary_model, frame_bgr, tiles, imgsz=self.slice_imgsz, model_weight=1.0)
            )
            if self.secondary_model is not None and gov_mode != "EMERGENCY":
                all_candidates.extend(
                    self._predict_full_frame(
                        self.secondary_model,
                        frame_bgr,
                        imgsz=self.full_imgsz,
                        model_weight=self.secondary_weight,
                        allow_tta=False,
                    )
                )
            else:
                all_candidates.extend(
                    self._predict_full_frame(
                        self.primary_model,
                        frame_bgr,
                        imgsz=self.full_imgsz,
                        model_weight=1.0,
                        allow_tta=False,
                    )
                )
        elif mode == SINGLE_RECT_1920:
            all_candidates.extend(
                self._predict_full_frame(
                    self.primary_model, frame_bgr, imgsz=self.single_imgsz, model_weight=1.0, allow_tta=allow_tta
                )
            )
            if self.secondary_model is not None and gov_mode != "EMERGENCY":
                all_candidates.extend(
                    self._predict_full_frame(
                        self.secondary_model,
                        frame_bgr,
                        imgsz=self.single_imgsz,
                        model_weight=self.secondary_weight,
                        allow_tta=False,
                    )
                )
        else:
            # TILED_2X2_PLUS_FULL legacy 4K path
            all_candidates.extend(
                self._predict_full_frame(
                    self.primary_model, frame_bgr, imgsz=self.tile_imgsz, model_weight=1.0, allow_tta=False
                )
            )
            tiles = generate_tiles_2x2(w, h, overlap=self.tile_overlap)
            all_candidates.extend(
                self._predict_tiles(self.primary_model, frame_bgr, tiles, imgsz=self.tile_imgsz, model_weight=1.0)
            )
            if self.secondary_model is not None and gov_mode != "EMERGENCY":
                all_candidates.extend(
                    self._predict_full_frame(
                        self.secondary_model, frame_bgr, imgsz=self.tile_imgsz, model_weight=self.secondary_weight, allow_tta=False
                    )
                )
                all_candidates.extend(
                    self._predict_tiles(
                        self.secondary_model, frame_bgr, tiles, imgsz=self.tile_imgsz, model_weight=self.secondary_weight
                    )
                )

        conf_thresholds = (
            {0: self.conf_floor, 1: self.conf_floor, 2: self.conf_floor, 3: self.conf_floor}
            if self.return_low_conf_for_tracking
            else self.class_conf_thresholds
        )

        return weighted_boxes_fusion_and_dedup(
            all_candidates,
            iou_thr=self.wbf_iou_thr,
            containment_thr=self.containment_thr,
            class_conf_thresholds=conf_thresholds,
            suppress_riders=self.suppress_riders,
            frame_shape=(h, w),
        )
