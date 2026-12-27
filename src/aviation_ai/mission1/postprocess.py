"""
Mission 1 inference routing, Weighted Box Fusion (WBF), cross-class rider suppression,
anti-duplicate containment suppression, and causal 7.5 FPS tracklet hysteresis.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from aviation_ai.evaluation.scorer import compute_iou_matrix


SINGLE_RECT_1920 = "SINGLE_RECT_1920"
TILED_2X2_PLUS_FULL = "TILED_2X2_PLUS_FULL"
SLICE_1080P_2X1088_PLUS_FULL = "SLICE_1080P_2X1088_PLUS_FULL"
TILED_4K_3X2_PLUS_FULL = "TILED_4K_3X2_PLUS_FULL"

DEFAULT_CLASS_CONF_THRESHOLDS = {
    0: 0.30,  # Vehicle
    1: 0.25,  # Human
    2: 0.22,  # FCP (UAP)
    3: 0.22,  # FAL (UAI)
}

DEFAULT_HYSTERESIS_HIGH_THRESHOLDS = {
    0: 0.35,
    1: 0.30,
    2: 0.25,
    3: 0.25,
}

DEFAULT_HYSTERESIS_LOW_THRESHOLDS = {
    0: 0.18,
    1: 0.15,
    2: 0.15,
    3: 0.15,
}


def select_inference_mode(frame_width: int, frame_height: int, slice_1080p: bool = False) -> str:
    """Choose native 1080p slicing / 4K tiling mode based on frame width and `slice_1080p`."""
    _ = frame_height
    if slice_1080p:
        return SLICE_1080P_2X1088_PLUS_FULL if frame_width <= 2560 else TILED_4K_3X2_PLUS_FULL
    if frame_width <= 2560:
        return SINGLE_RECT_1920
    return TILED_2X2_PLUS_FULL


def generate_tiles_2x2(width: int, height: int, overlap: float = 0.20) -> list[tuple[int, int, int, int]]:
    """Generate 2x2 overlapping (x1, y1, x2, y2) crops for 4K frames."""
    tile_w = int(round(width * (0.5 + overlap * 0.5)))
    tile_h = int(round(height * (0.5 + overlap * 0.5)))
    return [
        (0, 0, tile_w, tile_h),
        (width - tile_w, 0, width, tile_h),
        (0, height - tile_h, tile_w, height),
        (width - tile_w, height - tile_h, width, height),
    ]


def generate_slices_1080p(
    width: int,
    height: int,
    slice_size: int = 1080,
    min_overlap: int = 240,
) -> list[tuple[int, int, int, int]]:
    """
    Generate native overlapping square slices for 1080p frames.
    On 1920x1080 with default (1080, 240), returns:
      [(0, 0, 1080, 1080), (840, 0, 1920, 1080)]
    """
    sw = min(int(slice_size), int(width))
    sh = min(int(slice_size), int(height))
    step_x = max(1, sw - int(min_overlap))
    step_y = max(1, sh - int(min_overlap))

    xs = [0] if width <= sw else list(range(0, width - sw, step_x))
    if width > sw and (not xs or xs[-1] != width - sw):
        xs.append(width - sw)

    ys = [0] if height <= sh else list(range(0, height - sh, step_y))
    if height > sh and (not ys or ys[-1] != height - sh):
        ys.append(height - sh)

    return [(x, y, x + sw, y + sh) for y in ys for x in xs]


def generate_tiles_3x2(width: int, height: int, overlap: float = 0.20) -> list[tuple[int, int, int, int]]:
    """Generate 3x2 overlapping (x1, y1, x2, y2) tiles (6 crops) for 4K frames."""
    tile_w = min(width, int(round(width * (1.0 / 3.0 + overlap * 0.5))))
    tile_h = min(height, int(round(height * (0.5 + overlap * 0.5))))
    xs = [0, max(0, (width - tile_w) // 2), max(0, width - tile_w)]
    ys = [0, max(0, height - tile_h)]
    return [(x, y, x + tile_w, y + tile_h) for y in ys for x in xs]


def suppress_cross_class_riders(
    detections: Sequence[Mapping[str, Any]],
    frame_shape: tuple[int, int] | None = None,
    containment_thr: float = 0.70,
    max_vehicle_area_frac: float = 0.035,
) -> list[dict[str, Any]]:
    """
    Spec §2.1.1 rider rule: bicycle/motorcycle + rider must be labeled as a single `0: Vehicle`
    box (never a separate `1: Human` box). Merges tightly contained `Human` boxes into small
    two-wheeler `Vehicle` boxes while leaving pedestrians beside buses/large trucks untouched.
    """
    out = [dict(d, box=[float(v) for v in d["box"]]) for d in detections]
    veh_indices = [i for i, d in enumerate(out) if int(d["cls"]) == 0]
    hum_indices = [i for i, d in enumerate(out) if int(d["cls"]) == 1]
    if not veh_indices or not hum_indices:
        return out

    frame_area = float(frame_shape[0] * frame_shape[1]) if frame_shape is not None else None
    suppressed_humans: set[int] = set()

    for hi in hum_indices:
        hb = out[hi]["box"]
        h_area = max(1e-6, (hb[2] - hb[0]) * (hb[3] - hb[1]))

        best_vi = -1
        best_ratio = containment_thr
        for vi in veh_indices:
            vb = out[vi]["box"]
            vw = max(1e-6, vb[2] - vb[0])
            vh = max(1e-6, vb[3] - vb[1])
            v_area = vw * vh

            is_small_veh = (
                (v_area <= max_vehicle_area_frac * frame_area)
                if frame_area is not None
                else (max(vw, vh) <= 220.0)
            )
            if not is_small_veh or v_area > 6.5 * h_area:
                continue

            ix1 = max(hb[0], vb[0])
            iy1 = max(hb[1], vb[1])
            ix2 = min(hb[2], vb[2])
            iy2 = min(hb[3], vb[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            ratio = inter / h_area
            if ratio >= best_ratio:
                best_ratio = ratio
                best_vi = vi

        if best_vi != -1:
            vb = out[best_vi]["box"]
            out[best_vi]["box"] = [
                min(vb[0], hb[0]),
                min(vb[1], hb[1]),
                max(vb[2], hb[2]),
                max(vb[3], hb[3]),
            ]
            suppressed_humans.add(hi)

    return [d for i, d in enumerate(out) if i not in suppressed_humans]


def weighted_boxes_fusion_and_dedup(
    detections: Sequence[Mapping[str, Any]],
    iou_thr: float = 0.58,
    containment_thr: float = 0.85,
    class_conf_thresholds: Mapping[int, float] | None = None,
    skip_containment_classes: tuple[int, ...] = (1,),
    suppress_riders: bool = True,
    frame_shape: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    """
    Fuse overlapping multi-tile / multi-model detections via class-aware WBF, remove nested
    duplicate boxes (Spec §9.1 Example 4), optionally merge two-wheeler riders (Spec §2.1.1),
    and sort globally descending by confidence score for unscored server submission order.
    """
    conf_map = dict(DEFAULT_CLASS_CONF_THRESHOLDS)
    if class_conf_thresholds:
        conf_map.update(class_conf_thresholds)

    by_cls: dict[int, list[dict[str, Any]]] = {}
    for det in detections:
        cls_id = int(det["cls"])
        score = float(det.get("score", det.get("confidence", 1.0)))
        if score < conf_map.get(cls_id, 0.25):
            continue
        box = [float(v) for v in det["box"]]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        by_cls.setdefault(cls_id, []).append(
            {
                "cls": cls_id,
                "score": score,
                "box": box,
                "weight": float(det.get("model_weight", 1.0)),
            }
        )

    final_results: list[dict[str, Any]] = []

    for cls_id, items in sorted(by_cls.items()):
        items.sort(key=lambda d: d["score"], reverse=True)
        clusters: list[dict[str, Any]] = []

        for item in items:
            b = np.asarray(item["box"], dtype=np.float64)
            w = item["score"] * item["weight"]
            matched_idx = -1
            best_iou = iou_thr

            if clusters:
                cluster_boxes = np.asarray([c["fused_box"] for c in clusters], dtype=np.float64)
                ious = compute_iou_matrix(b[None, :], cluster_boxes)[0]
                max_i = int(np.argmax(ious))
                if float(ious[max_i]) >= best_iou:
                    matched_idx = max_i

            if matched_idx == -1:
                clusters.append(
                    {
                        "cls": cls_id,
                        "weighted_coords": b * w,
                        "weight_sum": w,
                        "fused_box": b.copy(),
                        "scores": [item["score"]],
                    }
                )
            else:
                c = clusters[matched_idx]
                c["weighted_coords"] = c["weighted_coords"] + b * w
                c["weight_sum"] += w
                c["fused_box"] = c["weighted_coords"] / max(c["weight_sum"], 1e-12)
                c["scores"].append(item["score"])

        fused_cls = [
            {
                "cls": cls_id,
                "score": float(max(c["scores"])),
                "box": [float(v) for v in c["fused_box"]],
            }
            for c in clusters
        ]
        fused_cls.sort(key=lambda d: d["score"], reverse=True)

        if cls_id not in skip_containment_classes and len(fused_cls) > 1:
            kept: list[dict[str, Any]] = []
            for cand in fused_cls:
                cb = cand["box"]
                c_area = max(1e-6, (cb[2] - cb[0]) * (cb[3] - cb[1]))
                is_nested_dup = False
                for prev in kept:
                    pb = prev["box"]
                    p_area = max(1e-6, (pb[2] - pb[0]) * (pb[3] - pb[1]))
                    ix1 = max(cb[0], pb[0])
                    iy1 = max(cb[1], pb[1])
                    ix2 = min(cb[2], pb[2])
                    iy2 = min(cb[3], pb[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    containment = inter / min(c_area, p_area)
                    if containment >= containment_thr:
                        is_nested_dup = True
                        break
                if not is_nested_dup:
                    kept.append(cand)
            fused_cls = kept

        final_results.extend(fused_cls)

    if suppress_riders:
        final_results = suppress_cross_class_riders(final_results, frame_shape=frame_shape)

    final_results.sort(key=lambda d: d["score"], reverse=True)
    return final_results


class CausalTrackletFilter:
    """
    Causal 7.5 FPS temporal tracklet hysteresis filter:
      - `score >= T_high`: passes immediately and advances track hit counter.
      - `T_low <= score < T_high`: passes only once matched across `>= confirm_hits` frames.
      - Confirmed persistent tracks (`hits >= window_size`) missed for 1 frame (e.g., blur)
        can coast for up to `max_coast_frames` via homography warp while strictly in-bounds.
    """

    def __init__(
        self,
        high_thresholds: Mapping[int, float] | None = None,
        low_thresholds: Mapping[int, float] | None = None,
        confirm_hits: int = 2,
        window_size: int = 3,
        max_coast_frames: int = 1,
        iou_match_thr: float = 0.25,
        scene_cut_mad_thr: float = 35.0,
    ):
        self.high_thresholds = dict(DEFAULT_HYSTERESIS_HIGH_THRESHOLDS)
        if high_thresholds:
            self.high_thresholds.update(high_thresholds)
        self.low_thresholds = dict(DEFAULT_HYSTERESIS_LOW_THRESHOLDS)
        if low_thresholds:
            self.low_thresholds.update(low_thresholds)

        self.confirm_hits = max(1, int(confirm_hits))
        self.window_size = max(2, int(window_size))
        self.max_coast_frames = max(0, int(max_coast_frames))
        self.iou_match_thr = float(iou_match_thr)
        self.scene_cut_mad_thr = float(scene_cut_mad_thr)

        self._next_tid = 1
        # tid -> {"cls": int, "box": list[float], "score": float, "hits": int, "missed": int}
        self._tracks: dict[int, dict[str, Any]] = {}

    def reset(self) -> None:
        self._tracks.clear()
        self._next_tid = 1

    @staticmethod
    def _warp_box(box: Sequence[float], homography: np.ndarray | None) -> list[float]:
        if homography is None:
            return [float(v) for v in box]
        cx = 0.5 * (float(box[0]) + float(box[2]))
        cy = 0.5 * (float(box[1]) + float(box[3]))
        vec = np.array([cx, cy, 1.0], dtype=np.float64)
        proj = homography @ vec
        if abs(proj[2]) < 1e-8:
            return [float(v) for v in box]
        nx, ny = float(proj[0] / proj[2]), float(proj[1] / proj[2])
        dx, dy = nx - cx, ny - cy
        return [float(box[0]) + dx, float(box[1]) + dy, float(box[2]) + dx, float(box[3]) + dy]

    @staticmethod
    def _in_bounds(box: Sequence[float], frame_shape: tuple[int, int] | None) -> bool:
        if box[2] <= box[0] or box[3] <= box[1]:
            return False
        if frame_shape is None:
            return box[0] >= 0.0 and box[1] >= 0.0
        h, w = frame_shape
        return box[0] >= 0.0 and box[1] >= 0.0 and box[2] <= float(w) and box[3] <= float(h)

    def update(
        self,
        detections: Sequence[Mapping[str, Any]],
        homography_prev_to_curr: np.ndarray | None = None,
        frame_shape: tuple[int, int] | None = None,
        scene_cut: bool = False,
        diff_mad: float | None = None,
    ) -> list[dict[str, Any]]:
        if scene_cut or (diff_mad is not None and diff_mad >= self.scene_cut_mad_thr):
            self.reset()

        # Filter candidates below T_low first
        valid_dets: list[dict[str, Any]] = []
        for d in detections:
            cid = int(d["cls"])
            sc = float(d.get("score", d.get("confidence", 1.0)))
            t_low = self.low_thresholds.get(cid, 0.15)
            if sc >= t_low:
                valid_dets.append(dict(d, cls=cid, score=sc, box=[float(v) for v in d["box"]]))

        warped_tracks = {
            tid: {**st, "warped_box": self._warp_box(st["box"], homography_prev_to_curr)}
            for tid, st in self._tracks.items()
        }

        matched_tids: dict[int, int] = {}
        used_tids: set[int] = set()

        # Greedy class-consistent IoU matching (with small-object center proximity fallback)
        pairs: list[tuple[float, int, int]] = []
        for di, det in enumerate(valid_dets):
            db = np.asarray(det["box"], dtype=np.float64)
            dcx, dcy = 0.5 * (db[0] + db[2]), 0.5 * (db[1] + db[3])
            for tid, wst in warped_tracks.items():
                if wst["cls"] != det["cls"]:
                    continue
                wb = np.asarray(wst["warped_box"], dtype=np.float64)
                iou = float(compute_iou_matrix(db[None, :], wb[None, :])[0, 0])
                wcx, wcy = 0.5 * (wb[0] + wb[2]), 0.5 * (wb[1] + wb[3])
                dist = float(np.hypot(dcx - wcx, dcy - wcy))
                max_dim = max(16.0, float(wb[2] - wb[0]), float(wb[3] - wb[1]))
                if iou >= self.iou_match_thr or dist <= max_dim * 1.25:
                    pairs.append((iou * 100.0 - dist * 0.05, di, tid))

        pairs.sort(key=lambda x: x[0], reverse=True)
        used_dets: set[int] = set()
        for _, di, tid in pairs:
            if di in used_dets or tid in used_tids:
                continue
            used_dets.add(di)
            used_tids.add(tid)
            matched_tids[di] = tid

        next_tracks: dict[int, dict[str, Any]] = {}
        emitted: list[dict[str, Any]] = []

        for di, det in enumerate(valid_dets):
            cid = det["cls"]
            sc = det["score"]
            t_high = self.high_thresholds.get(cid, 0.30)

            if di in matched_tids:
                tid = matched_tids[di]
                prev_hits = int(warped_tracks[tid]["hits"])
                hits = min(self.window_size + 1, prev_hits + 1)
            else:
                tid = self._next_tid
                self._next_tid += 1
                hits = 1

            next_tracks[tid] = {
                "cls": cid,
                "box": det["box"],
                "score": sc,
                "hits": hits,
                "missed": 0,
            }

            if sc >= t_high or hits >= self.confirm_hits:
                emitted.append(det)

        # Coast persistent tracks missed for <= max_coast_frames (e.g., 1 blur frame)
        for tid, wst in warped_tracks.items():
            if tid in used_tids:
                continue
            missed = int(wst["missed"]) + 1
            if (
                int(wst["hits"]) >= self.window_size
                and missed <= self.max_coast_frames
                and self._in_bounds(wst["warped_box"], frame_shape)
            ):
                coast_box = wst["warped_box"]
                coast_score = float(wst["score"]) * 0.90
                next_tracks[tid] = {
                    "cls": wst["cls"],
                    "box": coast_box,
                    "score": coast_score,
                    "hits": wst["hits"],
                    "missed": missed,
                }
                emitted.append({"cls": wst["cls"], "score": coast_score, "box": coast_box, "coasted": True})

        self._tracks = next_tracks
        emitted.sort(key=lambda d: float(d["score"]), reverse=True)
        return emitted
