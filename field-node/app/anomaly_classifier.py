"""Ground projection, pure-NumPy DBSCAN, PCA eigenvalue classification, and frame overlay."""

import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import threading
from typing import Any

import cv2
import numpy as np

from .slicing import draw_slice_seam_guides


@dataclass(frozen=True)
class DetectionBox:
    """Single detected object bounding box in image pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    label: str = "person"
    track_id: int | None = None
    cls_id: int = 1

    @property
    def center_px(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)


@dataclass(frozen=True)
class AnomalyCluster:
    """Classified spatial pedestrian cluster or sustained colliding-chain anomaly."""

    classification: str
    person_count: int
    aspect_ratio: float
    density: float
    risk_level: str
    bbox_xyxy: tuple[int, int, int, int]
    centroid_px: tuple[float, float]
    duration_s: float = 0.0
    member_indices: tuple[int, ...] = ()
    group_id: int | None = None


@dataclass
class _TrackedChain:
    """Temporal state for an active colliding chain of pedestrian boxes."""

    group_id: int
    first_seen_s: float
    last_seen_s: float
    bbox_xyxy: tuple[int, int, int, int]
    person_count: int
    centroid_px: tuple[float, float]
    member_track_ids: set[int]
    confirmed: bool = False


def _is_human_box(box: DetectionBox) -> bool:
    return box.cls_id == 1 or box.label.lower() in ("person", "human", "pedestrian")


def _boxes_collide(a: DetectionBox, b: DetectionBox, expand: float = 1.0) -> bool:
    """Return True if boxes touch or overlap after symmetric center scaling by `expand`."""
    if expand == 1.0:
        return a.x1 <= b.x2 and a.x2 >= b.x1 and a.y1 <= b.y2 and a.y2 >= b.y1

    ahw = (a.x2 - a.x1) * 0.5 * expand
    ahh = (a.y2 - a.y1) * 0.5 * expand
    acx, acy = a.center_px
    bhw = (b.x2 - b.x1) * 0.5 * expand
    bhh = (b.y2 - b.y1) * 0.5 * expand
    bcx, bcy = b.center_px
    return (
        (acx - ahw) <= (bcx + bhw)
        and (acx + ahw) >= (bcx - bhw)
        and (acy - ahh) <= (bcy + bhh)
        and (acy + ahh) >= (bcy - bhh)
    )


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter) / float(max(1, area_a + area_b - inter))


def _find_colliding_chains(
    boxes: Sequence[DetectionBox],
    expand: float,
    min_people: int,
) -> list[list[int]]:
    """Find connected components of colliding human boxes preserving original box indices."""
    human_indices = [idx for idx, b in enumerate(boxes) if _is_human_box(b)]
    n = len(human_indices)
    if n < min_people:
        return []

    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        bi = boxes[human_indices[i]]
        for j in range(i + 1, n):
            if _boxes_collide(bi, boxes[human_indices[j]], expand=expand):
                adj[i].append(j)
                adj[j].append(i)

    visited = [False] * n
    chains: list[list[int]] = []
    for start in range(n):
        if visited[start] or not adj[start]:
            visited[start] = True
            continue
        comp_local: list[int] = []
        stack = [start]
        visited[start] = True
        while stack:
            cur = stack.pop()
            comp_local.append(cur)
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)
        if len(comp_local) >= min_people:
            chains.append(sorted(human_indices[k] for k in comp_local))
    return chains


class CollisionChainAnomalyTracker:
    """
    Detects sustained groups of colliding human bounding boxes forming a connected chain
    (count >= min_people) and triggers high-risk AnomalyCluster events once persisted >= persist_s.
    """

    def __init__(
        self,
        min_people: int = 5,
        persist_s: float = 5.0,
        grace_s: float = 1.0,
        box_expand: float = 1.0,
        hold_s: float = 4.0,
    ) -> None:
        self._min_people = max(2, int(min_people))
        self._persist_s = max(0.0, float(persist_s))
        self._grace_s = max(0.0, float(grace_s))
        self._box_expand = max(0.5, float(box_expand))
        self._hold_s = max(0.0, float(hold_s))
        self._next_group_id = 1
        self._groups: list[_TrackedChain] = []
        self._lock = threading.Lock()

    def get_config(self) -> dict[str, Any]:
        """Return current thread-safe tracker configuration."""
        with self._lock:
            return {
                "min_people": self._min_people,
                "persist_s": self._persist_s,
                "grace_s": self._grace_s,
                "hold_s": self._hold_s,
                "box_expand": self._box_expand,
            }

    def update_config(
        self,
        *,
        min_people: int | None = None,
        persist_s: float | None = None,
        grace_s: float | None = None,
        hold_s: float | None = None,
        box_expand: float | None = None,
    ) -> dict[str, Any]:
        """Atomically update tracker parameters at runtime."""
        with self._lock:
            if min_people is not None:
                self._min_people = max(2, int(min_people))
            if persist_s is not None:
                self._persist_s = max(0.0, float(persist_s))
            if grace_s is not None:
                self._grace_s = max(0.0, float(grace_s))
            if hold_s is not None:
                self._hold_s = max(0.0, float(hold_s))
            if box_expand is not None:
                self._box_expand = max(0.5, float(box_expand))
            return {
                "min_people": self._min_people,
                "persist_s": self._persist_s,
                "grace_s": self._grace_s,
                "hold_s": self._hold_s,
                "box_expand": self._box_expand,
            }

    def reset(self) -> None:
        """Clear all tracked temporal chain state."""
        with self._lock:
            self._groups.clear()

    def update(
        self,
        boxes: Sequence[DetectionBox],
        img_w: int,
        img_h: int,
        now_s: float,
    ) -> list[AnomalyCluster]:
        """Update temporal chains with current detections and return confirmed anomalies."""
        with self._lock:
            min_people = self._min_people
            persist_s = self._persist_s
            grace_s = self._grace_s
            hold_s = self._hold_s
            box_expand = self._box_expand
            return self._update_locked(
                boxes, img_w, img_h, now_s, min_people, persist_s, grace_s, hold_s, box_expand
            )

    def _update_locked(
        self,
        boxes: Sequence[DetectionBox],
        img_w: int,
        img_h: int,
        now_s: float,
        min_people: int,
        persist_s: float,
        grace_s: float,
        hold_s: float,
        box_expand: float,
    ) -> list[AnomalyCluster]:
        chains = _find_colliding_chains(boxes, expand=box_expand, min_people=min_people)

        candidates: list[dict[str, Any]] = []
        for idxs in chains:
            c_boxes = [boxes[i] for i in idxs]
            x1 = max(0, int(min(b.x1 for b in c_boxes)))
            y1 = max(0, int(min(b.y1 for b in c_boxes)))
            x2 = min(max(1, img_w - 1), int(max(b.x2 for b in c_boxes)))
            y2 = min(max(1, img_h - 1), int(max(b.y2 for b in c_boxes)))
            cx_px = float(sum(b.center_px[0] for b in c_boxes) / len(c_boxes))
            cy_px = float(sum(b.center_px[1] for b in c_boxes) / len(c_boxes))
            tids = {int(b.track_id) for b in c_boxes if b.track_id is not None}
            candidates.append(
                {
                    "indices": tuple(idxs),
                    "bbox": (x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)),
                    "centroid": (cx_px, cy_px),
                    "tids": tids,
                    "count": len(idxs),
                }
            )

        # Greedy bipartite matching between current candidate chains and active tracked groups
        pairs: list[tuple[float, int, int]] = []
        for ci, cand in enumerate(candidates):
            for gi, grp in enumerate(self._groups):
                tid_overlap = 0.0
                if cand["tids"] and grp.member_track_ids:
                    denom = max(1, min(len(cand["tids"]), len(grp.member_track_ids)))
                    tid_overlap = len(cand["tids"] & grp.member_track_ids) / float(denom)
                box_iou = _bbox_iou(cand["bbox"], grp.bbox_xyxy)
                if tid_overlap >= 0.35 or box_iou >= 0.20:
                    pairs.append((max(tid_overlap, box_iou), ci, gi))
        pairs.sort(key=lambda item: item[0], reverse=True)

        matched_cand: dict[int, int] = {}
        matched_grp: set[int] = set()
        for _, ci, gi in pairs:
            if ci in matched_cand or gi in matched_grp:
                continue
            matched_cand[ci] = gi
            matched_grp.add(gi)

        active_groups: list[_TrackedChain] = []
        confirmed: list[AnomalyCluster] = []
        claimed_indices: set[int] = set()

        def _make_cluster(
            grp: _TrackedChain,
            elapsed_s: float,
            member_indices: tuple[int, ...],
        ) -> AnomalyCluster:
            x1, y1, x2, y2 = grp.bbox_xyxy
            bw = float(max(1, x2 - x1))
            bh = float(max(1, y2 - y1))
            ar = max(bw, bh) / max(1.0, min(bw, bh))
            density = grp.person_count / max(1.0, (bw * bh) / 10000.0)
            return AnomalyCluster(
                classification="Colliding Group Anomaly",
                person_count=grp.person_count,
                aspect_ratio=round(ar, 2),
                density=round(density, 2),
                risk_level="high",
                bbox_xyxy=grp.bbox_xyxy,
                centroid_px=grp.centroid_px,
                duration_s=round(elapsed_s, 1),
                member_indices=member_indices,
                group_id=grp.group_id,
            )

        for ci, cand in enumerate(candidates):
            gi = matched_cand.get(ci)
            if gi is None:
                grp = _TrackedChain(
                    group_id=self._next_group_id,
                    first_seen_s=now_s,
                    last_seen_s=now_s,
                    bbox_xyxy=cand["bbox"],
                    person_count=cand["count"],
                    centroid_px=cand["centroid"],
                    member_track_ids=set(cand["tids"]),
                )
                self._next_group_id += 1
            else:
                grp = self._groups[gi]
                grp.last_seen_s = now_s
                grp.bbox_xyxy = cand["bbox"]
                grp.person_count = cand["count"]
                grp.centroid_px = cand["centroid"]
                if cand["tids"]:
                    grp.member_track_ids = set(cand["tids"])

            claimed_indices.update(cand["indices"])
            active_groups.append(grp)
            elapsed = max(0.0, now_s - grp.first_seen_s)
            if elapsed >= persist_s or grp.confirmed:
                grp.confirmed = True
                confirmed.append(_make_cluster(grp, elapsed, cand["indices"]))

        for gi, grp in enumerate(self._groups):
            if gi in matched_grp:
                continue
            gap_s = now_s - grp.last_seen_s
            if grp.confirmed and hold_s > 0.0 and gap_s <= hold_s:
                # Tracked hold: follow surviving tracked members (by track_id or inside last bbox),
                # falling back to the last known box if temporarily occluded.
                gx1, gy1, gx2, gy2 = grp.bbox_xyxy
                remaining_indices: list[int] = []
                for idx, b in enumerate(boxes):
                    if idx in claimed_indices or not _is_human_box(b):
                        continue
                    in_tids = b.track_id is not None and int(b.track_id) in grp.member_track_ids
                    cx, cy = b.center_px
                    if in_tids or (gx1 <= cx <= gx2 and gy1 <= cy <= gy2):
                        remaining_indices.append(idx)

                if remaining_indices:
                    surviving = [boxes[i] for i in remaining_indices]
                    nx1 = max(0, int(min(b.x1 for b in surviving)))
                    ny1 = max(0, int(min(b.y1 for b in surviving)))
                    nx2 = min(max(1, img_w - 1), int(max(b.x2 for b in surviving)))
                    ny2 = min(max(1, img_h - 1), int(max(b.y2 for b in surviving)))
                    grp.bbox_xyxy = (nx1, ny1, max(nx1 + 1, nx2), max(ny1 + 1, ny2))
                    grp.centroid_px = (
                        float(sum(b.center_px[0] for b in surviving) / len(surviving)),
                        float(sum(b.center_px[1] for b in surviving) / len(surviving)),
                    )
                    new_tids = {int(b.track_id) for b in surviving if b.track_id is not None}
                    if new_tids:
                        grp.member_track_ids = new_tids

                claimed_indices.update(remaining_indices)
                held_members = tuple(sorted(remaining_indices))
                active_groups.append(grp)
                elapsed = max(persist_s, now_s - grp.first_seen_s)
                confirmed.append(_make_cluster(grp, elapsed, held_members))
            elif gap_s <= grace_s:
                active_groups.append(grp)

        self._groups = active_groups
        return confirmed


def project_pixels_to_ground_m(
    centers_px: np.ndarray,
    img_w: int,
    img_h: int,
    alt_m: float,
    hfov_deg: float = 78.0,
) -> np.ndarray:
    """Project 2D nadir pixel coordinates onto local metric ground plane (meters)."""
    if len(centers_px) == 0:
        return np.empty((0, 2), dtype=np.float64)

    fx = (img_w * 0.5) / math.tan(math.radians(hfov_deg * 0.5))
    h = max(float(alt_m), 1.0)
    cx = img_w * 0.5
    cy = img_h * 0.5
    dx_m = ((centers_px[:, 0] - cx) / fx) * h
    dy_m = ((centers_px[:, 1] - cy) / fx) * h
    return np.column_stack((dx_m, dy_m))


def dbscan_2d(pts_m: np.ndarray, eps_m: float = 1.8, min_samples: int = 5) -> list[list[int]]:
    """Pure-NumPy DBSCAN clustering returning index lists for each non-noise cluster."""
    n = len(pts_m)
    if n < min_samples:
        return []

    diffs = pts_m[:, None, :] - pts_m[None, :, :]
    dists = np.linalg.norm(diffs, axis=2)

    visited = np.zeros(n, dtype=bool)
    labels = np.full(n, -1, dtype=int)
    clusters: list[list[int]] = []
    cluster_id = 0

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        neighbors = list(np.where(dists[i] <= eps_m)[0])
        if len(neighbors) < min_samples:
            continue

        labels[i] = cluster_id
        queue = list(neighbors)
        q_idx = 0
        while q_idx < len(queue):
            pt = queue[q_idx]
            q_idx += 1
            if not visited[pt]:
                visited[pt] = True
                pt_neighbors = np.where(dists[pt] <= eps_m)[0]
                if len(pt_neighbors) >= min_samples:
                    for nb in pt_neighbors:
                        if nb not in queue:
                            queue.append(int(nb))
            if labels[pt] == -1:
                labels[pt] = cluster_id

        cluster_members = [idx for idx in range(n) if labels[idx] == cluster_id]
        clusters.append(cluster_members)
        cluster_id += 1

    return clusters


def classify_clusters(
    boxes: list[DetectionBox],
    img_w: int,
    img_h: int,
    alt_m: float,
    hfov_deg: float = 78.0,
    eps_m: float = 1.8,
    min_samples: int = 5,
) -> list[AnomalyCluster]:
    """Run ground projection -> DBSCAN -> PCA eigenvalue aspect ratio & density risk classification."""
    boxes = [b for b in boxes if b.cls_id == 1 or b.label.lower() in ("person", "human", "pedestrian")]
    if len(boxes) < min_samples:
        return []

    centers = np.array([b.center_px for b in boxes], dtype=np.float64)
    pts_m = project_pixels_to_ground_m(centers, img_w, img_h, alt_m, hfov_deg)
    cluster_indices = dbscan_2d(pts_m, eps_m=eps_m, min_samples=min_samples)

    results: list[AnomalyCluster] = []
    for idxs in cluster_indices:
        c_pts = pts_m[idxs]
        cov = np.cov(c_pts.T)
        eigvals = np.linalg.eigvalsh(cov)
        lam2 = float(max(eigvals[0], 0.02))
        lam1 = float(max(eigvals[1], lam2))
        ar = lam1 / lam2

        # Include ~0.6m pedestrian shoulder radius so linear 1-person-wide queues keep realistic footprint area
        semi_major = max(0.75, 2.0 * math.sqrt(lam1))
        semi_minor = max(0.60, 2.0 * math.sqrt(lam2))
        area_m2 = math.pi * semi_major * semi_minor
        density = len(idxs) / area_m2

        if ar >= 2.2 and density < 1.2:
            classification = "Normal Queue Formation"
            risk = "low"
        else:
            classification = "Irregular Crowd / Stampede Risk"
            risk = "high"

        c_boxes = [boxes[i] for i in idxs]
        x1 = max(0, int(min(b.x1 for b in c_boxes)))
        y1 = max(0, int(min(b.y1 for b in c_boxes)))
        x2 = min(img_w - 1, int(max(b.x2 for b in c_boxes)))
        y2 = min(img_h - 1, int(max(b.y2 for b in c_boxes)))
        cx_px = float(np.mean(centers[idxs, 0]))
        cy_px = float(np.mean(centers[idxs, 1]))

        results.append(
            AnomalyCluster(
                classification=classification,
                person_count=len(idxs),
                aspect_ratio=round(ar, 2),
                density=round(density, 2),
                risk_level=risk,
                bbox_xyxy=(x1, y1, x2, y2),
                centroid_px=(cx_px, cy_px),
            )
        )

    return results


def _track_color(track_id: int) -> tuple[int, int, int]:
    """Deterministic high-contrast dark BGR color for daylight visibility."""
    palette = (
        (25, 20, 175),    # deep crimson
        (140, 35, 10),    # deep navy
        (25, 110, 15),    # dark forest green
        (145, 20, 95),    # deep purple
        (15, 65, 165),    # dark burnt orange
        (115, 95, 10),    # dark teal
        (95, 15, 145),    # dark magenta
        (45, 35, 25),     # dark charcoal
    )
    return palette[track_id % len(palette)]


def _class_color(cls_id: int) -> tuple[int, int, int]:
    """Distinct high-contrast dark BGR color per competition class ID."""
    colors = {
        0: (140, 35, 10),   # vehicle: deep navy
        1: (25, 20, 175),   # human: deep crimson
        2: (25, 110, 15),   # fcp: dark forest green
        3: (145, 20, 95),   # fal: deep purple
    }
    return colors.get(cls_id, (45, 35, 25))


def _format_box_tag(b: DetectionBox, show_track_ids: bool = False) -> str:
    """Build compact overlay pill label for tracked/untracked detections."""
    lbl = b.label.lower()
    if lbl in ("person", "human", "pedestrian"):
        return f"#{b.track_id}" if (show_track_ids and b.track_id is not None) else "human"
    short_map = {"vehicle": "veh", "fcp": "fcp", "fal": "fal"}
    prefix = short_map.get(lbl, lbl[:4])
    return f"{prefix} #{b.track_id}" if (show_track_ids and b.track_id is not None) else prefix


def _draw_pill_label(
    img: np.ndarray,
    text: str,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    bg_color: tuple[int, int, int],
    font_scale: float = 0.55,
) -> None:
    """Draw a high-contrast text pill clamped cleanly inside image bounds."""
    cv2.rectangle(img, (x1, y1), (x2, y2), bg_color, -1)
    cv2.putText(
        img,
        text,
        (x1 + 4, y2 - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def annotate_frame(
    frame_bgr: np.ndarray,
    boxes: list[DetectionBox],
    clusters: list[AnomalyCluster],
    telemetry: dict[str, Any],
    fps: float,
    track_history: Mapping[int, Sequence[tuple[float, float]]] | None = None,
    slice_rects: Sequence[tuple[int, int, int, int]] | None = None,
    inference_ms: float | None = None,
    show_track_ids: bool = False,
    show_conf: bool = True,
    hide_anomaly_members: bool = False,
    anomaly_color_bgr: tuple[int, int, int] = (235, 100, 30),
) -> np.ndarray:
    """Bake object boxes, class/confidence pills, optional trails/seams, and telemetry HUD."""
    out = frame_bgr.copy()
    frame_h, frame_w = out.shape[:2]

    if slice_rects:
        draw_slice_seam_guides(out, slice_rects)

    if track_history:
        for tid, pts in track_history.items():
            if len(pts) < 2:
                continue
            trail = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(
                out,
                [trail],
                isClosed=False,
                color=_track_color(tid),
                thickness=3,
                lineType=cv2.LINE_AA,
            )

    suppressed_indices: set[int] = (
        {idx for c in clusters for idx in c.member_indices}
        if hide_anomaly_members and clusters
        else set()
    )

    for idx, b in enumerate(boxes):
        if idx in suppressed_indices:
            continue
        if show_track_ids and b.cls_id == 1 and b.track_id is not None:
            box_color = _track_color(b.track_id)
        else:
            box_color = _class_color(b.cls_id)
        x1, y1, x2, y2 = int(b.x1), int(b.y1), int(b.x2), int(b.y2)
        cv2.rectangle(out, (x1, y1), (x2, y2), box_color, 3)

        tag_text = _format_box_tag(b, show_track_ids=show_track_ids)
        (tw, th), baseline = cv2.getTextSize(tag_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        pill_h = th + baseline + 4
        label_y2 = max(pill_h, y1)
        label_y1 = max(0, label_y2 - pill_h)
        _draw_pill_label(
            out,
            tag_text,
            x1,
            label_y1,
            min(frame_w - 1, x1 + tw + 8),
            label_y2,
            box_color,
            font_scale=0.55,
        )

        if show_conf:
            conf_text = f"{b.conf:.2f}"
            (cw, ch), cbase = cv2.getTextSize(conf_text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
            cpill_h = ch + cbase + 4
            cx1 = x2 + 2
            if cx1 + cw + 8 >= frame_w:
                cx1 = max(0, x1 - cw - 10)
            cx2 = min(frame_w - 1, cx1 + cw + 8)
            cy1 = max(0, min(frame_h - cpill_h - 1, y1))
            cy2 = min(frame_h - 1, cy1 + cpill_h)
            _draw_pill_label(out, conf_text, cx1, cy1, cx2, cy2, box_color, font_scale=0.50)

    for c in clusters:
        x1, y1, x2, y2 = c.bbox_xyxy
        if c.duration_s > 0.0:
            color = anomaly_color_bgr
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
            tag = (
                f"ANOMALY #{c.group_id} ({c.person_count} humans | {c.duration_s:.1f}s)"
                if c.group_id is not None
                else f"ANOMALY ({c.person_count} humans | {c.duration_s:.1f}s)"
            )
            (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.60, 2)
            pill_h = th + baseline + 6
            py2 = max(pill_h, y1)
            py1 = max(0, py2 - pill_h)
            px2 = min(frame_w - 1, x1 + tw + 10)
            px1 = max(0, min(x1, px2 - tw - 10))
            _draw_pill_label(out, tag, px1, py1, px2, py2, color, font_scale=0.60)
        else:
            is_high = c.risk_level == "high"
            color = anomaly_color_bgr if is_high else (129, 185, 16)
            text_color = (255, 255, 255) if is_high else (15, 18, 25)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            tag = f"{c.classification} ({c.person_count} pax | AR {c.aspect_ratio:.2f})"
            cv2.rectangle(out, (x1, max(0, y1 - 22)), (min(out.shape[1] - 1, x1 + 310), y1), color, -1)
            cv2.putText(
                out,
                tag,
                (x1 + 5, max(14, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                text_color,
                1,
                cv2.LINE_AA,
            )

    lat_part = f"  {inference_ms:.0f}ms" if inference_ms is not None else ""
    hud = (
        f"BLM3010 FIELD  MODE:{telemetry.get('mode', '--')}  "
        f"ALT:{float(telemetry.get('baro_alt_m', 0.0)):.1f}m  "
        f"DET:{len(boxes)}  {fps:.1f} FPS{lat_part}"
    )
    cv2.rectangle(out, (8, 8), (640, 32), (15, 18, 25), -1)
    cv2.putText(out, hud, (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (226, 232, 240), 1, cv2.LINE_AA)
    return out


def encode_snapshot_b64(
    frame_bgr: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    max_dim: int = 320,
) -> str:
    """Crop cluster region with padding and encode valid JPEG to base64 string."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    pad_x = max(24, int((x2 - x1) * 0.2))
    pad_y = max(24, int((y2 - y1) * 0.2))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y2 + pad_y)

    crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        crop = frame_bgr

    ch, cw = crop.shape[:2]
    scale = min(1.0, max_dim / max(ch, cw))
    if scale < 1.0:
        crop = cv2.resize(crop, (max(1, int(cw * scale)), max(1, int(ch * scale))))

    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")
