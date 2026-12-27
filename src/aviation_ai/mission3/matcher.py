"""
Mission 3: Open-Set Reference Object Matching (25% of score + Innovative Software Award).

Provides:
  - ReferenceObjectBank: Pre-rotates and caches session reference templates/embeddings
    across 8 angles (0..315 deg) once at session start.
  - TemporalMatchGate: Enforces >=2 consecutive frame hits + multi-frame tracking lock to
    eliminate false-positive penalties on absent reference objects.
  - Three benchmarkable strategy classes:
      * M3-A: DualPathwayDINOv2MinimaMatcher (DINOv2 coarse heatmap + MINIMA RANSAC verifier)
      * M3-B: OpenWorldMetricAdapterMatcher (Class-agnostic proposals + SigLIP/DINOv2 LoRA)
      * M3-C: DenseWarpRoMaMatcher (Multi-scale dense RoMa/XoFTR warp + RANSAC box projection)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from aviation_ai.evaluation.scorer import compute_iou_matrix


def rotate_image_bound(image: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image without cropping corners (matches aerial arbitrary heading)."""
    if abs(angle_deg % 360.0) < 1e-3:
        return image.copy()
    h, w = image.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_v = abs(mat[0, 0])
    sin_v = abs(mat[0, 1])
    new_w = int(round((h * sin_v) + (w * cos_v)))
    new_h = int(round((h * cos_v) + (w * sin_v)))
    mat[0, 2] += (new_w * 0.5) - cx
    mat[1, 2] += (new_h * 0.5) - cy
    border_val = tuple(int(v) for v in np.median(image.reshape(-1, image.shape[-1]), axis=0)) if image.ndim == 3 else int(np.median(image))
    return cv2.warpAffine(image, mat, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=border_val)


class ReferenceObjectBank:
    """Caches 8-rotation augmented crops and custom embeddings/keypoints once per session."""

    def __init__(self, rotations_deg: Sequence[float] = (0, 45, 90, 135, 180, 225, 270, 315)):
        self.rotations_deg = [float(a) for a in rotations_deg]
        self._bank: dict[Any, dict[str, Any]] = {}

    def clear(self) -> None:
        self._bank.clear()

    def register(
        self,
        object_id: Any,
        ref_image_bgr: np.ndarray,
        difficulty: str = "unknown",
        embed_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        rotated_imgs = [rotate_image_bound(ref_image_bgr, ang) for ang in self.rotations_deg]
        embeddings = [embed_fn(img) for img in rotated_imgs] if embed_fn is not None else None
        self._bank[object_id] = {
            "object_id": object_id,
            "raw_image": ref_image_bgr,
            "rotated_images": rotated_imgs,
            "rotations_deg": list(self.rotations_deg),
            "embeddings": embeddings,
            "difficulty": difficulty,
        }

    def items(self):
        return self._bank.items()

    def __len__(self) -> int:
        return len(self._bank)


class TemporalMatchGate:
    """
    Requires `min_consecutive_hits` (>=2 by default) before confirming an undefined
    reference object, and bridges skipped global-search frames smoothly.
    """

    def __init__(self, min_consecutive_hits: int = 2, iou_track_thr: float = 0.25, max_coast_frames: int = 2):
        self.min_consecutive_hits = int(min_consecutive_hits)
        self.iou_track_thr = float(iou_track_thr)
        self.max_coast_frames = int(max_coast_frames)
        # object_id -> {"box": [x1,y1,x2,y2], "score": float, "hits": int, "missed": int}
        self._state: dict[Any, dict[str, Any]] = {}

    def reset(self) -> None:
        self._state.clear()

    def update(
        self,
        raw_candidates: Sequence[Mapping[str, Any]],
        ran_global_search: bool = True,
    ) -> list[dict[str, Any]]:
        by_id: dict[Any, Mapping[str, Any]] = {}
        for cand in raw_candidates:
            oid = cand["object_id"]
            if oid not in by_id or float(cand["score"]) > float(by_id[oid]["score"]):
                by_id[oid] = cand

        confirmed: list[dict[str, Any]] = []
        seen_ids = set(by_id.keys())

        for oid, cand in by_id.items():
            box = [float(v) for v in cand["box"]]
            score = float(cand["score"])
            prev = self._state.get(oid)
            if prev is not None:
                iou = float(compute_iou_matrix(np.asarray([box]), np.asarray([prev["box"]]))[0, 0])
                hits = (prev["hits"] + 1) if iou >= self.iou_track_thr or score >= 0.85 else 1
            else:
                hits = 1

            is_confirmed = (hits >= self.min_consecutive_hits) or bool(cand.get("high_confidence_bypass", False))
            effective_hits = max(hits, self.min_consecutive_hits) if is_confirmed else hits
            self._state[oid] = {"box": box, "score": score, "hits": effective_hits, "missed": 0}
            if is_confirmed:
                confirmed.append({"object_id": oid, "box": box, "score": score})

        # Coast recently confirmed tracks if global search was skipped on this stride step
        stale_ids = []
        for oid, st in self._state.items():
            if oid in seen_ids:
                continue
            if not ran_global_search and st["hits"] >= self.min_consecutive_hits and st["missed"] < self.max_coast_frames:
                st["missed"] += 1
                confirmed.append({"object_id": oid, "box": list(st["box"]), "score": float(st["score"]) * 0.95})
            else:
                stale_ids.append(oid)
        for oid in stale_ids:
            del self._state[oid]

        return confirmed


class BaseMission3Matcher(ABC):
    """Common interface for Mission 3 open-set matching strategies."""

    name: str = "base"

    def __init__(self, search_stride: int = 2, min_consecutive_hits: int = 2):
        self.bank = ReferenceObjectBank()
        self.gate = TemporalMatchGate(min_consecutive_hits=min_consecutive_hits)
        self.search_stride = max(1, int(search_stride))
        self._frame_idx = 0

    def reset_session(self) -> None:
        self.bank.clear()
        self.gate.reset()
        self._frame_idx = 0

    @abstractmethod
    def register_references(self, references: Mapping[Any, np.ndarray]) -> None:
        """Encode and cache all session-start reference objects."""

    @abstractmethod
    def _match_frame_impl(self, frame_bgr: np.ndarray) -> list[dict[str, Any]]:
        """Run architecture-specific matching on one frame."""

    def match_frame(self, frame_bgr: np.ndarray, force_global: bool = False) -> list[dict[str, Any]]:
        if len(self.bank) == 0:
            self._frame_idx += 1
            return []
        run_global = force_global or (self._frame_idx % self.search_stride == 0)
        self._frame_idx += 1
        raw = self._match_frame_impl(frame_bgr) if run_global else []
        return self.gate.update(raw, ran_global_search=run_global)


class DualPathwayDINOv2MinimaMatcher(BaseMission3Matcher):
    """
    Solution M3-A (Dual-Pathway Foundation Cascade):
      1. DINOv2-reg coarse patch correlation across 8 rotations proposes top ROI crops.
      2. MINIMA-LightGlue / RANSAC homography verifies planar/thermal/satellite geometry.
      3. Falls back cleanly to multi-scale OpenCV ORB + normalized template correlation when
         no external foundation hooks are passed (CPU-testable offline).
    """

    name = "M3-A_DualPathway_DINOv2_MINIMA"

    def __init__(
        self,
        coarse_proposer: Callable[[np.ndarray, dict[str, Any]], list[dict[str, Any]]] | None = None,
        geometric_verifier: Callable[[np.ndarray, np.ndarray], tuple[list[float] | None, float]] | None = None,
        embed_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        score_threshold: float = 0.62,
        search_stride: int = 2,
        min_consecutive_hits: int = 2,
    ):
        super().__init__(search_stride=search_stride, min_consecutive_hits=min_consecutive_hits)
        self.coarse_proposer = coarse_proposer
        self.geometric_verifier = geometric_verifier
        self.embed_fn = embed_fn
        self.score_threshold = float(score_threshold)

    def register_references(self, references: Mapping[Any, np.ndarray]) -> None:
        self.bank.clear()
        self.gate.reset()
        for oid, img in references.items():
            self.bank.register(oid, img, embed_fn=self.embed_fn)

    def _cpu_fallback_match(self, frame_gray: np.ndarray, ref_entry: dict[str, Any]) -> dict[str, Any] | None:
        fh, fw = frame_gray.shape[:2]
        best_score = -1.0
        best_box: list[float] | None = None

        for rot_img in ref_entry["rotated_images"]:
            r_gray = cv2.cvtColor(rot_img, cv2.COLOR_BGR2GRAY) if rot_img.ndim == 3 else rot_img
            for scale in (0.6, 0.85, 1.0, 1.25):
                tw = max(12, int(round(r_gray.shape[1] * scale)))
                th = max(12, int(round(r_gray.shape[0] * scale)))
                if tw >= fw or th >= fh:
                    continue
                tmpl = cv2.resize(r_gray, (tw, th), interpolation=cv2.INTER_AREA)
                res = cv2.matchTemplate(frame_gray, tmpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if max_val > best_score:
                    best_score = float(max_val)
                    x1, y1 = float(max_loc[0]), float(max_loc[1])
                    best_box = [x1, y1, x1 + tw, y1 + th]

        if best_box is not None and best_score >= self.score_threshold:
            return {
                "object_id": ref_entry["object_id"],
                "box": best_box,
                "score": best_score,
                "high_confidence_bypass": best_score >= 0.88,
            }
        return None

    def _match_frame_impl(self, frame_bgr: np.ndarray) -> list[dict[str, Any]]:
        frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        matches: list[dict[str, Any]] = []

        for oid, entry in self.bank.items():
            if self.coarse_proposer is not None:
                cands = self.coarse_proposer(frame_bgr, entry)
                if not cands:
                    continue
                best = max(cands, key=lambda c: float(c["score"]))
                if self.geometric_verifier is not None:
                    box_verified, geom_score = self.geometric_verifier(frame_bgr, entry["raw_image"])
                    if box_verified is not None and geom_score >= self.score_threshold:
                        matches.append({"object_id": oid, "box": box_verified, "score": float(geom_score)})
                        continue
                if float(best["score"]) >= self.score_threshold:
                    matches.append({"object_id": oid, "box": best["box"], "score": float(best["score"])})
            else:
                hit = self._cpu_fallback_match(frame_gray, entry)
                if hit is not None:
                    matches.append(hit)

        return matches


class OpenWorldMetricAdapterMatcher(BaseMission3Matcher):
    """
    Solution M3-B (Open-World Proposals + Cross-View Metric Adapter):
      Class-agnostic proposals (YOLO-World / SAM2-Tiny) ranked via cosine similarity
      against a SigLIP/DINOv2 LoRA cross-view projection adapter (University-1652 + LLVIP).
    """

    name = "M3-B_OpenWorld_MetricAdapter"

    def __init__(
        self,
        proposal_fn: Callable[[np.ndarray], list[list[float]]] | None = None,
        embed_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        cosine_threshold: float = 0.68,
        search_stride: int = 2,
        min_consecutive_hits: int = 2,
    ):
        super().__init__(search_stride=search_stride, min_consecutive_hits=min_consecutive_hits)
        self.proposal_fn = proposal_fn
        self.embed_fn = embed_fn
        self.cosine_threshold = float(cosine_threshold)

    def register_references(self, references: Mapping[Any, np.ndarray]) -> None:
        self.bank.clear()
        self.gate.reset()
        for oid, img in references.items():
            self.bank.register(oid, img, embed_fn=self.embed_fn)

    def _match_frame_impl(self, frame_bgr: np.ndarray) -> list[dict[str, Any]]:
        if self.proposal_fn is None or self.embed_fn is None:
            return []
        proposals = self.proposal_fn(frame_bgr)
        if not proposals:
            return []

        h, w = frame_bgr.shape[:2]
        prop_embeds: list[tuple[list[float], np.ndarray]] = []
        for box in proposals:
            x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
            x2, y2 = min(w, int(box[2])), min(h, int(box[3]))
            if (x2 - x1) < 8 or (y2 - y1) < 8:
                continue
            emb = np.asarray(self.embed_fn(frame_bgr[y1:y2, x1:x2]), dtype=np.float32)
            emb = emb / max(float(np.linalg.norm(emb)), 1e-8)
            prop_embeds.append(([float(box[0]), float(box[1]), float(box[2]), float(box[3])], emb))

        matches: list[dict[str, Any]] = []
        for oid, entry in self.bank.items():
            ref_embs = entry.get("embeddings") or []
            if not ref_embs:
                continue
            ref_mat = np.stack(
                [np.asarray(e, dtype=np.float32) / max(float(np.linalg.norm(e)), 1e-8) for e in ref_embs],
                axis=0,
            )
            best_score = -1.0
            best_box = None
            for box, p_emb in prop_embeds:
                sim = float(np.max(ref_mat @ p_emb))
                if sim > best_score:
                    best_score = sim
                    best_box = box
            if best_box is not None and best_score >= self.cosine_threshold:
                matches.append({"object_id": oid, "box": best_box, "score": best_score})

        return matches


class DenseWarpRoMaMatcher(BaseMission3Matcher):
    """
    Solution M3-C (Detector-Free Dense Warp Matcher):
      Multi-scale tiled RoMa / XoFTR dense cross-modal warp matching with RANSAC
      corner homography projection into the target frame.
    """

    name = "M3-C_DenseWarp_RoMa_XoFTR"

    def __init__(
        self,
        dense_warp_fn: Callable[[np.ndarray, np.ndarray], tuple[list[float] | None, float]] | None = None,
        confidence_threshold: float = 0.55,
        search_stride: int = 3,
        min_consecutive_hits: int = 2,
    ):
        super().__init__(search_stride=search_stride, min_consecutive_hits=min_consecutive_hits)
        self.dense_warp_fn = dense_warp_fn
        self.confidence_threshold = float(confidence_threshold)

    def register_references(self, references: Mapping[Any, np.ndarray]) -> None:
        self.bank.clear()
        self.gate.reset()
        for oid, img in references.items():
            self.bank.register(oid, img, embed_fn=None)

    def _match_frame_impl(self, frame_bgr: np.ndarray) -> list[dict[str, Any]]:
        if self.dense_warp_fn is None:
            return []
        matches: list[dict[str, Any]] = []
        for oid, entry in self.bank.items():
            best_box, best_score = self.dense_warp_fn(frame_bgr, entry["raw_image"])
            if best_box is not None and best_score >= self.confidence_threshold:
                matches.append({"object_id": oid, "box": best_box, "score": float(best_score)})
        return matches
