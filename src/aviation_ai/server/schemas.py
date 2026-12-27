"""
Single isolated JSON schema serialization boundary matching TEKNOFEST Spec §8 (Figs. 16 & 17).

Because Fig. 17 in the technical spec is marked as a draft format (e.g., whether `cls`
expects an integer ID, string ID, or class URL endpoint), ALL competition wire formatting
is centralized in this single module for trivial pre-finals adjustments.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence


SPEC_CLASS_NAMES = {
    0: "Vehicle",
    1: "Human",
    2: "FCP",
    3: "FAL",
}

LEGACY_TO_SPEC_CLS = {
    0: 1,  # insan -> Human
    1: 0,  # tasit -> Vehicle
    2: 3,  # uai -> FAL
    3: 2,  # uap -> FCP
}


def parse_server_frame_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize incoming server frame metadata (handling 'NaN' strings when health_status==0)."""
    health = int(entry.get("health_status", 0))

    def _parse_float(val: Any) -> float | None:
        if val is None or isinstance(val, bool):
            return None
        if isinstance(val, str) and val.strip().lower() == "nan":
            return None
        try:
            fval = float(val)
            return fval if fval == fval else None  # NaN check
        except (TypeError, ValueError):
            return None

    tx = _parse_float(entry.get("translation_x"))
    ty = _parse_float(entry.get("translation_y"))
    tz = _parse_float(entry.get("translation_z"))
    gt_xyz = (tx, ty, tz) if (health == 1 and tx is not None and ty is not None and tz is not None) else None

    return {
        "url": entry.get("url", ""),
        "image_url": entry.get("image_url", ""),
        "video_name": entry.get("video_name", ""),
        "session": entry.get("session", ""),
        "health_status": health,
        "gt_xyz": gt_xyz,
    }


def _format_cls_field(cls_id: int, cls_url_prefix: str | None) -> Any:
    if cls_url_prefix:
        prefix = cls_url_prefix.rstrip("/")
        return f"{prefix}/{cls_id}/"
    return str(cls_id)


def format_frame_prediction(
    prediction_id: int,
    user_url: str,
    frame_url: str,
    detected_objects: Sequence[Mapping[str, Any]],
    translation_xyz: Sequence[float],
    detected_undefined_objects: Sequence[Mapping[str, Any]] = (),
    cls_url_prefix: str | None = None,
) -> dict[str, Any]:
    """
    Serialize one frame's Mission 1 + Mission 2 + Mission 3 predictions into the
    exact Spec Fig. 17 JSON payload dictionary.
    """
    formatted_m1 = []
    for det in detected_objects:
        cls_id = int(det["cls"])
        box = det["box"]
        # Enforce Spec Tables 2 & 4 sentinel constraints strictly
        if cls_id == 0:
            landing_status = "-1"
            motion_status = str(det.get("motion_status", "0"))
        elif cls_id in (2, 3):
            landing_status = str(det.get("landing_status", "0"))
            motion_status = "-1"
        else:
            landing_status = "-1"
            motion_status = "-1"

        formatted_m1.append(
            {
                "cls": _format_cls_field(cls_id, cls_url_prefix),
                "landing_status": landing_status,
                "motion_status": motion_status,
                "top_left_x": round(float(box[0]), 2),
                "top_left_y": round(float(box[1]), 2),
                "bottom_right_x": round(float(box[2]), 2),
                "bottom_right_y": round(float(box[3]), 2),
            }
        )

    tx, ty, tz = float(translation_xyz[0]), float(translation_xyz[1]), float(translation_xyz[2])
    formatted_m2 = [
        {
            "translation_x": round(tx, 4),
            "translation_y": round(ty, 4),
            "translation_z": round(tz, 4),
        }
    ]

    formatted_m3 = []
    for ref_det in detected_undefined_objects:
        box = ref_det["box"]
        formatted_m3.append(
            {
                "object_id": ref_det["object_id"],
                "top_left_x": round(float(box[0]), 2),
                "top_left_y": round(float(box[1]), 2),
                "bottom_right_x": round(float(box[2]), 2),
                "bottom_right_y": round(float(box[3]), 2),
            }
        )

    return {
        "id": int(prediction_id),
        "user": user_url,
        "frame": frame_url,
        "detected_objects": formatted_m1,
        "detected_translations": formatted_m2,
        "detected_undefined_objects": formatted_m3,
    }
