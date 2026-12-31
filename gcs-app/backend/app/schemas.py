"""Pydantic v2 request and response schemas for the GCS API."""

from typing import Literal
from pydantic import BaseModel, Field, field_validator


class LatLon(BaseModel):
    """Geographic coordinate in WGS84 degrees."""

    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)


class Waypoint(BaseModel):
    """Single sequential autonomous flight waypoint."""

    seq: int = Field(..., ge=0)
    lat: float
    lon: float
    alt_m: float = Field(..., gt=0.0, le=100.0)


class PlanMissionRequest(BaseModel):
    """Polygon-to-waypoint coverage planning request."""

    polygon: list[LatLon] = Field(..., min_length=3)
    pattern: Literal["boustrophedon", "octagon"] = "boustrophedon"
    altitude_m: float = Field(default=10.0, ge=5.0, le=100.0)
    overlap_pct: float = Field(default=30.0, ge=0.0, le=80.0)
    hfov_deg: float = Field(default=78.0, ge=20.0, le=150.0)
    line_spacing_m: float | None = Field(default=None, ge=1.0, le=50.0)


class PlanMissionResponse(BaseModel):
    """Generated coverage path plan with geometry metrics."""

    mission_id: str
    pattern: Literal["boustrophedon", "octagon"]
    altitude_m: float
    overlap_pct: float
    line_spacing_m: float
    swath_width_m: float
    area_m2: float
    total_distance_m: float
    waypoints: list[Waypoint]


class UploadMissionRequest(BaseModel):
    """Trigger mission upload from TrueNAS to the field MAVLink bridge."""

    mission_id: str = Field(..., min_length=1)


class DroneCommandRequest(BaseModel):
    """Immediate flight-mode override command sent to the field MAVLink bridge."""

    action: Literal["hold", "rtl", "land", "resume"]


class SlamPoseIn(BaseModel):
    """Single ORB-SLAM3 camera pose paired to original frame capture timestamp."""

    capture_ts_ns: int = Field(..., gt=0)
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    x: float
    y: float
    z: float
    ate_m: float | None = Field(default=None, ge=0.0)
    tracking_state: str = "OK"


class SlamPoseBatchRequest(BaseModel):
    """Batch of delayed ORB-SLAM3 poses uploaded by the SLAM worker."""

    poses: list[SlamPoseIn] = Field(..., min_length=1)
    replace: bool = False


class GpsCutoffRequest(BaseModel):
    """Enable or disable simulated GPS cutoff for honest ORB-SLAM3 dead-reckoning."""

    enabled: bool
    cutoff_ts_ns: int | None = Field(default=None, gt=0)


class AnomalyConfigRequest(BaseModel):
    """Dynamic anomaly threshold/overlay config forwarded to field-node over /ws/worker."""

    min_people: int | None = Field(default=None, ge=2, le=100)
    persist_s: float | None = Field(default=None, ge=0.0)
    hold_s: float | None = Field(default=None, ge=0.0)
    box_expand: float | None = Field(default=None, ge=0.5)
    enabled: bool | None = None
    color_bgr: list[int] | str | None = None

    @field_validator("color_bgr")
    @classmethod
    def _validate_color_bgr(cls, v: list[int] | str | None) -> list[int] | None:
        if v is None:
            return None
        if isinstance(v, str):
            parts = [p.strip() for p in v.split(",")]
            if len(parts) != 3:
                raise ValueError("color_bgr string must be 'B,G,R' with 3 integers")
            try:
                nums = [int(float(p)) for p in parts]
            except ValueError as exc:
                raise ValueError("color_bgr values must be numeric") from exc
        else:
            if len(v) != 3:
                raise ValueError("color_bgr array must contain exactly 3 values [B, G, R]")
            nums = [int(x) for x in v]
        return [max(0, min(255, c)) for c in nums]


class GeofenceConfigRequest(BaseModel):
    """Dynamic safety geofence config forwarded to field-node over /ws/worker."""

    mode: Literal["drone", "fixed"] | None = None
    center_lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    center_lon: float | None = Field(default=None, ge=-180.0, le=180.0)
    radius_m: float | None = Field(default=None, ge=0.0)
    max_altitude_m: float | None = Field(default=None, gt=0.0, le=500.0)


class SlamResetRequest(BaseModel):
    """Reset ORB-SLAM3 starting origin to current live drone GPS (or explicit coords)."""

    lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    lon: float | None = Field(default=None, ge=-180.0, le=180.0)
    alt_m: float | None = None
    reset_ts_ns: int | None = Field(default=None, gt=0)
