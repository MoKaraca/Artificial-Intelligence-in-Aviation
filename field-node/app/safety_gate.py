"""Hard local MAVLink Safety Gate enforcing altitude ceiling and campus geofence."""

import math
from typing import Any

EARTH_RADIUS_M = 6_378_137.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return surface distance in meters between two WGS84 points."""
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dlat = p2 - p1
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon * 0.5) ** 2
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def validate_mission(
    waypoints: list[dict[str, Any]],
    max_alt_m: float = 100.0,
    center_lat: float = 41.0255,
    center_lon: float = 28.8895,
    radius_m: float = 250.0,
) -> tuple[bool, str]:
    """Validate waypoints against empty list, altitude limits (0..max_alt_m], and geofence."""
    if not waypoints:
        return False, "Safety gate rejected: empty waypoint list"

    for idx, wp in enumerate(waypoints):
        try:
            alt = float(wp["alt_m"])
            lat = float(wp["lat"])
            lon = float(wp["lon"])
        except (KeyError, TypeError, ValueError):
            return False, f"Safety gate rejected: WP {idx + 1} missing numeric lat/lon/alt_m"

        if alt <= 0.0 or alt > max_alt_m:
            return (
                False,
                f"Safety gate rejected: WP {idx + 1} alt {alt:.2f}m outside (0, {max_alt_m:.1f}m]",
            )

        if radius_m > 0.0:
            dist = haversine_m(lat, lon, center_lat, center_lon)
            if dist > radius_m:
                return (
                    False,
                    f"Safety gate rejected: WP {idx + 1} is {dist:.1f}m outside {radius_m:.0f}m geofence",
                )

    if radius_m <= 0.0:
        return True, f"Safety gate OK (<= {max_alt_m:.1f}m, {len(waypoints)} WPs, local geofence disabled)"
    return True, f"Safety gate OK (<= {max_alt_m:.1f}m, {len(waypoints)} WPs inside geofence)"
