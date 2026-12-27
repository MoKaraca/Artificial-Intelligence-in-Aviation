"""Pure-Python Coverage Path Planning (Boustrophedon & Octagon) over WGS84 polygons."""

import math
from typing import Iterable, Literal

from .schemas import LatLon, Waypoint

EARTH_RADIUS_M = 6_378_137.0


def _latlon_to_enu(lat: float, lon: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    cos_lat = math.cos(math.radians(ref_lat))
    x = math.radians(lon - ref_lon) * EARTH_RADIUS_M * cos_lat
    y = math.radians(lat - ref_lat) * EARTH_RADIUS_M
    return x, y


def _enu_to_latlon(x: float, y: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    cos_lat = max(1e-6, math.cos(math.radians(ref_lat)))
    lat = ref_lat + math.degrees(y / EARTH_RADIUS_M)
    lon = ref_lon + math.degrees(x / (EARTH_RADIUS_M * cos_lat))
    return round(lat, 7), round(lon, 7)


def _polygon_area_m2(poly: list[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    area2 = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    return abs(area2) * 0.5


def _polygon_centroid(poly: list[tuple[float, float]]) -> tuple[float, float]:
    n = len(poly)
    area2 = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cross = x1 * y2 - x2 * y1
        area2 += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    if abs(area2) < 1e-6:
        return (sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n)
    return (cx / (3.0 * area2), cy / (3.0 * area2))


def _point_in_polygon(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 <= y < y2) or (y2 <= y < y1):
            x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_int:
                inside = not inside
    return inside


def _scanline_x_intersections(y: float, poly: list[tuple[float, float]]) -> list[float]:
    xs: list[float] = []
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 <= y < y2) or (y2 <= y < y1):
            xs.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
    xs.sort()
    return xs


def _ray_edge_distance(
    cx: float, cy: float, dx: float, dy: float, poly: list[tuple[float, float]]
) -> float | None:
    """Return nearest positive distance from (cx, cy) along unit ray (dx, dy) to polygon boundary."""
    best: float | None = None
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        ex, ey = x2 - x1, y2 - y1
        denom = dx * ey - dy * ex
        if abs(denom) < 1e-9:
            continue
        rx, ry = x1 - cx, y1 - cy
        t = (rx * ey - ry * ex) / denom
        u = (rx * dy - ry * dx) / denom
        if t > 1e-6 and -1e-6 <= u <= 1.0 + 1e-6:
            if best is None or t < best:
                best = t
    return best


def _plan_boustrophedon(
    poly_enu: list[tuple[float, float]], step_m: float
) -> list[tuple[float, float]]:
    ys = [p[1] for p in poly_enu]
    min_y, max_y = min(ys), max(ys)
    height = max_y - min_y
    if height <= 0:
        return []

    scan_ys: list[float] = []
    if height <= step_m:
        scan_ys = [(min_y + max_y) * 0.5]
    else:
        y = min_y + step_m * 0.5
        while y <= max_y - step_m * 0.25:
            scan_ys.append(y)
            y += step_m
        if not scan_ys:
            scan_ys = [(min_y + max_y) * 0.5]

    waypoints: list[tuple[float, float]] = []
    for row_idx, y in enumerate(scan_ys):
        xs = _scanline_x_intersections(y, poly_enu)
        row_pts: list[tuple[float, float]] = []
        for i in range(0, len(xs) - 1, 2):
            x_left, x_right = xs[i], xs[i + 1]
            if x_right - x_left < 0.5:
                mid = (x_left + x_right) * 0.5
                row_pts.append((mid, y))
            else:
                row_pts.append((x_left, y))
                row_pts.append((x_right, y))
        if row_idx % 2 == 1:
            row_pts.reverse()
        waypoints.extend(row_pts)

    if len(waypoints) < 2:
        cx, cy = _polygon_centroid(poly_enu)
        waypoints = [(cx, cy)]
    return waypoints


def _plan_octagon(poly_enu: list[tuple[float, float]], step_m: float) -> list[tuple[float, float]]:
    cx, cy = _polygon_centroid(poly_enu)
    if not _point_in_polygon(cx, cy, poly_enu):
        # Fallback for concave shapes: midpoint of middle horizontal scanline
        ys = [p[1] for p in poly_enu]
        mid_y = (min(ys) + max(ys)) * 0.5
        xs = _scanline_x_intersections(mid_y, poly_enu)
        if len(xs) >= 2:
            cx, cy = (xs[0] + xs[1]) * 0.5, mid_y

    ray_dists: list[float] = []
    angles = [k * (math.pi / 4.0) + (math.pi / 8.0) for k in range(8)]
    for theta in angles:
        d = _ray_edge_distance(cx, cy, math.cos(theta), math.sin(theta), poly_enu)
        if d is not None:
            ray_dists.append(d)

    if not ray_dists:
        return [(cx, cy)]

    max_inscribed = min(ray_dists) * 0.88
    if max_inscribed < 1.0:
        return [(cx, cy)]

    rings: list[float] = []
    r = max_inscribed
    while r >= max(1.0, step_m * 0.45):
        rings.append(r)
        r -= step_m
    if not rings:
        rings = [max_inscribed]

    waypoints: list[tuple[float, float]] = []
    for ring_r in rings:
        for theta in angles:
            px = cx + ring_r * math.cos(theta)
            py = cy + ring_r * math.sin(theta)
            if _point_in_polygon(px, py, poly_enu):
                waypoints.append((px, py))
        # Close each octagon ring back to its starting vertex
        if waypoints:
            first_x = cx + ring_r * math.cos(angles[0])
            first_y = cy + ring_r * math.sin(angles[0])
            if _point_in_polygon(first_x, first_y, poly_enu):
                waypoints.append((first_x, first_y))

    waypoints.append((cx, cy))
    return waypoints


def _path_distance_m(pts: Iterable[tuple[float, float]]) -> float:
    pts_list = list(pts)
    total = 0.0
    for i in range(len(pts_list) - 1):
        dx = pts_list[i + 1][0] - pts_list[i][0]
        dy = pts_list[i + 1][1] - pts_list[i][1]
        total += math.hypot(dx, dy)
    return round(total, 2)


def generate_coverage_plan(
    polygon: list[LatLon],
    pattern: Literal["boustrophedon", "octagon"],
    altitude_m: float,
    overlap_pct: float,
    hfov_deg: float = 78.0,
    max_altitude_m: float = 100.0,
    line_spacing_m: float | None = None,
) -> tuple[list[Waypoint], float, float, float, float]:
    """Generate ordered WGS84 waypoints inside a polygon, returning (waypoints, area_m2, total_distance_m, step_m, swath_m)."""
    safe_alt = min(float(altitude_m), max_altitude_m)
    ref_lat = sum(p.lat for p in polygon) / len(polygon)
    ref_lon = sum(p.lon for p in polygon) / len(polygon)

    poly_enu = [_latlon_to_enu(p.lat, p.lon, ref_lat, ref_lon) for p in polygon]
    area_m2 = round(_polygon_area_m2(poly_enu), 2)

    swath_m = 2.0 * safe_alt * math.tan(math.radians(hfov_deg * 0.5))
    step_m = (
        max(1.0, float(line_spacing_m))
        if line_spacing_m is not None
        else max(1.0, swath_m * (1.0 - overlap_pct / 100.0))
    )

    if pattern == "octagon":
        enu_waypoints = _plan_octagon(poly_enu, step_m)
    else:
        enu_waypoints = _plan_boustrophedon(poly_enu, step_m)

    total_distance_m = _path_distance_m(enu_waypoints)
    waypoints = [
        Waypoint(
            seq=idx,
            lat=lat,
            lon=lon,
            alt_m=round(safe_alt, 2),
        )
        for idx, (x, y) in enumerate(enu_waypoints)
        for lat, lon in [_enu_to_latlon(x, y, ref_lat, ref_lon)]
    ]
    return waypoints, area_m2, total_distance_m, round(step_m, 2), round(swath_m, 2)
