"""1 Hz GPS Ground Truth vs. ORB-SLAM3 comparison metrics and CSV/JSON export."""

from bisect import bisect_left
import csv
from datetime import datetime, timezone
import io
import math
import statistics
from typing import Any

EARTH_RADIUS_M = 6_378_137.0

CSV_COLUMNS = [
    "elapsed_s",
    "capture_ts_ns",
    "timestamp_utc",
    "gps_lat",
    "gps_lon",
    "gps_alt_m",
    "gps_east_m",
    "gps_north_m",
    "slam_lat",
    "slam_lon",
    "slam_alt_m",
    "slam_east_m",
    "slam_north_m",
    "error_2d_m",
    "error_3d_m",
    "tracking_state",
    "gps_cutoff_active",
]


def _is_valid_gps(lat: float, lon: float) -> bool:
    return math.isfinite(lat) and math.isfinite(lon) and (abs(lat) > 0.001 or abs(lon) > 0.001)


def _latlon_to_enu(
    lat: float, lon: float, alt_m: float, ref_lat: float, ref_lon: float, ref_alt_m: float
) -> tuple[float, float, float]:
    cos_lat = max(1e-6, math.cos(math.radians(ref_lat)))
    east = math.radians(lon - ref_lon) * EARTH_RADIUS_M * cos_lat
    north = math.radians(lat - ref_lat) * EARTH_RADIUS_M
    up = alt_m - ref_alt_m
    return east, north, up


def _nearest_index(sorted_ts: list[int], target_ts: int) -> int:
    pos = bisect_left(sorted_ts, target_ts)
    if pos == 0:
        return 0
    if pos == len(sorted_ts):
        return len(sorted_ts) - 1
    if abs(sorted_ts[pos] - target_ts) < abs(sorted_ts[pos - 1] - target_ts):
        return pos
    return pos - 1


def _rmse(values: list[float]) -> float | None:
    if not values:
        return None
    return round(math.sqrt(sum(v * v for v in values) / len(values)), 3)


def _path_len_2d(pts: list[tuple[float, float]]) -> float:
    total = 0.0
    for i in range(1, len(pts)):
        total += math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
    return round(total, 2)


def _ts_ns_to_iso(ts_ns: int) -> str:
    if ts_ns <= 1_000_000_000_000_000:
        return ""
    return datetime.fromtimestamp(ts_ns / 1e9, tz=timezone.utc).isoformat()


def build_gps_slam_comparison(
    telemetry: list[dict[str, Any]],
    slam_poses: list[dict[str, Any]],
    gps_cutoff_ts_ns: int | None = None,
) -> dict[str, Any]:
    """
    Pair GPS ground truth telemetry with ORB-SLAM3 poses at 1-second intervals and
    compute summary ATE/RPE/path-length/pre-vs-post-cutoff localization metrics.
    """
    empty_summary = {
        "paired_seconds": 0,
        "ate_2d_rmse_m": None,
        "ate_3d_rmse_m": None,
        "mean_error_2d_m": None,
        "median_error_2d_m": None,
        "max_error_2d_m": None,
        "rpe_1s_rmse_m": None,
        "gps_distance_m": 0.0,
        "slam_distance_m": 0.0,
        "pre_cutoff_ate_2d_rmse_m": None,
        "post_cutoff_ate_2d_rmse_m": None,
    }

    valid_tel = sorted(
        (
            t
            for t in telemetry
            if int(t.get("capture_ts_ns") or 0) > 0
            and _is_valid_gps(float(t["lat"]), float(t["lon"]))
        ),
        key=lambda r: int(r["capture_ts_ns"]),
    )
    valid_slam = sorted(
        (
            p
            for p in slam_poses
            if int(p.get("capture_ts_ns") or 0) > 0
            and _is_valid_gps(float(p["lat"]), float(p["lon"]))
        ),
        key=lambda r: int(r["capture_ts_ns"]),
    )

    if not valid_tel or not valid_slam:
        return {"summary": empty_summary, "rows": []}

    ok_slam = [p for p in valid_slam if str(p.get("tracking_state", "OK")) == "OK"]
    slam_src = ok_slam if ok_slam else valid_slam

    tel_ts = [int(r["capture_ts_ns"]) for r in valid_tel]
    slam_ts = [int(r["capture_ts_ns"]) for r in slam_src]

    # Prefer overlapping time span; if bench timestamps don't overlap within 5 s, iterate SLAM seconds
    overlap_start = max(tel_ts[0], slam_ts[0])
    overlap_end = min(tel_ts[-1], slam_ts[-1])
    use_overlap = overlap_end >= overlap_start
    if use_overlap:
        start_ns = overlap_start
        end_ns = overlap_end
    else:
        start_ns = slam_ts[0]
        end_ns = slam_ts[-1]

    ONE_SEC_NS = 1_000_000_000
    max_slam_delta_ns = ONE_SEC_NS
    max_tel_delta_ns = ONE_SEC_NS if use_overlap else (3600 * ONE_SEC_NS)

    # Cap pathological huge multi-hour spans to the latest 3600 seconds
    if (end_ns - start_ns) > 3600 * ONE_SEC_NS:
        start_ns = end_ns - 3600 * ONE_SEC_NS

    paired_raw: list[tuple[int, int, dict[str, Any], dict[str, Any]]] = []
    elapsed_s = 0
    sec_ts = start_ns
    while sec_ts <= end_ns:
        si = _nearest_index(slam_ts, sec_ts)
        ti = _nearest_index(tel_ts, sec_ts)
        s_row = slam_src[si]
        t_row = valid_tel[ti]
        if (
            abs(int(s_row["capture_ts_ns"]) - sec_ts) <= max_slam_delta_ns
            and abs(int(t_row["capture_ts_ns"]) - sec_ts) <= max_tel_delta_ns
        ):
            paired_raw.append((elapsed_s, sec_ts, t_row, s_row))
        elapsed_s += 1
        sec_ts += ONE_SEC_NS

    if not paired_raw:
        return {"summary": empty_summary, "rows": []}

    ref_lat = float(paired_raw[0][2]["lat"])
    ref_lon = float(paired_raw[0][2]["lon"])
    ref_alt = float(paired_raw[0][2].get("baro_alt_m") or 0.0)

    rows: list[dict[str, Any]] = []
    errs_2d: list[float] = []
    errs_3d: list[float] = []
    pre_errs_2d: list[float] = []
    post_errs_2d: list[float] = []
    gps_pts: list[tuple[float, float]] = []
    slam_pts: list[tuple[float, float]] = []

    for sec_idx, sec_ts_val, t_row, s_row in paired_raw:
        g_lat = float(t_row["lat"])
        g_lon = float(t_row["lon"])
        g_alt = float(t_row.get("baro_alt_m") or 0.0)
        s_lat = float(s_row["lat"])
        s_lon = float(s_row["lon"])
        s_alt = float(s_row.get("z") or g_alt)

        ge, gn, gu = _latlon_to_enu(g_lat, g_lon, g_alt, ref_lat, ref_lon, ref_alt)
        se, sn, su = _latlon_to_enu(s_lat, s_lon, s_alt, ref_lat, ref_lon, ref_alt)

        e2 = math.hypot(se - ge, sn - gn)
        e3 = math.sqrt((se - ge) ** 2 + (sn - gn) ** 2 + (su - gu) ** 2)
        cutoff_active = bool(gps_cutoff_ts_ns is not None and sec_ts_val > int(gps_cutoff_ts_ns))

        errs_2d.append(e2)
        errs_3d.append(e3)
        if gps_cutoff_ts_ns is not None:
            if cutoff_active:
                post_errs_2d.append(e2)
            else:
                pre_errs_2d.append(e2)

        gps_pts.append((ge, gn))
        slam_pts.append((se, sn))

        rows.append(
            {
                "elapsed_s": sec_idx,
                "capture_ts_ns": sec_ts_val,
                "timestamp_utc": _ts_ns_to_iso(sec_ts_val),
                "gps_lat": round(g_lat, 7),
                "gps_lon": round(g_lon, 7),
                "gps_alt_m": round(g_alt, 2),
                "gps_east_m": round(ge, 3),
                "gps_north_m": round(gn, 3),
                "slam_lat": round(s_lat, 7),
                "slam_lon": round(s_lon, 7),
                "slam_alt_m": round(s_alt, 2),
                "slam_east_m": round(se, 3),
                "slam_north_m": round(sn, 3),
                "error_2d_m": round(e2, 3),
                "error_3d_m": round(e3, 3),
                "tracking_state": str(s_row.get("tracking_state", "OK")),
                "gps_cutoff_active": cutoff_active,
            }
        )

    rpe_errs: list[float] = []
    for i in range(1, len(rows)):
        if rows[i]["elapsed_s"] - rows[i - 1]["elapsed_s"] != 1:
            continue
        dgx = gps_pts[i][0] - gps_pts[i - 1][0]
        dgy = gps_pts[i][1] - gps_pts[i - 1][1]
        dsx = slam_pts[i][0] - slam_pts[i - 1][0]
        dsy = slam_pts[i][1] - slam_pts[i - 1][1]
        rpe_errs.append(math.hypot(dsx - dgx, dsy - dgy))

    summary = {
        "paired_seconds": len(rows),
        "ate_2d_rmse_m": _rmse(errs_2d),
        "ate_3d_rmse_m": _rmse(errs_3d),
        "mean_error_2d_m": round(sum(errs_2d) / len(errs_2d), 3),
        "median_error_2d_m": round(float(statistics.median(errs_2d)), 3),
        "max_error_2d_m": round(max(errs_2d), 3),
        "rpe_1s_rmse_m": _rmse(rpe_errs),
        "gps_distance_m": _path_len_2d(gps_pts),
        "slam_distance_m": _path_len_2d(slam_pts),
        "pre_cutoff_ate_2d_rmse_m": _rmse(pre_errs_2d),
        "post_cutoff_ate_2d_rmse_m": _rmse(post_errs_2d),
    }
    return {"summary": summary, "rows": rows}


def comparison_to_csv(rows: list[dict[str, Any]]) -> str:
    """Serialize 1 Hz comparison rows into RFC-4180 CSV text."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for row in rows:
        writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})
    return buf.getvalue()
