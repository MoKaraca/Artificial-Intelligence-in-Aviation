"""WGS84 <-> ENU transforms, Umeyama Sim(3) alignment, and ATE/RPE scoring."""

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

EARTH_RADIUS_M = 6_378_137.0
DEFAULT_ORIGIN_LAT = 41.0255
DEFAULT_ORIGIN_LON = 28.8895
DEFAULT_ORIGIN_ALT_M = 10.0


@dataclass
class SubmapStitchState:
    """Stateful Atlas sub-map continuity tracker preventing teleportation on LOST->INIT->OK resets."""

    last_ok_enu: np.ndarray | None = None
    submap_offset: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    saw_gap: bool = False
    saw_init_in_gap: bool = False


@dataclass(frozen=True)
class LockedTransform:
    """Frozen pre-cutoff Sim(3) or static-origin alignment that survives rolling history."""

    mode: str  # "sim3" | "static"
    ref_lat: float
    ref_lon: float
    ref_alt: float
    scale: float
    rot: np.ndarray
    trans: np.ndarray
    handoff_offset: np.ndarray
    first_ok: np.ndarray
    use_z_as_north: bool
    nadir_mode: bool = False


def _is_valid_gps(lat: float, lon: float) -> bool:
    return math.isfinite(lat) and math.isfinite(lon) and (abs(lat) > 0.001 or abs(lon) > 0.001)


def latlon_to_enu(
    lat: float,
    lon: float,
    alt_m: float,
    ref_lat: float,
    ref_lon: float,
    ref_alt_m: float = 0.0,
) -> np.ndarray:
    """Convert WGS84 geodetic coordinates to local ENU meters relative to reference."""
    cos_lat = math.cos(math.radians(ref_lat))
    east = math.radians(lon - ref_lon) * EARTH_RADIUS_M * cos_lat
    north = math.radians(lat - ref_lat) * EARTH_RADIUS_M
    up = alt_m - ref_alt_m
    return np.array([east, north, up], dtype=np.float64)


def enu_to_latlon(east_m: float, north_m: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    """Convert local ENU East/North meters back to rounded WGS84 (lat, lon)."""
    cos_lat = max(1e-6, math.cos(math.radians(ref_lat)))
    lat = ref_lat + math.degrees(north_m / EARTH_RADIUS_M)
    lon = ref_lon + math.degrees(east_m / (EARTH_RADIUS_M * cos_lat))
    return round(lat, 7), round(lon, 7)


def umeyama_sim3(src_pts: np.ndarray, dst_pts: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Compute Sim(3) alignment (s, R, t) minimizing sum(||s * R @ src + t - dst||^2).

    src_pts, dst_pts: shape (N, 3).
    """
    n = len(src_pts)
    if n == 0:
        return 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    mu_src = np.mean(src_pts, axis=0)
    mu_dst = np.mean(dst_pts, axis=0)

    if n < 3:
        r = np.eye(3, dtype=np.float64)
        return 1.0, r, mu_dst - mu_src

    src_c = src_pts - mu_src
    dst_c = dst_pts - mu_dst
    var_src = float(np.mean(np.sum(src_c ** 2, axis=1)))
    if var_src < 1e-10:
        r = np.eye(3, dtype=np.float64)
        return 1.0, r, mu_dst - mu_src

    cov = (dst_c.T @ src_c) / float(n)
    u, singular_vals, vt = np.linalg.svd(cov)

    s_mat = np.eye(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s_mat[2, 2] = -1.0

    r = u @ s_mat @ vt
    scale = float(np.sum(singular_vals * np.diag(s_mat)) / var_src)
    scale = max(1e-4, min(scale, 1000.0))
    t = mu_dst - scale * (r @ mu_src)
    return scale, r, t


def align_and_score_trajectory(
    observations: list[dict[str, Any]],
    default_origin_lat: float = DEFAULT_ORIGIN_LAT,
    default_origin_lon: float = DEFAULT_ORIGIN_LON,
    default_origin_alt_m: float = DEFAULT_ORIGIN_ALT_M,
    origin: tuple[float, float, float] | None = None,
    gps_cutoff_ts_ns: int | None = None,
    locked_transform: LockedTransform | None = None,
    out_transform: list[LockedTransform] | None = None,
    camera_mount: str = "nadir",
    stitch_state: SubmapStitchState | None = None,
) -> tuple[list[dict[str, Any]], float | None, float | None]:
    """
    Align monocular SLAM (x, y, z) trajectory to GPS ENU (or fallback campus origin when GPS
    is missing/static) and compute ATE RMSE and RPE RMSE.

    When real drone GPS moves >= 1.5 m, Umeyama Sim(3) fits scale + rotation + translation.
    When gps_cutoff_ts_ns is set, alignment and origin locking strictly use ONLY pre-cutoff
    frames (capture_ts_ns <= gps_cutoff_ts_ns); post-cutoff GPS is never used to estimate
    SLAM positions and is only retained passively for ATE/RPE evaluation. When
    locked_transform is provided, it is applied directly even after pre-cutoff frames have
    rolled out of the rolling history window.
    """
    if not observations:
        return [], None, None

    ts_arr = np.array([int(o["capture_ts_ns"]) for o in observations], dtype=np.int64)
    pre_mask = (
        np.ones(len(observations), dtype=bool)
        if gps_cutoff_ts_ns is None
        else (ts_arr <= int(gps_cutoff_ts_ns))
    )
    valid_gps_mask = np.array(
        [_is_valid_gps(float(o["gps_lat"]), float(o["gps_lon"])) for o in observations],
        dtype=bool,
    )
    pre_valid_gps_mask = pre_mask & valid_gps_mask

    if locked_transform is not None:
        ref_lat = float(locked_transform.ref_lat)
        ref_lon = float(locked_transform.ref_lon)
        ref_alt = float(locked_transform.ref_alt)
    elif origin is not None:
        ref_lat, ref_lon, ref_alt = float(origin[0]), float(origin[1]), float(origin[2])
    else:
        pre_valid_indices = np.flatnonzero(pre_valid_gps_mask)
        if len(pre_valid_indices) > 0:
            first_obs = observations[int(pre_valid_indices[0])]
            ref_lat = float(first_obs["gps_lat"])
            ref_lon = float(first_obs["gps_lon"])
            ref_alt = float(first_obs.get("gps_alt_m") or default_origin_alt_m)
        else:
            ref_lat = default_origin_lat
            ref_lon = default_origin_lon
            ref_alt = default_origin_alt_m

    slam_pts = np.array(
        [[float(o["slam_x"]), float(o["slam_y"]), float(o["slam_z"])] for o in observations],
        dtype=np.float64,
    )
    # Passive ENU GPS array (used strictly on pre_mask for fitting, and on all frames for passive ATE/RPE scoring)
    gps_enu = np.array(
        [
            latlon_to_enu(
                float(o["gps_lat"]) if valid_gps_mask[i] else ref_lat,
                float(o["gps_lon"]) if valid_gps_mask[i] else ref_lon,
                float(o.get("gps_alt_m") or ref_alt),
                ref_lat,
                ref_lon,
                ref_alt,
            )
            for i, o in enumerate(observations)
        ],
        dtype=np.float64,
    )

    ok_mask = np.array([o.get("tracking_state") == "OK" for o in observations], dtype=bool)
    gps_span_m = 0.0

    if locked_transform is not None:
        if locked_transform.mode == "sim3":
            aligned_enu = (
                locked_transform.scale * (slam_pts @ locked_transform.rot.T)
            ) + locked_transform.trans
            if np.any(~pre_mask):
                aligned_enu[~pre_mask] = aligned_enu[~pre_mask] + locked_transform.handoff_offset
        else:
            rel = slam_pts - locked_transform.first_ok
            if locked_transform.nadir_mode:
                # Proper right-handed SO(3) nadir camera -> ENU: East=+X, North=-Y, Up=-Z
                aligned_enu = (
                    np.column_stack((rel[:, 0], -rel[:, 1], -rel[:, 2])) * locked_transform.scale
                )
            else:
                north_col = rel[:, 2] if locked_transform.use_z_as_north else rel[:, 1]
                up_col = -rel[:, 1] if locked_transform.use_z_as_north else rel[:, 2]
                aligned_enu = (
                    np.column_stack((rel[:, 0], north_col, up_col)) * locked_transform.scale
                )
            if np.any(~pre_mask):
                aligned_enu[~pre_mask] = aligned_enu[~pre_mask] + locked_transform.handoff_offset
    else:
        pre_gps_pts = gps_enu[pre_valid_gps_mask]
        gps_span_m = (
            float(np.max(np.linalg.norm(pre_gps_pts - pre_gps_pts[0], axis=1)))
            if len(pre_gps_pts) > 1
            else 0.0
        )

        fit_idx = ok_mask & pre_valid_gps_mask
        if gps_span_m >= 1.5 and int(np.sum(fit_idx)) >= 3:
            scale, rot, trans = umeyama_sim3(slam_pts[fit_idx], gps_enu[fit_idx])
            aligned_enu = (scale * (slam_pts @ rot.T)) + trans
            handoff_offset = np.zeros(3, dtype=np.float64)
            if gps_cutoff_ts_ns is not None:
                k = int(np.flatnonzero(fit_idx)[-1])
                handoff_offset = gps_enu[k] - aligned_enu[k]
                aligned_enu[~pre_mask] = aligned_enu[~pre_mask] + handoff_offset
                if out_transform is not None:
                    out_transform.append(
                        LockedTransform(
                            mode="sim3",
                            ref_lat=ref_lat,
                            ref_lon=ref_lon,
                            ref_alt=ref_alt,
                            scale=float(scale),
                            rot=rot.copy(),
                            trans=trans.copy(),
                            handoff_offset=handoff_offset.copy(),
                            first_ok=np.zeros(3, dtype=np.float64),
                            use_z_as_north=True,
                        )
                    )
        else:
            # Static / missing pre-cutoff GPS mode:
            # ORB-SLAM3 normalizes initial monocular median depth to 1.0 unit; for a 90-deg nadir
            # camera at barometric altitude h, 1 SLAM unit ~ ref_alt meters.
            metric_scale = max(1.0, ref_alt)
            pre_ok_indices = np.flatnonzero(ok_mask & pre_mask)
            any_ok_indices = np.flatnonzero(ok_mask)
            if len(pre_ok_indices) > 0:
                first_ok = slam_pts[int(pre_ok_indices[0])]
            elif len(any_ok_indices) > 0:
                first_ok = slam_pts[int(any_ok_indices[0])]
            else:
                first_ok = slam_pts[0]
            rel = slam_pts - first_ok
            axis_pts = rel[pre_ok_indices] if len(pre_ok_indices) > 0 else rel
            nadir_mode = camera_mount == "nadir" and float(np.ptp(rel[:, 1])) > 1e-6
            use_z_as_north = False
            if nadir_mode:
                # Right-handed SO(3) nadir camera -> ENU: East=+X, North=-Y, Up=-Z (det = +1)
                aligned_enu = np.column_stack((rel[:, 0], -rel[:, 1], -rel[:, 2])) * metric_scale
            else:
                use_z_as_north = float(np.ptp(axis_pts[:, 2])) >= float(np.ptp(axis_pts[:, 1]))
                north_col = rel[:, 2] if use_z_as_north else rel[:, 1]
                up_col = -rel[:, 1] if use_z_as_north else rel[:, 2]
                aligned_enu = np.column_stack((rel[:, 0], north_col, up_col)) * metric_scale
            handoff_offset = np.zeros(3, dtype=np.float64)
            if gps_cutoff_ts_ns is not None and np.any(pre_valid_gps_mask):
                if int(np.sum(fit_idx)) > 0:
                    k = int(np.flatnonzero(fit_idx)[-1])
                else:
                    k = int(np.flatnonzero(pre_valid_gps_mask)[-1])
                handoff_offset = gps_enu[k] - aligned_enu[k]
                aligned_enu[~pre_mask] = aligned_enu[~pre_mask] + handoff_offset
            # Always emit static LockedTransform when any OK frame exists so rolling history never shifts START
            if out_transform is not None and np.any(ok_mask):
                out_transform.append(
                    LockedTransform(
                        mode="static",
                        ref_lat=ref_lat,
                        ref_lon=ref_lon,
                        ref_alt=ref_alt,
                        scale=float(metric_scale),
                        rot=np.eye(3, dtype=np.float64),
                        trans=np.zeros(3, dtype=np.float64),
                        handoff_offset=handoff_offset.copy(),
                        first_ok=first_ok.copy(),
                        use_z_as_north=use_z_as_north,
                        nadir_mode=nadir_mode,
                    )
                )

    # Atlas sub-map stitching + zero-spike LOST/INIT guard (never peeks at post-cutoff GPS)
    st = stitch_state if stitch_state is not None else SubmapStitchState()
    for idx in range(len(observations)):
        if ok_mask[idx]:
            candidate = aligned_enu[idx] + st.submap_offset
            if st.saw_gap and st.last_ok_enu is not None:
                jump_m = float(np.linalg.norm(candidate[:2] - st.last_ok_enu[:2]))
                if st.saw_init_in_gap or jump_m > 2.5:
                    # ORB-SLAM3 spawned a fresh Atlas sub-map at local (0,0,0): stitch seamlessly
                    st.submap_offset = st.last_ok_enu - aligned_enu[idx]
                    candidate = st.last_ok_enu.copy()
            aligned_enu[idx] = candidate
            st.last_ok_enu = candidate.copy()
            st.saw_gap = False
            st.saw_init_in_gap = False
        else:
            state = observations[idx].get("tracking_state")
            st.saw_gap = True
            if state == "INIT":
                st.saw_init_in_gap = True
            if st.last_ok_enu is not None:
                aligned_enu[idx] = st.last_ok_enu.copy()
            elif pre_mask[idx] and pre_valid_gps_mask[idx] and gps_span_m >= 1.5:
                aligned_enu[idx] = gps_enu[idx].copy()
            else:
                aligned_enu[idx] = np.zeros(3, dtype=np.float64)

    errors = np.linalg.norm(aligned_enu - gps_enu, axis=1)
    score_idx = ok_mask if np.any(ok_mask) else np.ones(len(observations), dtype=bool)
    ate_rmse = round(float(np.sqrt(np.mean(errors[score_idx] ** 2))), 3)

    rpe_rmse: float | None = None
    if np.sum(score_idx) >= 2:
        slam_deltas = np.diff(aligned_enu[score_idx], axis=0)
        gps_deltas = np.diff(gps_enu[score_idx], axis=0)
        rel_errs = np.linalg.norm(slam_deltas - gps_deltas, axis=1)
        rpe_rmse = round(float(np.sqrt(np.mean(rel_errs ** 2))), 3)

    out: list[dict[str, Any]] = []
    for obs, enu_pt, err in zip(observations, aligned_enu, errors):
        lat, lon = enu_to_latlon(float(enu_pt[0]), float(enu_pt[1]), ref_lat, ref_lon)
        out.append(
            {
                "capture_ts_ns": int(obs["capture_ts_ns"]),
                "lat": lat,
                "lon": lon,
                "x": round(float(enu_pt[0]), 3),
                "y": round(float(enu_pt[1]), 3),
                "z": round(float(ref_alt + enu_pt[2]), 3),
                "ate_m": round(float(err), 3),
                "tracking_state": str(obs.get("tracking_state", "OK")),
            }
        )

    return out, ate_rmse, rpe_rmse
