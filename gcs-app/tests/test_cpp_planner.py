"""Unit tests for the pure-Python Boustrophedon and Octagon CPP planner."""

from pathlib import Path
import sys

from pydantic import ValidationError
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.cpp_planner import generate_coverage_plan  # noqa: E402
from app.schemas import LatLon, PlanMissionRequest  # noqa: E402

ORTA_BAHCE_POLYGON = [
    LatLon(lat=41.02585, lon=28.88910),
    LatLon(lat=41.02585, lon=28.88995),
    LatLon(lat=41.02520, lon=28.88995),
    LatLon(lat=41.02520, lon=28.88910),
]


def test_boustrophedon_generates_valid_low_altitude_waypoints():
    waypoints, area_m2, total_dist_m, step_m, swath_m = generate_coverage_plan(
        polygon=ORTA_BAHCE_POLYGON,
        pattern="boustrophedon",
        altitude_m=10.0,
        overlap_pct=30.0,
    )
    assert len(waypoints) >= 4
    assert area_m2 > 4000.0
    assert total_dist_m > 100.0
    assert step_m > 1.0
    assert swath_m > step_m
    assert [w.seq for w in waypoints] == list(range(len(waypoints)))
    assert all(0.0 < w.alt_m <= 10.0 for w in waypoints)


def test_octagon_generates_inscribed_waypoints():
    waypoints, area_m2, total_dist_m, step_m, swath_m = generate_coverage_plan(
        polygon=ORTA_BAHCE_POLYGON,
        pattern="octagon",
        altitude_m=9.5,
        overlap_pct=30.0,
    )
    assert len(waypoints) >= 9
    assert area_m2 > 4000.0
    assert total_dist_m > 50.0
    assert step_m > 1.0
    assert swath_m > step_m
    assert [w.seq for w in waypoints] == list(range(len(waypoints)))
    assert all(w.alt_m == 9.5 for w in waypoints)


def test_manual_line_spacing_overrides_camera_overlap():
    tight_wps, _, tight_dist, tight_step, _ = generate_coverage_plan(
        polygon=ORTA_BAHCE_POLYGON,
        pattern="boustrophedon",
        altitude_m=10.0,
        overlap_pct=30.0,
        line_spacing_m=4.0,
    )
    wide_wps, _, wide_dist, wide_step, _ = generate_coverage_plan(
        polygon=ORTA_BAHCE_POLYGON,
        pattern="boustrophedon",
        altitude_m=10.0,
        overlap_pct=30.0,
        line_spacing_m=16.0,
    )
    assert tight_step == 4.0
    assert wide_step == 16.0
    assert len(wide_wps) < len(tight_wps)
    assert wide_dist < tight_dist

    oct_wps, _, _, oct_step, _ = generate_coverage_plan(
        polygon=ORTA_BAHCE_POLYGON,
        pattern="octagon",
        altitude_m=10.0,
        overlap_pct=0.0,
        line_spacing_m=8.0,
    )
    assert oct_step == 8.0
    assert len(oct_wps) >= 9


def test_altitude_bounds_validated_by_schema():
    valid_req = PlanMissionRequest(
        polygon=ORTA_BAHCE_POLYGON,
        pattern="octagon",
        altitude_m=50.0,
        overlap_pct=30.0,
    )
    assert valid_req.altitude_m == 50.0

    with pytest.raises(ValidationError):
        PlanMissionRequest(
            polygon=ORTA_BAHCE_POLYGON,
            pattern="octagon",
            altitude_m=4.0,
            overlap_pct=30.0,
        )

    with pytest.raises(ValidationError):
        PlanMissionRequest(
            polygon=ORTA_BAHCE_POLYGON,
            pattern="octagon",
            altitude_m=105.0,
            overlap_pct=30.0,
        )
