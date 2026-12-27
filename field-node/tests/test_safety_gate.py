"""Unit tests for the local MAVLink safety gate."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.safety_gate import validate_mission  # noqa: E402


def test_valid_mission_passes():
    wps = [
        {"seq": 0, "lat": 41.0255, "lon": 28.8895, "alt_m": 8.0},
        {"seq": 1, "lat": 41.0258, "lon": 28.8898, "alt_m": 10.0},
    ]
    ok, reason = validate_mission(wps, max_alt_m=10.0)
    assert ok is True
    assert "Safety gate OK" in reason


def test_empty_mission_rejected():
    ok, reason = validate_mission([])
    assert ok is False
    assert "empty" in reason.lower()


def test_altitude_above_ceiling_rejected():
    wps = [{"seq": 0, "lat": 41.0255, "lon": 28.8895, "alt_m": 10.5}]
    ok, reason = validate_mission(wps, max_alt_m=10.0)
    assert ok is False
    assert "10.50m" in reason


def test_non_positive_altitude_rejected():
    wps = [{"seq": 0, "lat": 41.0255, "lon": 28.8895, "alt_m": 0.0}]
    ok, reason = validate_mission(wps, max_alt_m=10.0)
    assert ok is False
    assert "0.00m" in reason


def test_geofence_violation_rejected():
    # ~1.1 km away from Orta Bahçe center
    wps = [{"seq": 0, "lat": 41.0355, "lon": 28.8895, "alt_m": 8.0}]
    ok, reason = validate_mission(wps, max_alt_m=10.0, radius_m=250.0)
    assert ok is False
    assert "geofence" in reason.lower()


def test_default_ceiling_allows_100m_and_rejects_above():
    wps_ok = [
        {"seq": 0, "lat": 41.0255, "lon": 28.8895, "alt_m": 50.0},
        {"seq": 1, "lat": 41.0256, "lon": 28.8896, "alt_m": 100.0},
    ]
    ok, reason = validate_mission(wps_ok)
    assert ok is True
    assert "100.0m" in reason

    wps_bad = [{"seq": 0, "lat": 41.0255, "lon": 28.8895, "alt_m": 105.0}]
    ok_bad, reason_bad = validate_mission(wps_bad)
    assert ok_bad is False
    assert "105.00m" in reason_bad


def test_geofence_disabled_when_radius_zero():
    # ~11 km away should pass when local geofence is disabled (radius_m=0.0)
    wps_far = [{"seq": 0, "lat": 41.1255, "lon": 28.9895, "alt_m": 25.0}]
    ok, reason = validate_mission(wps_far, max_alt_m=100.0, radius_m=0.0)
    assert ok is True
    assert "disabled" in reason.lower()

    # Altitude ceiling must STILL be enforced when geofence is disabled
    wps_hi = [{"seq": 0, "lat": 41.1255, "lon": 28.9895, "alt_m": 120.0}]
    ok_hi, _ = validate_mission(wps_hi, max_alt_m=100.0, radius_m=0.0)
    assert ok_hi is False
