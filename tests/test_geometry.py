import numpy as np
import pytest
from sandavar.features.geometry import (
    body_scale,
    classify_zone,
    min_target_distance,
    torso_axis,
    zone_coords,
)
from sandavar.pose.coco import Coco


def _make_kpts(
    nose=(100, 50),
    l_shoulder=(80, 100),
    r_shoulder=(120, 100),
    l_hip=(80, 200),
    r_hip=(120, 200),
    l_knee=(80, 300),
    r_knee=(120, 300),
    conf=1.0,
) -> np.ndarray:
    """Helper to build a 17x3 keypoint array with high confidence on specified joints."""
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[Coco.NOSE] = [*nose, conf]
    kpts[Coco.L_SHOULDER] = [*l_shoulder, conf]
    kpts[Coco.R_SHOULDER] = [*r_shoulder, conf]
    kpts[Coco.L_HIP] = [*l_hip, conf]
    kpts[Coco.R_HIP] = [*r_hip, conf]
    kpts[Coco.L_KNEE] = [*l_knee, conf]
    kpts[Coco.R_KNEE] = [*r_knee, conf]
    return kpts


def test_body_scale() -> None:
    kpts = _make_kpts()
    # mid_shoulder = (100, 100), mid_hip = (100, 200) -> distance = 100
    assert body_scale(kpts) == pytest.approx(100.0)


def test_body_scale_missing_keypoints() -> None:
    kpts = _make_kpts()
    kpts[Coco.L_SHOULDER, 2] = 0.0  # invalidate
    assert np.isnan(body_scale(kpts))


def test_torso_axis() -> None:
    kpts = _make_kpts()
    a, n, L = torso_axis(kpts)
    assert pytest.approx(100.0) == L
    # axis is hip->shoulders = (0, -100) -> unit vector (0, -1)
    assert a[0] == pytest.approx(0.0)
    assert a[1] == pytest.approx(-1.0)
    # normal is (-a[1], a[0]) = (1, 0)
    assert n[0] == pytest.approx(1.0)
    assert n[1] == pytest.approx(0.0)


def test_zone_coords_standing() -> None:
    opp = _make_kpts()
    # Point at opponent's shoulder center
    p = np.array([100.0, 100.0])
    u, v, L = zone_coords(p, opp)
    assert pytest.approx(100.0) == L
    assert u == pytest.approx(1.0)  # at shoulders
    assert v == pytest.approx(0.0)  # centered laterally


def test_zone_coords_leaning_opponent() -> None:
    # Opponent leaning forward 45 degrees
    opp = _make_kpts(
        l_shoulder=(130, 150), r_shoulder=(170, 150), 
        l_hip=(100, 200), r_hip=(100, 200)
    )
    # Point exactly at opponent's shoulder
    p = np.array([150.0, 150.0])
    u, v, _L = zone_coords(p, opp)
    assert u == pytest.approx(1.0, abs=1e-4)
    assert v == pytest.approx(0.0, abs=1e-4)


def test_classify_zone_head() -> None:
    assert classify_zone(u=1.5, v=0.0) == "head"


def test_classify_zone_torso() -> None:
    assert classify_zone(u=0.5, v=0.0) == "torso"


def test_classify_zone_thigh() -> None:
    assert classify_zone(u=-0.2, v=0.0, u_knee=-0.5) == "thigh"


def test_classify_zone_other() -> None:
    assert classify_zone(u=2.5, v=0.0) == "other"
    assert classify_zone(u=0.5, v=1.0) == "other"  # too far laterally


def test_classify_zone_nan() -> None:
    assert classify_zone(u=np.nan, v=0.0) == "none"


def test_min_target_distance() -> None:
    endpoint = np.array([100.0, 150.0])
    target = np.array([100.0, 100.0])
    l_opp = 100.0
    d = min_target_distance(endpoint, [target], l_opp)
    assert d == pytest.approx(0.5)  # distance 50 / L 100