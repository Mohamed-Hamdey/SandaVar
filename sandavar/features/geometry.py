"""Pure geometry functions: body scale, torso axis, zone classification, distance.

All functions are stateless. Inputs are NumPy arrays.
Units: pixels for raw keypoints, L (body scale) for normalized outputs.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from sandavar.pose.coco import Coco

Zone = Literal["head", "torso", "thigh", "other", "none"]


def body_scale(kpts: np.ndarray) -> float:
    """Compute body scale L: distance from mid-shoulder to mid-hip.

    Args:
        kpts: f32[17, 3] keypoints for one fighter.

    Returns:
        L in pixels. Returns NaN if shoulders or hips are invalid.
    """
    if kpts.shape[0] < 17:
        return np.nan

    ls, rs = kpts[Coco.L_SHOULDER], kpts[Coco.R_SHOULDER]
    lh, rh = kpts[Coco.L_HIP], kpts[Coco.R_HIP]

    if ls[2] < 0.3 or rs[2] < 0.3 or lh[2] < 0.3 or rh[2] < 0.3:
        return np.nan

    mid_sh = 0.5 * (ls[:2] + rs[:2])
    mid_hip = 0.5 * (lh[:2] + rh[:2])
    return float(np.linalg.norm(mid_sh - mid_hip))


def torso_axis(kpts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute torso axis unit vector, normal, and body scale L.

    Args:
        kpts: f32[17, 3] keypoints.

    Returns:
        (a, n, L) where a is unit vector hip->shoulders, n is normal, L is scale.
    """
    L = body_scale(kpts)
    if np.isnan(L) or L <= 0:
        return np.array([np.nan, np.nan]), np.array([np.nan, np.nan]), np.nan

    mid_sh = 0.5 * (kpts[Coco.L_SHOULDER, :2] + kpts[Coco.R_SHOULDER, :2])
    mid_hip = 0.5 * (kpts[Coco.L_HIP, :2] + kpts[Coco.R_HIP, :2])

    axis = mid_sh - mid_hip
    a = axis / L
    n = np.array([-a[1], a[0]])
    return a, n, L


def zone_coords(p: np.ndarray, opp: np.ndarray) -> tuple[float, float, float]:
    """Compute zone coordinates (u, v, L) of point p relative to opponent opp.

    u: 0 at opponent hip, 1 at opponent shoulders. Tilt-proof.
    v: lateral offset in L units.
    L: opponent body scale.
    """
    a, n, L = torso_axis(opp)
    if np.isnan(L):
        return np.nan, np.nan, np.nan

    mid_hip = 0.5 * (opp[Coco.L_HIP, :2] + opp[Coco.R_HIP, :2])
    d = p - mid_hip
    u = float(np.dot(d, a)) / L
    v = float(np.dot(d, n)) / L
    return u, v, L


def classify_zone(u: float, v: float, u_knee: float | None = None) -> Zone:
    """Classify a point into head, torso, thigh, or other based on zone rules."""
    if np.isnan(u) or np.isnan(v):
        return "none"

    abs_v = abs(v)

    # Head: u > 1.05 and u <= 1.9 and abs(v) <= 0.7
    if 1.05 < u <= 1.9 and abs_v <= 0.7:
        return "head"

    # Torso: 0.0 <= u <= 1.05 and abs(v) <= 0.7
    if 0.0 <= u <= 1.05 and abs_v <= 0.7:
        return "torso"

    # Thigh: u_knee <= u < 0.0 and abs(v) <= 0.6
    lower_bound = u_knee if u_knee is not None else -0.5
    if lower_bound <= u < 0.0 and abs_v <= 0.6:
        return "thigh"

    return "other"


def min_target_distance(endpoint: np.ndarray, targets: list[np.ndarray], l_opp: float) -> float:
    """Compute minimum distance from endpoint to any target, normalized by L_opp.

    This is d(t) used to compute closing speed via np.gradient.
    """
    if np.isnan(l_opp) or l_opp <= 0:
        return np.nan

    dists = [
        np.linalg.norm(endpoint - t) for t in targets if t is not None and not np.any(np.isnan(t))
    ]
    if not dists:
        return np.nan

    return float(min(dists) / l_opp)
