"""Fighter selection: identify red/blue fighters and filter out the referee.

A person is eligible as a fighter only when BOTH the shrunk torso quad AND the
head patch agree on a color. This kills spectators wearing team-colored logos
and officials, which torso color alone cannot reject.

Size priors reject background coaches/officials (smaller than fighters) and
pair consistency rejects a "fighter" that is much smaller than its partner.
"""

from typing import Any

import cv2
import numpy as np

# COCO keypoint indices
NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_EAR = 3
RIGHT_EAR = 4
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_ANKLE = 15
RIGHT_ANKLE = 16

RING_BORDER_MARGIN_PX = 0

_RED_LO1 = np.array([155, 90, 70], dtype=np.uint8)
_RED_HI1 = np.array([180, 255, 255], dtype=np.uint8)
_RED_LO2 = np.array([0, 90, 70], dtype=np.uint8)
_RED_HI2 = np.array([25, 255, 255], dtype=np.uint8)
_BLUE_LO = np.array([85, 70, 50], dtype=np.uint8)
_BLUE_HI = np.array([145, 255, 255], dtype=np.uint8)
_WHITE_LO = np.array([0, 0, 140], dtype=np.uint8)
_WHITE_HI = np.array([180, 60, 255], dtype=np.uint8)


def _rbw_in_mask(hsv: np.ndarray, mask: np.ndarray, n: int) -> tuple[float, float, float]:
    red = cv2.inRange(hsv, _RED_LO1, _RED_HI1) | cv2.inRange(hsv, _RED_LO2, _RED_HI2)
    blue = cv2.inRange(hsv, _BLUE_LO, _BLUE_HI)
    white = cv2.inRange(hsv, _WHITE_LO, _WHITE_HI)
    return (
        float(cv2.countNonZero(cv2.bitwise_and(red, mask))) / n,
        float(cv2.countNonZero(cv2.bitwise_and(blue, mask))) / n,
        float(cv2.countNonZero(cv2.bitwise_and(white, mask))) / n,
    )


def get_torso_color_scores(
    frame: np.ndarray,
    kpts: np.ndarray,
    person_idx: int,
    shrink: float = 0.6,
    min_kp_conf: float = 0.3,
) -> tuple[float, float, float]:
    """(red, blue, white) ratios inside the shrunk torso quad. Zeros if invalid."""
    if person_idx >= len(kpts):
        return (0.0, 0.0, 0.0)
    kp = kpts[person_idx]
    if kp.ndim != 2 or kp.shape[0] <= RIGHT_HIP:
        return (0.0, 0.0, 0.0)
    ids = (LEFT_SHOULDER, RIGHT_SHOULDER, RIGHT_HIP, LEFT_HIP)
    if any(kp[i, 2] < min_kp_conf for i in ids):
        return (0.0, 0.0, 0.0)

    quad = kp[list(ids), :2].astype(np.float32)
    centroid = quad.mean(axis=0)
    quad = centroid + (quad - centroid) * shrink

    h, w = frame.shape[:2]
    x1, y1 = np.floor(quad.min(axis=0)).astype(int)
    x2, y2 = np.ceil(quad.max(axis=0)).astype(int)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return (0.0, 0.0, 0.0)

    roi = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(quad - [x1, y1]).astype(np.int32), 255)
    n = int(cv2.countNonZero(mask))
    if n < 40:
        return (0.0, 0.0, 0.0)
    return _rbw_in_mask(hsv, mask, n)


def get_head_color_scores(
    frame: np.ndarray,
    kpts: np.ndarray,
    person_idx: int,
    min_kp_conf: float = 0.3,
) -> tuple[float | None, float | None]:
    """(red, blue) ratios in the head patch. Returns (None, None) to abstain
    when the head is not localized, so occlusion never rejects a real fighter.
    """
    if person_idx >= len(kpts):
        return (None, None)
    kp = kpts[person_idx]
    if kp.ndim != 2 or kp.shape[0] <= RIGHT_EAR:
        return (None, None)

    nose = kp[NOSE]
    le, re = kp[LEFT_EAR], kp[RIGHT_EAR]
    le_ok, re_ok = le[2] >= min_kp_conf, re[2] >= min_kp_conf
    nose_ok = nose[2] >= min_kp_conf

    if le_ok and re_ok:
        center = 0.5 * (le[:2] + re[:2])
        # Geometric check: head must be above the shoulders. If not, it's a noisy pose detection.
        if kp.shape[0] > RIGHT_SHOULDER:
            shoulder_y = min(kp[LEFT_SHOULDER, 1], kp[RIGHT_SHOULDER, 1])
            if center[1] > shoulder_y:  # y grows downward, so head y must be < shoulder y
                return (None, None)
        spread = float(np.linalg.norm(le[:2] - re[:2]))
    elif nose_ok and (le_ok or re_ok):
        ear = le if le_ok else re
        center = 0.5 * (nose[:2] + ear[:2])
        spread = 2.0 * float(np.linalg.norm(nose[:2] - ear[:2]))
    elif nose_ok:
        center = nose[:2].astype(np.float32)
        spread = 36.0
    else:
        return (None, None)

    r = max(10, int(0.55 * spread))
    h, w = frame.shape[:2]
    x1, y1 = max(0, int(center[0] - r)), max(0, int(center[1] - r))
    x2, y2 = min(w, int(center[0] + r)), min(h, int(center[1] + r))
    if x2 <= x1 or y2 <= y1:
        return (None, None)
    roi = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, _RED_LO1, _RED_HI1) | cv2.inRange(hsv, _RED_LO2, _RED_HI2)
    blue = cv2.inRange(hsv, _BLUE_LO, _BLUE_HI)
    n = float(roi.shape[0] * roi.shape[1])
    if n == 0:
        return (None, None)
    return (float(cv2.countNonZero(red)) / n, float(cv2.countNonZero(blue)) / n)


def _get_ground_point(
    box: np.ndarray,
    kp: np.ndarray,
    min_ankle_conf: float = 0.3,
) -> tuple[float, float]:
    num_kp = kp.shape[0] if kp.ndim == 2 else 0
    has_left = num_kp > LEFT_ANKLE and kp[LEFT_ANKLE, 2] >= min_ankle_conf
    has_right = num_kp > RIGHT_ANKLE and kp[RIGHT_ANKLE, 2] >= min_ankle_conf
    if has_left and has_right:
        pt = (kp[LEFT_ANKLE, :2] + kp[RIGHT_ANKLE, :2]) / 2.0
        return (float(pt[0]), float(pt[1]))
    if has_left:
        return (float(kp[LEFT_ANKLE, 0]), float(kp[LEFT_ANKLE, 1]))
    if has_right:
        return (float(kp[RIGHT_ANKLE, 0]), float(kp[RIGHT_ANKLE, 1]))
    x1, _, x2, y2 = box
    return (float((x1 + x2) / 2.0), float(y2))


def select_fighters(
    boxes: np.ndarray,
    kpts: np.ndarray,
    frame: np.ndarray,
    ring_polygon: np.ndarray | None = None,
    min_confidence: float = 0.4,
    min_color_ratio: float = 0.15,
    dominance_ratio: float = 1.5,
    max_white_ratio: float = 0.35,
    head_min_ratio: float = 0.18,
    head_dominance: float = 1.2,
    min_size_ratio: float = 0.15,
    max_pair_ratio: float = 0.20,
    ring_margin_px: float = RING_BORDER_MARGIN_PX,
    head_abstain_floor: float = 0.0,
    aspect_min_ratio: float = 0.6,
    aspect_min_height: float = 100.0,
    ring_mode: str = "hard",
) -> dict[str, Any]:
    """Select red/blue fighters. Eligibility requires torso AND headgear color
    agreement (head abstains when not detected). Size priors reject background
    coaches/officials; pair consistency rejects a 'fighter' much smaller than
    its partner.
    """
    num_boxes = len(boxes)
    num_kpts = len(kpts)
    count = min(num_boxes, num_kpts)

    results: dict[str, Any] = {
        "red": None,
        "blue": None,
        "referee_indices": [],
        "ignored_indices": [],
    }
    for i in range(count, num_boxes):
        results["ignored_indices"].append(i)

    poly: np.ndarray | None = None
    if ring_polygon is not None:
        arr = np.asarray(ring_polygon, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] == 2 and len(arr) >= 3:
            poly = arr.reshape(-1, 1, 2)

    candidates = []
    for i in range(count):
        kp = kpts[i]
        num_kp = kp.shape[0] if kp.ndim == 2 else 0
        confs = kp[:, 2] if num_kp > 0 and kp.shape[-1] >= 3 else np.zeros(0)
        valid_kpts_count = int(np.sum(confs > 0.3))
        avg_conf_raw = float(confs[confs > 0.3].mean()) if valid_kpts_count > 0 else 0.0
        if valid_kpts_count < 6:
            results["ignored_indices"].append(i)
            continue
        if avg_conf_raw < min_confidence:
            results["ignored_indices"].append(i)
            continue
        if poly is not None and ring_mode == "hard":
            ground_pt = _get_ground_point(boxes[i], kp)
            inside = cv2.pointPolygonTest(poly, ground_pt, False) >= -ring_margin_px
            if not inside:
                results["ignored_indices"].append(i)
                continue

        # Aspect ratio filter: fighters stand tall. Spectators sitting down are often wider than tall.
        bx1, by1, bx2, by2 = boxes[i]
        bh = by2 - by1
        bw = bx2 - bx1
        if bh < bw * aspect_min_ratio or bh < aspect_min_height:
            results["ignored_indices"].append(i)
            continue

        red_score, blue_score, white_score = get_torso_color_scores(frame, kpts, i)
        if white_score > max_white_ratio:
            results["referee_indices"].append(i)
            continue
        head_red, head_blue = get_head_color_scores(frame, kpts, i)

        area = float((bx2 - bx1) * (by2 - by1))

        candidates.append(
            {
                "idx": i,
                "box": boxes[i],
                "kpts": kp,
                "red_score": red_score,
                "blue_score": blue_score,
                "head_red": head_red,
                "head_blue": head_blue,
                "area": area,
            }
        )

    if not candidates:
        return results

    # Size filter: fighters are the largest people. Coaches/spectators are smaller.
    max_area = max(c["area"] for c in candidates)
    candidates = [c for c in candidates if c["area"] > min_size_ratio * max_area]

    if not candidates:
        return results

    # Sort by color score boosted by size (large, colorful detections win).
    def score(c: dict) -> float:
        color = max(c["red_score"], c["blue_score"])
        size_norm = c["area"] / max_area
        return color * (0.5 + 0.5 * size_norm)

    candidates.sort(key=score, reverse=True)

    def torso_says_red(c: dict) -> bool:
        return (
            c["red_score"] > min_color_ratio and c["red_score"] > c["blue_score"] * dominance_ratio
        )

    def torso_says_blue(c: dict) -> bool:
        return (
            c["blue_score"] > min_color_ratio and c["blue_score"] > c["red_score"] * dominance_ratio
        )

    def _head_uninformative(c: dict) -> bool:
        """Abstain when the head patch carries no team-colour evidence at all.

        A localized-but-off-target patch (face, skin, mat, opponent) must not
        veto a fighter whose torso colour is strong.
        """
        hr, hb = c["head_red"], c["head_blue"]
        if hr is None or hb is None:
            return True
        return max(hr, hb) < head_abstain_floor

    def head_says_red(c: dict) -> bool:
        if _head_uninformative(c):
            return True  # abstain -> don't reject
        return c["head_red"] > head_min_ratio and c["head_red"] > c["head_blue"] * head_dominance

    def head_says_blue(c: dict) -> bool:
        if _head_uninformative(c):
            return True
        return c["head_blue"] > head_min_ratio and c["head_blue"] > c["head_red"] * head_dominance

    assigned_red = False
    assigned_blue = False
    for c in candidates:
        is_red = torso_says_red(c) and head_says_red(c) and not assigned_red
        is_blue = torso_says_blue(c) and head_says_blue(c) and not assigned_blue
        if is_red:
            results["red"] = c
            assigned_red = True
        elif is_blue:
            results["blue"] = c
            assigned_blue = True
        else:
            results["referee_indices"].append(c["idx"])

    # Pair consistency: if both slots filled, they must be similar size.
    if results["red"] is not None and results["blue"] is not None:
        r_area = results["red"]["area"]
        b_area = results["blue"]["area"]
        if min(r_area, b_area) < max_pair_ratio * max(r_area, b_area):
            if r_area < b_area:
                results["referee_indices"].append(results["red"]["idx"])
                results["red"] = None
            else:
                results["referee_indices"].append(results["blue"]["idx"])
                results["blue"] = None

    return results
