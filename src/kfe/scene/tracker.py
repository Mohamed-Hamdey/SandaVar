"""Identity continuity tracker.

Colour is authoritative. select_fighters already requires torso AND headgear
colour agreement, so when it fills both slots we accept its labelling as-is.
Position (IoU + torso distance) is used only to FLAG a continuity conflict for
audit sampling, and previous detections are carried forward to fill gaps.

Stage 1 fixes:
  B1  the unmatched-current fallback used to overwrite an occupied slot,
      destroying a valid detection (observed as lost ring_out frames).
  B2  carry-forward was never implemented: prev was overwritten with None,
      so max_misses could not bridge a gap.
"""

from __future__ import annotations

import numpy as np

TORSO_KPS = [5, 6, 11, 12]


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """IoU between two xyxy boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    if area1 == 0 or area2 == 0:
        return 0.0
    return float(inter / (area1 + area2 - inter))


def compute_torso_distance(kpts1: np.ndarray, kpts2: np.ndarray) -> float:
    """Mean Euclidean distance between confident torso keypoints."""
    dists = []
    for idx in TORSO_KPS:
        if idx < len(kpts1) and idx < len(kpts2):
            if kpts1[idx, 2] > 0.3 and kpts2[idx, 2] > 0.3:
                dists.append(float(np.linalg.norm(kpts1[idx, :2] - kpts2[idx, :2])))
    return float(np.mean(dists)) if dists else 9999.0


class FighterTracker:
    """Keeps red/blue identity across frames without discarding detections."""

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_dist: float = 80.0,
        max_misses: int = 15,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_dist = max_dist
        self.max_misses = max_misses
        self.prev_red: dict | None = None
        self.prev_blue: dict | None = None
        self.miss_count_red = 0
        self.miss_count_blue = 0

    def _cost(self, prev: dict, curr: dict) -> float:
        iou = compute_iou(prev["box"], curr["box"])
        dist = compute_torso_distance(prev["kpts"], curr["kpts"])
        return (1.0 - iou) * 2.0 + (dist / self.max_dist)

    def _continuity_conflict(self, curr_red: dict, curr_blue: dict) -> bool:
        """True when position strongly suggests the colour labels are swapped.

        Reported for audit oversampling; never used to override colour.
        """
        if self.prev_red is None or self.prev_blue is None:
            return False
        if (
            compute_iou(self.prev_red["box"], curr_blue["box"]) < self.iou_threshold
            or compute_iou(self.prev_blue["box"], curr_red["box"]) < self.iou_threshold
        ):
            return False
        same = self._cost(self.prev_red, curr_red) + self._cost(self.prev_blue, curr_blue)
        cross = self._cost(self.prev_red, curr_blue) + self._cost(self.prev_blue, curr_red)
        return cross + 0.5 < same

    def update(self, current_result: dict) -> dict:
        curr_red = current_result.get("red")
        curr_blue = current_result.get("blue")
        result: dict = {
            "red": curr_red,
            "blue": curr_blue,
            "referee_indices": list(current_result.get("referee_indices", [])),
            "ignored_indices": list(current_result.get("ignored_indices", [])),
            "carried_red": False,
            "carried_blue": False,
            "continuity_conflict": False,
        }

        if curr_red is not None and curr_blue is not None:
            result["continuity_conflict"] = self._continuity_conflict(curr_red, curr_blue)
            self.prev_red, self.prev_blue = curr_red, curr_blue
            self.miss_count_red = 0
            self.miss_count_blue = 0
            return result

        for label in ("red", "blue"):
            prev_attr = f"prev_{label}"
            miss_attr = f"miss_count_{label}"
            if result[label] is not None:
                setattr(self, prev_attr, result[label])
                setattr(self, miss_attr, 0)
                continue
            prev = getattr(self, prev_attr)
            misses = getattr(self, miss_attr)
            if prev is not None and misses < self.max_misses:
                result[label] = prev
                result[f"carried_{label}"] = True
                setattr(self, miss_attr, misses + 1)
            else:
                setattr(self, prev_attr, None)
                setattr(self, miss_attr, 0)
        return result
