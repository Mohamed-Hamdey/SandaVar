"""Identity continuity tracker using Hungarian matching + IoU."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import Dict, List, Optional, Tuple

# COCO keypoint indices for torso distance calculation
TORSO_KPS = [5, 6, 11, 12]  # L/R shoulder, L/R hip


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute IoU between two xyxy boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    if area1 == 0 or area2 == 0:
        return 0.0
    return inter / (area1 + area2 - inter)


def compute_torso_distance(kpts1: np.ndarray, kpts2: np.ndarray) -> float:
    """Mean Euclidean distance between torso keypoints of two detections."""
    dists = []
    for idx in TORSO_KPS:
        if idx < len(kpts1) and idx < len(kpts2):
            if kpts1[idx, 2] > 0.3 and kpts2[idx, 2] > 0.3:
                d = np.linalg.norm(kpts1[idx, :2] - kpts2[idx, :2])
                dists.append(d)
    return np.mean(dists) if dists else 9999.0


class FighterTracker:
    """Maintains Red/Blue identity across frames via Hungarian matching."""
    
    def __init__(self, iou_threshold: float = 0.3, max_dist: float = 80.0):
        self.iou_threshold = iou_threshold
        self.max_dist = max_dist
        self.prev_red: Optional[Dict] = None
        self.prev_blue: Optional[Dict] = None
        self.miss_count_red = 0
        self.miss_count_blue = 0
        self.max_misses = 15  # ~0.5s at 30fps before identity reset
    
    def update(self, current_result: Dict) -> Dict:
        """Match current detections to previous identities.
        
        Args:
            current_result: Output from select_fighters() for current frame
            
        Returns:
            Same structure but with consistent 'red'/'blue' assignments
        """
        curr_red = current_result.get("red")
        curr_blue = current_result.get("blue")
        
        # If no previous state, accept current as-is
        if self.prev_red is None and self.prev_blue is None:
            self.prev_red = curr_red
            self.prev_blue = curr_blue
            self.miss_count_red = 0 if curr_red else 1
            self.miss_count_blue = 0 if curr_blue else 1
            return current_result
        
        # Build cost matrix for Hungarian matching
        prev_fighters = []
        prev_labels = []
        if self.prev_red is not None:
            prev_fighters.append(self.prev_red)
            prev_labels.append("red")
        if self.prev_blue is not None:
            prev_fighters.append(self.prev_blue)
            prev_labels.append("blue")
        
        curr_fighters = []
        curr_labels_map = {}
        if curr_red is not None:
            curr_fighters.append(curr_red)
            curr_labels_map[len(curr_fighters)-1] = "red"
        if curr_blue is not None:
            curr_fighters.append(curr_blue)
            curr_labels_map[len(curr_fighters)-1] = "blue"
        
        n_prev = len(prev_fighters)
        n_curr = len(curr_fighters)
        
        result = {"red": None, "blue": None, 
                  "referee_indices": current_result.get("referee_indices", []),
                  "ignored_indices": current_result.get("ignored_indices", [])}
        
        if n_prev == 0 or n_curr == 0:
            # No match possible; carry forward or reset
            if n_curr > 0:
                for c in curr_fighters:
                    label = curr_labels_map[curr_fighters.index(c)]
                    result[label] = c
            self._update_miss_counts(curr_red, curr_blue)
            self.prev_red = curr_red
            self.prev_blue = curr_blue
            return result
        
        # Cost matrix: lower = better match
        cost = np.zeros((n_prev, n_curr))
        for i, pf in enumerate(prev_fighters):
            for j, cf in enumerate(curr_fighters):
                iou = compute_iou(pf["box"], cf["box"])
                dist = compute_torso_distance(pf["kpts"], cf["kpts"])
                # Combined cost: high IoU + low distance = good match
                cost[i, j] = (1.0 - iou) * 2.0 + (dist / self.max_dist)
        
        # Hungarian assignment
        row_ind, col_ind = linear_sum_assignment(cost)
        
        matched_prev = set()
        matched_curr = set()
        
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < 1.5:  # Threshold for valid match
                label = prev_labels[r]
                result[label] = curr_fighters[c]
                matched_prev.add(r)
                matched_curr.add(c)
        
        # Handle unmatched
        for i in range(n_prev):
            if i not in matched_prev:
                self._increment_miss(prev_labels[i])
        for j in range(n_curr):
            if j not in matched_curr:
                label = curr_labels_map[j]
                result[label] = curr_fighters[j]
        
        # Update state
        self.prev_red = result["red"]
        self.prev_blue = result["blue"]
        self._update_miss_counts(result["red"], result["blue"])
        
        return result
    
    def _increment_miss(self, label: str):
        if label == "red":
            self.miss_count_red += 1
            if self.miss_count_red > self.max_misses:
                self.prev_red = None
                self.miss_count_red = 0
        else:
            self.miss_count_blue += 1
            if self.miss_count_blue > self.max_misses:
                self.prev_blue = None
                self.miss_count_blue = 0
    
    def _update_miss_counts(self, curr_red, curr_blue):
        self.miss_count_red = 0 if curr_red else self.miss_count_red + 1
        self.miss_count_blue = 0 if curr_blue else self.miss_count_blue + 1
        if self.miss_count_red > self.max_misses:
            self.prev_red = None
            self.miss_count_red = 0
        if self.miss_count_blue > self.max_misses:
            self.prev_blue = None
            self.miss_count_blue = 0