"""Full pipeline QC renderer: combines selection, tracking, smoothing, and ring mapping."""

import json

import cv2
import numpy as np

from kfe.scene.fighters import select_fighters
from kfe.scene.smoothing import KeypointSmoother
from kfe.scene.tracker import FighterTracker


class QCRRenderer:
    """Renders full pipeline output for visual quality control."""

    def __init__(self, ring_json_path: str, dt: float = 1 / 30):
        with open(ring_json_path) as f:
            calib = json.load(f)
        self.H = np.array(calib["homography"])
        self.ring_pts_px = np.array(calib["source_points_px"], dtype=np.float32)

        self.tracker = FighterTracker()
        self.smoother = KeypointSmoother(dt=dt)

        # COCO skeleton connections
        self.skeleton = [
            (5, 6),
            (5, 11),
            (6, 12),
            (11, 12),
            (5, 7),
            (6, 8),
            (7, 9),
            (8, 10),
            (11, 13),
            (12, 14),
            (13, 15),
            (14, 16),
        ]

    def _get_ground_world_coords(self, smooth_kpts: np.ndarray) -> tuple[float, float] | None:
        """Map fighter's ground contact point to world meters using ankle midpoint."""
        left_ankle = smooth_kpts[15] if len(smooth_kpts) > 15 else None
        right_ankle = smooth_kpts[16] if len(smooth_kpts) > 16 else None

        pts_to_use = []
        if left_ankle is not None and left_ankle[2] > 0.3:
            pts_to_use.append(left_ankle[:2])
        if right_ankle is not None and right_ankle[2] > 0.3:
            pts_to_use.append(right_ankle[:2])

        # Fallback to hip midpoint if ankles unavailable
        if not pts_to_use:
            left_hip = smooth_kpts[11] if len(smooth_kpts) > 11 else None
            right_hip = smooth_kpts[12] if len(smooth_kpts) > 12 else None
            if left_hip is not None and right_hip is not None:
                if left_hip[2] > 0.3 and right_hip[2] > 0.3:
                    pts_to_use.append((left_hip[:2] + right_hip[:2]) / 2)

        if not pts_to_use:
            return None

        avg_px = np.mean(pts_to_use, axis=0)
        px_homogeneous = np.array([avg_px[0], avg_px[1], 1.0])
        world = self.H @ px_homogeneous
        world /= world[2]
        return (float(world[0]), float(world[1]))

    def render(self, frame: np.ndarray, boxes: np.ndarray, kpts: np.ndarray) -> np.ndarray:
        """Process one frame and return annotated visualization."""
        vis = frame.copy()

        # 1. Draw ring polygon
        cv2.polylines(vis, [self.ring_pts_px.astype(int)], True, (0, 255, 0), 2)

        # 2. Fighter selection + tracking
        sel = select_fighters(boxes, kpts, frame, ring_polygon=self.ring_pts_px)
        tracked = self.tracker.update(sel)

        # 3. Render each fighter
        for side, color in [("red", (0, 0, 255)), ("blue", (255, 0, 0))]:
            if tracked[side] is None:
                continue

            raw_kpts = tracked[side]["kpts"]
            smooth_kpts = self.smoother.smooth(raw_kpts, side)

            # Draw skeleton (screen space)
            for a, b in self.skeleton:
                if a < len(smooth_kpts) and b < len(smooth_kpts):
                    if smooth_kpts[a, 2] > 0.3 and smooth_kpts[b, 2] > 0.3:
                        cv2.line(
                            vis,
                            tuple(smooth_kpts[a, :2].astype(int)),
                            tuple(smooth_kpts[b, :2].astype(int)),
                            color,
                            2,
                        )

            # Draw keypoints (green = smoothed)
            for _i, kp in enumerate(smooth_kpts):
                if kp[2] > 0.3:
                    cv2.circle(vis, tuple(kp[:2].astype(int)), 3, (0, 255, 0), -1)

            # Draw bounding box + label
            box = tracked[side]["box"].astype(int)
            cv2.rectangle(vis, (box[0], box[1]), (box[2], box[3]), color, 2)

            # Show world coords of GROUND POSITION (not torso)
            ground_world = self._get_ground_world_coords(smooth_kpts)
            if ground_world:
                label = f"{side.upper()} ({ground_world[0]:.1f}m, {ground_world[1]:.1f}m)"
                cv2.putText(
                    vis, label, (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                )
            else:
                cv2.putText(
                    vis,
                    f"{side.upper()} (N/A)",
                    (box[0], box[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

        return vis
