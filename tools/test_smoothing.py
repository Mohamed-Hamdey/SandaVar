"""Visualize raw vs smoothed keypoints on consecutive frames."""

import json
from pathlib import Path

import cv2
import numpy as np

from kfe.scene.fighters import select_fighters
from kfe.scene.smoothing import KeypointSmoother
from kfe.scene.tracker import FighterTracker

pose_path = Path("data/poses/mo1.f137_s001.npz")
data = np.load(pose_path)

vid_path = Path("data/raw_videos/mo1.f137.mp4")
cap = cv2.VideoCapture(str(vid_path))

calib_path = Path("configs/rings/mo1.f137.json")
with open(calib_path) as f:
    ring_pts = np.array(json.load(f)["source_points_px"], dtype=np.float32)

tracker = FighterTracker()
smoother = KeypointSmoother(dt=1 / 30)

# Process 90 frames (~3 seconds)
vis_frames_raw = []
vis_frames_smooth = []

for fi in range(min(90, len(data["frames"]))):
    frame_idx = data["frames"][fi]
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if not ret:
        break

    sel = select_fighters(
        boxes=data["boxes"][fi], kpts=data["kpts"][fi], frame=frame, ring_polygon=ring_pts
    )
    tracked = tracker.update(sel)

    # Draw RAW keypoints
    vis_raw = frame.copy()
    # Draw SMOOTHED keypoints
    vis_smooth = frame.copy()

    for side, color in [("red", (0, 0, 255)), ("blue", (255, 0, 0))]:
        if tracked[side]:
            raw_kpts = tracked[side]["kpts"]
            smooth_kpts = smoother.smooth(raw_kpts, side)

            # Draw connections
            skeleton = [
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
            for a, b in skeleton:
                if a < len(raw_kpts) and b < len(raw_kpts):
                    if raw_kpts[a, 2] > 0.3 and raw_kpts[b, 2] > 0.3:
                        cv2.line(
                            vis_raw,
                            tuple(raw_kpts[a, :2].astype(int)),
                            tuple(raw_kpts[b, :2].astype(int)),
                            color,
                            2,
                        )
                    if smooth_kpts[a, 2] > 0.3 and smooth_kpts[b, 2] > 0.3:
                        cv2.line(
                            vis_smooth,
                            tuple(smooth_kpts[a, :2].astype(int)),
                            tuple(smooth_kpts[b, :2].astype(int)),
                            color,
                            2,
                        )

            # Draw keypoints
            for kp_idx in range(min(17, len(raw_kpts))):
                if raw_kpts[kp_idx, 2] > 0.3:
                    cv2.circle(vis_raw, tuple(raw_kpts[kp_idx, :2].astype(int)), 3, color, -1)
                if smooth_kpts[kp_idx, 2] > 0.3:
                    cv2.circle(
                        vis_smooth, tuple(smooth_kpts[kp_idx, :2].astype(int)), 3, (0, 255, 0), -1
                    )

    vis_frames_raw.append(vis_raw)
    vis_frames_smooth.append(vis_smooth)

cap.release()

# Save comparison frames
out_dir = Path("data/smoothing_test")
out_dir.mkdir(exist_ok=True)
for idx, name in [(0, "start"), (45, "mid"), (-1, "end")]:
    combined = np.hstack([vis_frames_raw[idx], vis_frames_smooth[idx]])
    cv2.imwrite(str(out_dir / f"mo1_compare_{name}.jpg"), combined)

print(f"✅ Saved side-by-side comparison to {out_dir}")
print("Green dots = smoothed | Colored dots = raw")
