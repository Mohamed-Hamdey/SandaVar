"""Test tracker on consecutive frames from mo1."""

import json
from pathlib import Path

import cv2
import numpy as np

from kfe.scene.fighters import select_fighters
from kfe.scene.tracker import FighterTracker

pose_path = Path("data/poses/mo1.f137_s001.npz")
data = np.load(pose_path)

vid_path = Path("data/raw_videos/mo1.f137.mp4")
cap = cv2.VideoCapture(str(vid_path))

calib_path = Path("configs/rings/mo1.f137.json")
with open(calib_path) as f:
    ring_pts = np.array(json.load(f)["source_points_px"], dtype=np.float32)

tracker = FighterTracker()
vis_frames = []

# Process first 60 frames (~2 seconds)
for fi in range(min(60, len(data["frames"]))):
    frame_idx = data["frames"][fi]
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if not ret:
        break

    sel = select_fighters(
        boxes=data["boxes"][fi], kpts=data["kpts"][fi], frame=frame, ring_polygon=ring_pts
    )

    tracked = tracker.update(sel)

    vis = frame.copy()
    colors = {"red": (0, 0, 255), "blue": (255, 0, 0)}
    for side, color in colors.items():
        if tracked[side]:
            box = tracked[side]["box"].astype(int)
            cv2.rectangle(vis, (box[0], box[1]), (box[2], box[3]), color, 3)
            miss = tracker.miss_count_red if side == "red" else tracker.miss_count_blue
            cv2.putText(
                vis,
                f"{side.upper()} miss={miss}",
                (box[0], box[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

    vis_frames.append(vis)

cap.release()

# Save as GIF-like sequence (first, middle, last)
out_dir = Path("data/tracker_test")
out_dir.mkdir(exist_ok=True)
for idx, name in [(0, "start"), (len(vis_frames) // 2, "mid"), (-1, "end")]:
    cv2.imwrite(str(out_dir / f"mo1_tracker_{name}.jpg"), vis_frames[idx])

print(f"✅ Saved tracker test frames to {out_dir}")
print(f"Final miss counts: Red={tracker.miss_count_red}, Blue={tracker.miss_count_blue}")
