"""Quick test: visualize fighter selection on one frame."""

import json
from pathlib import Path

import cv2
import numpy as np

from kfe.scene.fighters import select_fighters

# Dynamically find the first valid pose file for mo1
pose_dir = Path("data/poses")
pose_files = sorted(pose_dir.glob("mo1.f137_*.npz"))

if not pose_files:
    print(f"❌ No pose files found for mo1 in {pose_dir}")
    exit(1)

pose_path = pose_files[0]
print(f"📂 Using pose file: {pose_path.name}")

data = np.load(pose_path)
frame_idx = len(data["frames"]) // 2  # Middle frame

# Load corresponding video frame
vid_path = Path("data/raw_videos/mo1.f137.mp4")
cap = cv2.VideoCapture(str(vid_path))
cap.set(cv2.CAP_PROP_POS_FRAMES, data["frames"][frame_idx])
ret, frame = cap.read()
cap.release()

if not ret:
    print("❌ Failed to read frame")
    exit(1)

# Load ring calibration
calib_path = Path("configs/rings/mo1.f137.json")
with open(calib_path) as f:
    calib = json.load(f)
ring_pts = np.array(calib["source_points_px"], dtype=np.float32)

# Run selection
result = select_fighters(
    boxes=data["boxes"][frame_idx], kpts=data["kpts"][frame_idx], frame=frame, ring_polygon=ring_pts
)

# Visualize
vis = frame.copy()
colors_map = {"red": (0, 0, 255), "blue": (255, 0, 0)}
for side, color in colors_map.items():
    if result[side]:
        box = result[side]["box"].astype(int)
        cv2.rectangle(vis, (box[0], box[1]), (box[2], box[3]), color, 3)
        label = (
            f"{side.upper()} R:{result[side]['red_score']:.2f} B:{result[side]['blue_score']:.2f}"
        )
        cv2.putText(vis, label, (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

# Draw ring polygon
cv2.polylines(vis, [ring_pts.astype(int)], True, (0, 255, 0), 2)

out_path = "data/fighter_test_mo1.jpg"
cv2.imwrite(out_path, vis)
print(f"✅ Saved visualization to {out_path}")
print(
    f"Red: {'FOUND' if result['red'] else 'NOT FOUND'} (R:{result['red']['red_score']:.3f}, B:{result['red']['blue_score']:.3f})"
    if result["red"]
    else "Red: NOT FOUND"
)
print(
    f"Blue: {'FOUND' if result['blue'] else 'NOT FOUND'} (R:{result['blue']['red_score']:.3f}, B:{result['blue']['blue_score']:.3f})"
    if result["blue"]
    else "Blue: NOT FOUND"
)
print(f"Referees ignored: {len(result['referee_indices'])}")
print(f"Ignored (low conf/outside): {len(result['ignored_indices'])}")
