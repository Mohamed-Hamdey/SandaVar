"""Patch legacy tracks: add boxes, ring_xy, and metadata (S1.5 fix)."""
import numpy as np
import json
from pathlib import Path

poses_dir = Path("data/poses")
tracks_dir = Path("data/tracks")
rings_dir = Path("configs/rings")

# Load calibration data
calibrations = {}
for p in rings_dir.glob("*.json"):
    match_id = p.stem
    with open(p) as f:
        cal = json.load(f)
    calibrations[match_id] = {
        "H": np.array(cal["homography"]),
        "camera_id": cal.get("camera_id", match_id)
    }

patched = 0
skipped = 0
for track_path in sorted(tracks_dir.glob("*.npz")):
    shot_id = track_path.stem
    match_id = shot_id.rsplit("_s", 1)[0]
    
    # Load track (preserve body_scale and version)
    with np.load(track_path) as z:
        kpts = z['kpts']
        valid = z['valid']
        body_scale = z['body_scale']
        version = z['version']
    
    # Load corresponding pose file (FIX: use shot_id, not match_id)
    pose_path = poses_dir / f"{shot_id}.npz"
    if not pose_path.exists():
        skipped += 1
        continue
    
    with np.load(pose_path) as z:
        all_boxes = z['boxes']  # (T, 8, 4)
        all_kpts = z['kpts']    # (T, 8, 17, 3)
        fps = z['fps']
        width = z['width']
        height = z['height']
        pose_backend = z['pose_backend'] if 'pose_backend' in z.files else 'yolo26n-pose'
        imgsz = z['imgsz'] if 'imgsz' in z.files else 640
        camera_id = z['camera_id'] if 'camera_id' in z.files else 'unknown'
    
    # Extract boxes for the 2 selected fighters
    T = kpts.shape[0]
    T_pose = all_boxes.shape[0]
    
    if T != T_pose:
        print(f"WARNING {shot_id}: T mismatch track={T} pose={T_pose}, using min")
        T = min(T, T_pose)
        kpts = kpts[:T]
        valid = valid[:T]
        body_scale = body_scale[:T]
    
    boxes = np.zeros((T, 2, 4), dtype=np.float32)
    
    for t in range(T):
        # Find 2 fighters with highest confidence in this frame
        conf = all_kpts[t, :, :, 2].mean(axis=1)  # average conf per fighter
        top2 = np.argsort(conf)[-2:][::-1]  # top 2 indices
        boxes[t] = all_boxes[t, top2]
    
    # Compute ring_xy if calibration exists
    ring_xy = np.zeros((T, 2, 2), dtype=np.float32)
    if match_id in calibrations:
        cal = calibrations[match_id]
        H_inv = np.linalg.inv(cal["H"])
        
        for t in range(T):
            for f in range(2):
                if valid[t, f]:
                    # Use ankle midpoint as ground contact point
                    left_ankle = kpts[t, f, 15, :2]   # COCO 15 = left ankle
                    right_ankle = kpts[t, f, 16, :2]  # COCO 16 = right ankle
                    ankle_mid = (left_ankle + right_ankle) / 2
                    
                    # Apply inverse homography
                    pt = np.array([ankle_mid[0], ankle_mid[1], 1.0])
                    world = H_inv @ pt
                    world /= world[2]
                    ring_xy[t, f] = world[:2]
    
    # Save patched track (preserve body_scale and version)
    np.savez(
        track_path,
        kpts=kpts,
        boxes=boxes,
        valid=valid,
        ring_xy=ring_xy,
        body_scale=body_scale,
        version=version,
        fps=np.float32(fps),
        width=np.int32(width),
        height=np.int32(height),
        pose_backend=np.str_(pose_backend),
        imgsz=np.int32(imgsz),
        camera_id=np.str_(camera_id)
    )
    patched += 1
    if patched % 20 == 0:
        print(f"Patched {patched} tracks...")

print(f"\nDone! Patched {patched} tracks. Skipped {skipped} (no pose file).")
