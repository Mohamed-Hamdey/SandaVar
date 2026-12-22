"""S6.1: Audit physics signatures for takedowns and ring-outs."""
import numpy as np
import json
from pathlib import Path
from collections import defaultdict

# COCO keypoint indices
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_ANKLE, RIGHT_ANKLE = 15, 16

def analyze_track(track_path: Path, calibration: dict | None = None):
    """Analyze a single track for takedown and ring-out signatures."""
    with np.load(track_path) as z:
        kpts = z['kpts']
        valid = z['valid']
        ring_xy = z['ring_xy']
        fps = float(z['fps'])
    
    T = kpts.shape[0]
    signatures = {
        'vertical_drops': [],  # Potential takedowns
        'ring_exits': []       # Potential ring-outs
    }
    
    for side_idx, side in enumerate(["red", "blue"]):
        # Compute center of mass (hip midpoint) vertical position over time
        hip_l = kpts[:, side_idx, LEFT_HIP, :2]
        hip_r = kpts[:, side_idx, RIGHT_HIP, :2]
        com_y = (hip_l[:, 1] + hip_r[:, 1]) / 2  # Y increases downward
        
        # Compute vertical velocity (pixels/frame)
        vert_vel = np.diff(com_y)
        
        # Look for rapid drops (positive velocity = moving down)
        DROP_THRESHOLD = 20.0  # pixels/frame (very fast drop)
        for t in range(1, len(vert_vel)):
            if valid[t, side_idx] and vert_vel[t] > DROP_THRESHOLD:
                signatures['vertical_drops'].append({
                    'side': side,
                    'frame': t,
                    'velocity': vert_vel[t],
                    'com_y_start': com_y[t-1],
                    'com_y_end': com_y[t]
                })
        
        # Check ring exits (if calibration exists)
        if calibration is not None:
            ring_polygon = np.array(calibration['source_points_px'])
            
            for t in range(T):
                if not valid[t, side_idx]:
                    continue
                
                # Get ankle midpoint (ground contact point)
                ankle_l = kpts[t, side_idx, LEFT_ANKLE, :2]
                ankle_r = kpts[t, side_idx, RIGHT_ANKLE, :2]
                ankle_mid = (ankle_l + ankle_r) / 2
                
                # Check if outside polygon (simple point-in-polygon test)
                if not point_in_polygon(ankle_mid, ring_polygon):
                    signatures['ring_exits'].append({
                        'side': side,
                        'frame': t,
                        'position': ankle_mid.tolist()
                    })
    
    return signatures

def point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    """Simple ray-casting point-in-polygon test."""
    x, y = point
    n = len(polygon)
    inside = False
    
    p1x, p1y = polygon[0]
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    
    return inside

# Load calibrations
rings_dir = Path("configs/rings")
calibrations = {}
for p in rings_dir.glob("*.json"):
    match_id = p.stem
    with open(p) as f:
        calibrations[match_id] = json.load(f)

# Analyze all tracks
tracks_dir = Path("data/tracks")
all_signatures = defaultdict(lambda: {'vertical_drops': [], 'ring_exits': []})

print(f"{'='*60}")
print(f"PHYSICS SIGNATURE AUDIT")
print(f"{'='*60}\n")

for track_path in sorted(tracks_dir.glob("*.npz"))[:10]:  # First 10 tracks
    shot_id = track_path.stem
    match_id = shot_id.rsplit("_s", 1)[0]
    
    calibration = calibrations.get(match_id)
    sigs = analyze_track(track_path, calibration)
    
    n_drops = len(sigs['vertical_drops'])
    n_exits = len(sigs['ring_exits'])
    
    print(f"{shot_id}: {n_drops} vertical drops, {n_exits} ring exits")
    
    if n_drops > 0:
        all_signatures[shot_id]['vertical_drops'].extend(sigs['vertical_drops'])
    if n_exits > 0:
        all_signatures[shot_id]['ring_exits'].extend(sigs['ring_exits'])

# Summary
print(f"\n{'='*60}")
print(f"SUMMARY (first 10 tracks)")
print(f"{'='*60}")
total_drops = sum(len(s['vertical_drops']) for s in all_signatures.values())
total_exits = sum(len(s['ring_exits']) for s in all_signatures.values())
print(f"Total vertical drops: {total_drops}")
print(f"Total ring exits: {total_exits}")

if total_drops > 0:
    print(f"\nSample vertical drops:")
    for shot_id, sigs in list(all_signatures.items())[:3]:
        for drop in sigs['vertical_drops'][:2]:
            print(f"  {shot_id} frame={drop['frame']} {drop['side']} vel={drop['velocity']:.1f} px/frame")

if total_exits > 0:
    print(f"\nSample ring exits:")
    for shot_id, sigs in list(all_signatures.items())[:3]:
        for exit in sigs['ring_exits'][:2]:
            print(f"  {shot_id} frame={exit['frame']} {exit['side']} pos={exit['position']}")
