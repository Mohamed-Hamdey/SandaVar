"""S6.2b: Tightened physics detectors with aftermath validation."""
import numpy as np
import json
from pathlib import Path

# COCO keypoint indices
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_ANKLE, RIGHT_ANKLE = 15, 16
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6

def point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    """Ray-casting point-in-polygon test."""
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

def detect_events(track_path: Path, calibration: dict | None):
    """Detect takedowns and ring-outs with aftermath validation."""
    with np.load(track_path) as z:
        kpts = z['kpts']
        valid = z['valid']
        fps = float(z['fps'])
    
    T = kpts.shape[0]
    candidates = []
    
    # === TAKEDOWN DETECTION ===
    # Signature: rapid COM drop + sustained low COM (fighter stays down)
    DROP_VELOCITY_THRESHOLD = 30.0  # px/frame (raised from 20)
    LOW_COM_FRAMES = int(fps * 0.5)  # Stay low for at least 0.5s (15 frames at 30fps)
    COOLDOWN_FRAMES = int(fps * 1.5)  # Don't re-trigger for 1.5s
    
    for side_idx, side in enumerate(["red", "blue"]):
        hip_l = kpts[:, side_idx, LEFT_HIP, :2]
        hip_r = kpts[:, side_idx, RIGHT_HIP, :2]
        com_y = (hip_l[:, 1] + hip_r[:, 1]) / 2
        
        # Compute baseline COM (median of first 30 frames)
        baseline_com = np.median(com_y[:min(30, T)])
        
        last_trigger = -COOLDOWN_FRAMES
        
        for t in range(1, T - LOW_COM_FRAMES):
            if not valid[t, side_idx]:
                continue
            
            # Check velocity spike
            vert_vel = com_y[t] - com_y[t-1]
            if vert_vel <= DROP_VELOCITY_THRESHOLD:
                continue
            
            # Check cooldown
            if t - last_trigger < COOLDOWN_FRAMES:
                continue
            
            # Check aftermath: COM stays low for LOW_COM_FRAMES
            com_after = com_y[t:t+LOW_COM_FRAMES]
            if len(com_after) < LOW_COM_FRAMES:
                continue
            
            # COM must stay below baseline + 50px (fighter is on/near ground)
            if np.all(com_after < baseline_com + 50):
                candidates.append({
                    'shot_id': track_path.stem,
                    'frame_idx': t,
                    'side': side,
                    'cls': 'takedown',
                    'confidence': min(1.0, vert_vel / 60.0),
                    'velocity': vert_vel,
                    'frames_outside': 0
                })
                last_trigger = t
    
    # === RING-OUT DETECTION ===
    # Signature: sustained time outside ring (>= 1.0s = 30 frames at 30fps)
    if calibration is not None:
        ring_polygon = np.array(calibration['source_points_px'])
        MIN_OUTSIDE_FRAMES = int(fps * 1.0)  # 1.0s outside
        
        for side_idx, side in enumerate(["red", "blue"]):
            outside_frames = 0
            start_frame = -1
            last_trigger = -MIN_OUTSIDE_FRAMES
            
            for t in range(T):
                if not valid[t, side_idx]:
                    outside_frames = 0
                    continue
                
                ankle_l = kpts[t, side_idx, LEFT_ANKLE, :2]
                ankle_r = kpts[t, side_idx, RIGHT_ANKLE, :2]
                ankle_mid = (ankle_l + ankle_r) / 2
                
                if not point_in_polygon(ankle_mid, ring_polygon):
                    if outside_frames == 0:
                        start_frame = t
                    outside_frames += 1
                    
                    if outside_frames >= MIN_OUTSIDE_FRAMES and t - last_trigger >= MIN_OUTSIDE_FRAMES:
                        candidates.append({
                            'shot_id': track_path.stem,
                            'frame_idx': start_frame,
                            'side': side,
                            'cls': 'ring_out',
                            'confidence': 0.9,
                            'velocity': 0.0,
                            'frames_outside': outside_frames
                        })
                        last_trigger = t
                        outside_frames = 0
                else:
                    outside_frames = 0
    
    return candidates

# Load calibrations
rings_dir = Path("configs/rings")
calibrations = {}
for p in rings_dir.glob("*.json"):
    match_id = p.stem
    with open(p) as f:
        calibrations[match_id] = json.load(f)

# Process all tracks
tracks_dir = Path("data/tracks")
all_candidates = []

print(f"{'='*60}")
print(f"TIGHTENED PHYSICS DETECTORS")
print(f"{'='*60}\n")

for track_path in sorted(tracks_dir.glob("*.npz")):
    shot_id = track_path.stem
    match_id = shot_id.rsplit("_s", 1)[0]
    
    calibration = calibrations.get(match_id)
    cands = detect_events(track_path, calibration)
    
    if cands:
        all_candidates.extend(cands)
        takedowns = sum(1 for c in cands if c['cls'] == 'takedown')
        ringouts = sum(1 for c in cands if c['cls'] == 'ring_out')
        print(f"{shot_id}: {takedowns} takedowns, {ringouts} ring-outs")

# Save
dtype = [
    ('shot_id', 'U50'), ('frame_idx', 'i4'), ('side', 'U10'),
    ('cls', 'U20'), ('confidence', 'f4'), ('velocity', 'f4'), ('frames_outside', 'i4')
]

structured = np.array([
    (c['shot_id'], c['frame_idx'], c['side'], c['cls'], 
     c['confidence'], c.get('velocity', 0.0), c.get('frames_outside', 0))
    for c in all_candidates
], dtype=dtype)

out_path = Path("data/candidates/physics_events.npy")
np.save(out_path, structured)

print(f"\n{'='*60}")
print(f"SUMMARY (TIGHTENED)")
print(f"{'='*60}")
print(f"Total takedowns: {sum(structured['cls'] == 'takedown')}")
print(f"Total ring-outs: {sum(structured['cls'] == 'ring_out')}")
print(f"Saved to: {out_path}")
