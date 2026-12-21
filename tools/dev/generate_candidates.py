"""S2.1 fix: confidence formula that doesn't saturate at 1.0."""
import numpy as np
from pathlib import Path

def detect_strikes(track_path: Path):
    with np.load(track_path) as z:
        kpts = z['kpts']
        valid = z['valid']
        body_scale = z['body_scale']
    
    T = kpts.shape[0]
    candidates = []
    
    LEFT_WRIST, RIGHT_WRIST = 9, 10
    LEFT_ANKLE, RIGHT_ANKLE = 15, 16
    LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
    
    # Raised thresholds (reduce false positives) + higher ceilings (prevent saturation)
    PUNCH_VEL_THRESH = 1.2
    KICK_VEL_THRESH = 1.5
    TORSO_ROT_THRESH = 0.4
    PUNCH_VEL_CEIL = 3.0   # velocity at which conf = 1.0
    KICK_VEL_CEIL = 4.0
    TORSO_ROT_CEIL = 1.0
    
    for t in range(2, T - 2):
        for side_idx, side in enumerate(["red", "blue"]):
            if not valid[t, side_idx]:
                continue
            
            scale = body_scale[t, side_idx]
            if scale < 10:
                continue
            
            # Wrist velocity
            wrist_l = kpts[t, side_idx, LEFT_WRIST, :2]
            wrist_r = kpts[t, side_idx, RIGHT_WRIST, :2]
            wrist_l_prev = kpts[t-2, side_idx, LEFT_WRIST, :2]
            wrist_r_prev = kpts[t-2, side_idx, RIGHT_WRIST, :2]
            
            vel_wrist_l = np.linalg.norm(wrist_l - wrist_l_prev) / scale
            vel_wrist_r = np.linalg.norm(wrist_r - wrist_r_prev) / scale
            max_wrist_vel = max(vel_wrist_l, vel_wrist_r)
            
            # Ankle velocity
            ankle_l = kpts[t, side_idx, LEFT_ANKLE, :2]
            ankle_r = kpts[t, side_idx, RIGHT_ANKLE, :2]
            ankle_l_prev = kpts[t-2, side_idx, LEFT_ANKLE, :2]
            ankle_r_prev = kpts[t-2, side_idx, RIGHT_ANKLE, :2]
            
            vel_ankle_l = np.linalg.norm(ankle_l - ankle_l_prev) / scale
            vel_ankle_r = np.linalg.norm(ankle_r - ankle_r_prev) / scale
            max_ankle_vel = max(vel_ankle_l, vel_ankle_r)
            
            # Torso rotation
            shoulder_l = kpts[t, side_idx, LEFT_SHOULDER, :2]
            shoulder_r = kpts[t, side_idx, RIGHT_SHOULDER, :2]
            shoulder_l_prev = kpts[t-2, side_idx, LEFT_SHOULDER, :2]
            shoulder_r_prev = kpts[t-2, side_idx, RIGHT_SHOULDER, :2]
            
            angle_curr = np.arctan2(shoulder_r[1] - shoulder_l[1], shoulder_r[0] - shoulder_l[0])
            angle_prev = np.arctan2(shoulder_r_prev[1] - shoulder_l_prev[1], shoulder_r_prev[0] - shoulder_l_prev[0])
            torso_rot = abs(angle_curr - angle_prev)
            
            # Punch candidate (soft confidence: vel/ceil, not vel/thresh)
            if max_wrist_vel > PUNCH_VEL_THRESH and torso_rot > TORSO_ROT_THRESH:
                vel_score = min(1.0, max_wrist_vel / PUNCH_VEL_CEIL)
                rot_score = min(1.0, torso_rot / TORSO_ROT_CEIL)
                conf = 0.5 * vel_score + 0.5 * rot_score
                candidates.append((track_path.stem, t, side, "punch", conf, max_wrist_vel, torso_rot))
            
            # Kick candidate
            if max_ankle_vel > KICK_VEL_THRESH and torso_rot > TORSO_ROT_THRESH:
                vel_score = min(1.0, max_ankle_vel / KICK_VEL_CEIL)
                rot_score = min(1.0, torso_rot / TORSO_ROT_CEIL)
                conf = 0.5 * vel_score + 0.5 * rot_score
                candidates.append((track_path.stem, t, side, "kick", conf, max_ankle_vel, torso_rot))
    
    return candidates

def main():
    tracks_dir = Path("data/tracks")
    out_dir = Path("data/candidates")
    out_dir.mkdir(exist_ok=True)
    
    all_candidates = []
    for track_path in sorted(tracks_dir.glob("*.npz")):
        candidates = detect_strikes(track_path)
        all_candidates.extend(candidates)
        print(f"{track_path.stem}: {len(candidates)} candidates")
    
    dtype = [
        ('shot_id', 'U50'), ('frame_idx', 'i4'), ('side', 'U10'),
        ('strike_type', 'U10'), ('confidence', 'f4'),
        ('limb_velocity', 'f4'), ('torso_rotation', 'f4')
    ]
    
    structured = np.array(all_candidates, dtype=dtype)
    out_path = out_dir / "physics_candidates.npy"
    np.save(out_path, structured)
    
    confs = structured['confidence']
    print(f"\nTotal: {len(all_candidates)} candidates")
    print(f"Confidence: min={confs.min():.3f} p25={np.percentile(confs,25):.3f} "
          f"p50={np.percentile(confs,50):.3f} p75={np.percentile(confs,75):.3f} max={confs.max():.3f}")

if __name__ == "__main__":
    main()
