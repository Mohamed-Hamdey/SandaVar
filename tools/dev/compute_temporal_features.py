"""S3.1: Temporal feature engineering (window-based).

Adds 8 temporal features computed over a 11-frame window (±5 frames):
1. wrist_vel_peak (max velocity in window)
2. wrist_vel_accel (max acceleration in window)
3. ankle_vel_peak
4. ankle_vel_accel
5. torso_rot_peak (max rotation velocity)
6. dist_to_opp_delta (change in distance over window)
7. arm_angle_variance (consistency of strike angle)
8. leg_angle_variance
"""
import numpy as np
from pathlib import Path
from collections import defaultdict

def compute_temporal_features(track_path: Path, candidates: np.ndarray):
    with np.load(track_path) as z:
        kpts = z['kpts']
        valid = z['valid']
        body_scale = z['body_scale']
    
    T = kpts.shape[0]
    feature_vectors = []
    
    LEFT_WRIST, RIGHT_WRIST = 9, 10
    LEFT_ELBOW, RIGHT_ELBOW = 7, 8
    LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
    LEFT_ANKLE, RIGHT_ANKLE = 15, 16
    LEFT_KNEE, RIGHT_KNEE = 13, 14
    LEFT_HIP, RIGHT_HIP = 11, 12
    
    WINDOW = 5
    
    for cand in candidates:
        t = int(cand['frame_idx'])
        side = str(cand['side'])
        strike_type = str(cand['strike_type'])
        side_idx = 0 if side == "red" else 1
        opp_idx = 1 - side_idx
        
        if not valid[t, side_idx]:
            continue
        
        scale = body_scale[t, side_idx]
        if scale < 10:
            continue
        
        t_start = max(0, t - WINDOW)
        t_end = min(T, t + WINDOW + 1)
        
        att_kpts = kpts[t_start:t_end, side_idx]
        opp_kpts = kpts[t_start:t_end, opp_idx]
        
        # Compute wrist/ankle velocities over window
        wrist_vels = []
        ankle_vels = []
        torso_rots = []
        dists = []
        arm_angles = []
        leg_angles = []
        
        for local_t in range(len(att_kpts)):
            # Wrist velocity
            if strike_type == "punch":
                wrist = att_kpts[local_t, LEFT_WRIST, :2]
                if local_t > 0:
                    wrist_prev = att_kpts[local_t - 1, LEFT_WRIST, :2]
                    vel = np.linalg.norm(wrist - wrist_prev) / scale
                    wrist_vels.append(vel)
            
            # Ankle velocity
            if strike_type == "kick":
                ankle = att_kpts[local_t, LEFT_ANKLE, :2]
                if local_t > 0:
                    ankle_prev = att_kpts[local_t - 1, LEFT_ANKLE, :2]
                    vel = np.linalg.norm(ankle - ankle_prev) / scale
                    ankle_vels.append(vel)
            
            # Torso rotation
            if local_t > 0:
                shoulder_l_curr = att_kpts[local_t, LEFT_SHOULDER, :2]
                shoulder_r_curr = att_kpts[local_t, RIGHT_SHOULDER, :2]
                shoulder_l_prev = att_kpts[local_t - 1, LEFT_SHOULDER, :2]
                shoulder_r_prev = att_kpts[local_t - 1, RIGHT_SHOULDER, :2]
                
                angle_curr = np.arctan2(shoulder_r_curr[1] - shoulder_l_curr[1], shoulder_r_curr[0] - shoulder_l_curr[0])
                angle_prev = np.arctan2(shoulder_r_prev[1] - shoulder_l_prev[1], shoulder_r_prev[0] - shoulder_l_prev[0])
                torso_rots.append(abs(angle_curr - angle_prev))
            
            # Distance to opponent
            att_center = att_kpts[local_t, :, :2].mean(axis=0)
            opp_center = opp_kpts[local_t, :, :2].mean(axis=0) if valid[t_start + local_t, opp_idx] else att_center
            dists.append(np.linalg.norm(att_center - opp_center) / scale)
            
            # Arm/leg angle
            torso_top = (att_kpts[local_t, LEFT_SHOULDER, :2] + att_kpts[local_t, RIGHT_SHOULDER, :2]) / 2
            torso_bottom = (att_kpts[local_t, LEFT_HIP, :2] + att_kpts[local_t, RIGHT_HIP, :2]) / 2
            torso_dir = torso_top - torso_bottom
            
            if strike_type == "punch":
                shoulder = att_kpts[local_t, LEFT_SHOULDER, :2]
                wrist = att_kpts[local_t, LEFT_WRIST, :2]
                strike_dir = wrist - shoulder
                angle = np.arctan2(
                    torso_dir[0] * strike_dir[1] - torso_dir[1] * strike_dir[0],
                    torso_dir[0] * strike_dir[0] + torso_dir[1] * strike_dir[1]
                )
                arm_angles.append(angle)
            else:
                hip = att_kpts[local_t, LEFT_HIP, :2]
                ankle = att_kpts[local_t, LEFT_ANKLE, :2]
                strike_dir = ankle - hip
                angle = np.arctan2(
                    torso_dir[0] * strike_dir[1] - torso_dir[1] * strike_dir[0],
                    torso_dir[0] * strike_dir[0] + torso_dir[1] * strike_dir[1]
                )
                leg_angles.append(angle)
        
        # Compute temporal features
        wrist_vel_peak = max(wrist_vels) if wrist_vels else 0
        wrist_vel_accel = max(np.diff(wrist_vels)) if len(wrist_vels) > 1 else 0
        
        ankle_vel_peak = max(ankle_vels) if ankle_vels else 0
        ankle_vel_accel = max(np.diff(ankle_vels)) if len(ankle_vels) > 1 else 0
        
        torso_rot_peak = max(torso_rots) if torso_rots else 0
        
        dist_delta = dists[-1] - dists[0] if len(dists) > 1 else 0
        
        arm_angle_var = np.var(arm_angles) if arm_angles else 0
        leg_angle_var = np.var(leg_angles) if leg_angles else 0
        
        temporal_features = np.array([
            wrist_vel_peak, wrist_vel_accel,
            ankle_vel_peak, ankle_vel_accel,
            torso_rot_peak, dist_delta,
            arm_angle_var, leg_angle_var
        ], dtype=np.float32)
        
        feature_vectors.append((cand['shot_id'], cand['frame_idx'], side, strike_type, temporal_features))
    
    return feature_vectors

def main():
    tracks_dir = Path("data/tracks")
    cand_path = Path("data/candidates/physics_candidates.npy")
    out_dir = Path("data/features")
    
    candidates = np.load(cand_path)
    print(f"Loaded {len(candidates)} candidates")
    
    cands_by_shot = defaultdict(list)
    for cand in candidates:
        cands_by_shot[str(cand['shot_id'])].append(cand)
    
    all_features = []
    
    for shot_id, cands in cands_by_shot.items():
        track_path = tracks_dir / f"{shot_id}.npz"
        if not track_path.exists():
            continue
        
        cands_arr = np.array(cands, dtype=candidates.dtype)
        features = compute_temporal_features(track_path, cands_arr)
        all_features.extend(features)
        print(f"{shot_id}: {len(features)} temporal feature vectors")
    
    dtype = [
        ('shot_id', 'U50'), ('frame_idx', 'i4'), ('side', 'U10'),
        ('strike_type', 'U10'), ('features', 'f4', (8,))
    ]
    
    structured = np.array(all_features, dtype=dtype)
    out_path = out_dir / "temporal_features.npy"
    np.save(out_path, structured)
    
    print(f"\nTotal: {len(all_features)} temporal feature vectors saved to {out_path}")

if __name__ == "__main__":
    main()
