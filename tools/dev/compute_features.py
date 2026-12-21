"""Feature engineering for strike candidates (S2.2) - Fixed version."""
import numpy as np
from pathlib import Path

def compute_features(track_path: Path, candidates: np.ndarray):
    """Compute 12 kinematic features for each candidate."""
    with np.load(track_path) as z:
        kpts = z['kpts']  # (T, 2, 17, 3)
        valid = z['valid']  # (T, 2)
        body_scale = z['body_scale']  # (T, 2)
    
    T = kpts.shape[0]
    feature_vectors = []
    
    # COCO keypoint indices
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
        
        local_t = t - t_start
        
        # 1. Wrist extension ratio
        if strike_type == "punch":
            shoulder = att_kpts[local_t, LEFT_SHOULDER, :2]
            elbow = att_kpts[local_t, LEFT_ELBOW, :2]
            wrist = att_kpts[local_t, LEFT_WRIST, :2]
        else:
            shoulder = att_kpts[local_t, RIGHT_SHOULDER, :2]
            elbow = att_kpts[local_t, RIGHT_ELBOW, :2]
            wrist = att_kpts[local_t, RIGHT_WRIST, :2]
        
        upper_arm = np.linalg.norm(elbow - shoulder)
        forearm = np.linalg.norm(wrist - elbow)
        total_arm = np.linalg.norm(wrist - shoulder)
        wrist_ext = total_arm / (upper_arm + forearm) if (upper_arm + forearm) > 0 else 0
        
        # 2. Elbow extension ratio
        elbow_ext = forearm / upper_arm if upper_arm > 0 else 0
        
        # 3. Ankle extension ratio
        if strike_type == "kick":
            hip = att_kpts[local_t, LEFT_HIP, :2]
            knee = att_kpts[local_t, LEFT_KNEE, :2]
            ankle = att_kpts[local_t, LEFT_ANKLE, :2]
        else:
            hip = att_kpts[local_t, RIGHT_HIP, :2]
            knee = att_kpts[local_t, RIGHT_KNEE, :2]
            ankle = att_kpts[local_t, RIGHT_ANKLE, :2]
        
        thigh = np.linalg.norm(knee - hip)
        shin = np.linalg.norm(ankle - knee)
        total_leg = np.linalg.norm(ankle - hip)
        ankle_ext = total_leg / (thigh + shin) if (thigh + shin) > 0 else 0
        
        # 4. Knee extension ratio
        knee_ext = shin / thigh if thigh > 0 else 0
        
        # 5. Torso rotation velocity
        if local_t > 0 and local_t < len(att_kpts) - 1:
            shoulder_l_curr = att_kpts[local_t, LEFT_SHOULDER, :2]
            shoulder_r_curr = att_kpts[local_t, RIGHT_SHOULDER, :2]
            shoulder_l_prev = att_kpts[local_t - 1, LEFT_SHOULDER, :2]
            shoulder_r_prev = att_kpts[local_t - 1, RIGHT_SHOULDER, :2]
            
            angle_curr = np.arctan2(shoulder_r_curr[1] - shoulder_l_curr[1], shoulder_r_curr[0] - shoulder_l_curr[0])
            angle_prev = np.arctan2(shoulder_r_prev[1] - shoulder_l_prev[1], shoulder_r_prev[0] - shoulder_l_prev[0])
            torso_rot_vel = abs(angle_curr - angle_prev)
        else:
            torso_rot_vel = 0
        
        # 6. Hip rotation velocity
        if local_t > 0 and local_t < len(att_kpts) - 1:
            hip_l_curr = att_kpts[local_t, LEFT_HIP, :2]
            hip_r_curr = att_kpts[local_t, RIGHT_HIP, :2]
            hip_l_prev = att_kpts[local_t - 1, LEFT_HIP, :2]
            hip_r_prev = att_kpts[local_t - 1, RIGHT_HIP, :2]
            
            angle_curr = np.arctan2(hip_r_curr[1] - hip_l_curr[1], hip_r_curr[0] - hip_l_curr[0])
            angle_prev = np.arctan2(hip_r_prev[1] - hip_l_prev[1], hip_r_prev[0] - hip_l_prev[0])
            hip_rot_vel = abs(angle_curr - angle_prev)
        else:
            hip_rot_vel = 0
        
        # 7. Distance to opponent
        att_center = att_kpts[local_t, :, :2].mean(axis=0)
        opp_center = opp_kpts[local_t, :, :2].mean(axis=0) if valid[t, opp_idx] else att_center
        dist_to_opp = np.linalg.norm(att_center - opp_center) / scale
        
        # 8. Body lean angle
        torso_top = (att_kpts[local_t, LEFT_SHOULDER, :2] + att_kpts[local_t, RIGHT_SHOULDER, :2]) / 2
        torso_bottom = (att_kpts[local_t, LEFT_HIP, :2] + att_kpts[local_t, RIGHT_HIP, :2]) / 2
        lean_angle = np.arctan2(torso_top[0] - torso_bottom[0], torso_bottom[1] - torso_top[1])
        
        # 9. Vertical velocity
        if local_t > 0:
            com_curr = att_kpts[local_t, :, :2].mean(axis=0)
            com_prev = att_kpts[local_t - 1, :, :2].mean(axis=0)
            vert_vel = abs(com_curr[1] - com_prev[1]) / scale
        else:
            vert_vel = 0
        
        # 10. Horizontal velocity
        if local_t > 0:
            horiz_vel = abs(com_curr[0] - com_prev[0]) / scale
        else:
            horiz_vel = 0
        
        # 11. Strike arm angle
        if strike_type == "punch":
            torso_dir = torso_top - torso_bottom
            strike_dir = wrist - shoulder
            arm_angle = np.arctan2(
                torso_dir[0] * strike_dir[1] - torso_dir[1] * strike_dir[0],
                torso_dir[0] * strike_dir[0] + torso_dir[1] * strike_dir[1]
            )
        else:
            arm_angle = 0
        
        # 12. Strike leg angle
        if strike_type == "kick":
            torso_dir = torso_top - torso_bottom
            strike_dir = ankle - hip
            leg_angle = np.arctan2(
                torso_dir[0] * strike_dir[1] - torso_dir[1] * strike_dir[0],
                torso_dir[0] * strike_dir[0] + torso_dir[1] * strike_dir[1]
            )
        else:
            leg_angle = 0
        
        features = np.array([
            wrist_ext, elbow_ext, ankle_ext, knee_ext,
            torso_rot_vel, hip_rot_vel, dist_to_opp, lean_angle,
            vert_vel, horiz_vel, arm_angle, leg_angle
        ], dtype=np.float32)
        
        feature_vectors.append((cand['shot_id'], cand['frame_idx'], side, strike_type, features))
    
    return feature_vectors

def main():
    tracks_dir = Path("data/tracks")
    cand_path = Path("data/candidates/physics_candidates.npy")
    out_dir = Path("data/features")
    out_dir.mkdir(exist_ok=True)
    
    # Load structured array
    candidates = np.load(cand_path)
    print(f"Loaded {len(candidates)} candidates")
    
    # Group by shot_id
    from collections import defaultdict
    cands_by_shot = defaultdict(list)
    for cand in candidates:
        cands_by_shot[str(cand['shot_id'])].append(cand)
    
    all_features = []
    
    for shot_id, cands in cands_by_shot.items():
        track_path = tracks_dir / f"{shot_id}.npz"
        if not track_path.exists():
            print(f"SKIP {shot_id}: no track file")
            continue
        
        cands_arr = np.array(cands, dtype=candidates.dtype)
        features = compute_features(track_path, cands_arr)
        all_features.extend(features)
        print(f"{shot_id}: {len(features)} feature vectors")
    
    # Save as structured array
    dtype = [
        ('shot_id', 'U50'),
        ('frame_idx', 'i4'),
        ('side', 'U10'),
        ('strike_type', 'U10'),
        ('features', 'f4', (12,))
    ]
    
    structured = np.array(all_features, dtype=dtype)
    out_path = out_dir / "strike_features.npy"
    np.save(out_path, structured)
    
    print(f"\nTotal: {len(all_features)} feature vectors saved to {out_path}")

if __name__ == "__main__":
    main()
