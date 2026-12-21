"""Geometry-based strike detection for Sanda."""
import numpy as np
from typing import Dict, Optional
from enum import Enum

# COCO keypoint indices
LEFT_WRIST = 9; RIGHT_WRIST = 10
LEFT_ANKLE = 15; RIGHT_ANKLE = 16


class StrikeType(Enum):
    PUNCH = "punch"
    KICK = "kick"
    NONE = "none"


class StrikeDetector:
    def __init__(self, homography: np.ndarray, 
                 punch_speed_threshold: float = 2.5,
                 kick_speed_threshold: float = 4.0,
                 min_extension_ratio: float = 0.65,
                 target_distance_threshold: float = 0.8,
                 dt: float = 1/30):
        self.H = homography
        self.punch_speed_thresh = punch_speed_threshold
        self.kick_speed_thresh = kick_speed_threshold
        self.min_ext_ratio = min_extension_ratio
        self.target_dist_thresh = target_distance_threshold
        self.dt = dt
        
        # Store PREVIOUS FRAME'S smoothed keypoints per fighter
        self.prev_kpts: Dict[str, Optional[np.ndarray]] = {"red": None, "blue": None}
        self.cooldown: Dict[str, int] = {"red": 0, "blue": 0}
        self.cooldown_frames = 10
    
    def _get_local_scale(self, y_px: float) -> float:
        """Get meters-per-pixel at a specific Y position using homography."""
        pt_a = np.array([0.0, y_px, 1.0])
        pt_b = np.array([100.0, y_px, 1.0])
        
        wa = self.H @ pt_a; wa /= wa[2]
        wb = self.H @ pt_b; wb /= wb[2]
        
        world_dist = abs(wb[0] - wa[0])
        if world_dist < 1e-6:
            return 1.0
        return world_dist / 100.0
    
    def _limb_tip_velocity_ms(self, curr_kpts: np.ndarray, prev_kpts: np.ndarray, 
                              tip_idx: int, y_px: float) -> float:
        """Compute limb tip velocity in m/s with correct local scaling."""
        if prev_kpts is None or curr_kpts[tip_idx,2] < 0.3 or prev_kpts[tip_idx,2] < 0.3:
            return 0.0
            
        px_disp = np.linalg.norm(curr_kpts[tip_idx,:2] - prev_kpts[tip_idx,:2])
        m_per_px = self._get_local_scale(y_px)
        return (px_disp * m_per_px) / self.dt
    
    def _limb_extension_ratio(self, kpts: np.ndarray, limb_type: str) -> float:
        """0=fully bent, 1=fully straight."""
        if limb_type == "arm":
            indices = [(5,7,9), (6,8,10)]
        else:
            indices = [(11,13,15), (12,14,16)]
        
        best_ratio = 0.0
        for s, e, w in indices:
            if any(kpts[i,2] < 0.3 for i in [s,e,w]):
                continue
            upper = np.linalg.norm(kpts[e,:2] - kpts[s,:2])
            lower = np.linalg.norm(kpts[w,:2] - kpts[e,:2])
            full = np.linalg.norm(kpts[w,:2] - kpts[s,:2])
            if upper + lower > 0:
                best_ratio = max(best_ratio, full / (upper + lower))
        return best_ratio
    
    def _distance_to_opponent_torso_m(self, attacker_kpts: np.ndarray, 
                                      defender_kpts: np.ndarray, y_px: float) -> float:
        """Distance from attacker's limb tips to defender's torso center IN METERS."""
        torso_px = (defender_kpts[5,:2] + defender_kpts[6,:2] + 
                    defender_kpts[11,:2] + defender_kpts[12,:2]) / 4.0
        
        m_per_px = self._get_local_scale(y_px)
        min_dist_px = float('inf')
        
        for tip_idx in [LEFT_WRIST, RIGHT_WRIST, LEFT_ANKLE, RIGHT_ANKLE]:
            if attacker_kpts[tip_idx,2] > 0.3:
                d = np.linalg.norm(attacker_kpts[tip_idx,:2] - torso_px)
                min_dist_px = min(min_dist_px, d)
        
        return (min_dist_px * m_per_px) if min_dist_px != float('inf') else 999.0
    
    def detect(self, red_kpts: np.ndarray, blue_kpts: np.ndarray, 
               fighter_id: str) -> Dict:
        """Detect strikes. MUST be called every frame with CURRENT smoothed keypoints."""
        attacker = red_kpts if fighter_id == "red" else blue_kpts
        defender = blue_kpts if fighter_id == "red" else red_kpts
        prev_attacker = self.prev_kpts[fighter_id]
        
        # Cooldown: still update state to maintain velocity tracking
        if self.cooldown[fighter_id] > 0:
            self.cooldown[fighter_id] -= 1
            self.prev_kpts[fighter_id] = attacker.copy()
            return {"strike_type": StrikeType.NONE}
        
        result = {"strike_type": StrikeType.NONE}
        y_ref = float(np.mean(attacker[:,1][attacker[:,2] > 0.3])) if np.any(attacker[:,2] > 0.3) else 0.0
        
        limbs = [
            ("left_arm", LEFT_WRIST, "punch"),
            ("right_arm", RIGHT_WRIST, "punch"),
            ("left_leg", LEFT_ANKLE, "kick"),
            ("right_leg", RIGHT_ANKLE, "kick"),
        ]
        
        best_strike = None
        best_score = 0.0
        
        for limb_name, tip_idx, stype in limbs:
            ext = self._limb_extension_ratio(attacker, "arm" if "arm" in limb_name else "leg")
# In sandavar/scoring/strike_detector.py, inside the limbs loop:
            vel = self._limb_tip_velocity_ms(attacker, prev_attacker, tip_idx, y_ref)

            # CLAMP VELOCITY TO PHYSICALLY REALISTIC LIMITS
            MAX_PUNCH_MS = 25.0
            MAX_KICK_MS = 30.0
            if stype == "punch" and vel > MAX_PUNCH_MS:
                continue
            if stype == "kick" and vel > MAX_KICK_MS:
                continue

            dist = self._distance_to_opponent_torso_m(attacker, defender, y_ref)
# ... rest of scoring logic unchanged
            
            thresh = self.punch_speed_thresh if stype == "punch" else self.kick_speed_thresh
            
            speed_s = min(vel / thresh, 1.0)
            ext_s = min(ext / self.min_ext_ratio, 1.0)
            prox_s = max(0, 1.0 - dist / self.target_dist_thresh)
            combined = speed_s * 0.5 + ext_s * 0.3 + prox_s * 0.2
            
            # Kick-specific validation: reject bent-leg detections
            # In StrikeDetector.detect(), right after computing vel:

                
            if combined > best_score and vel > thresh * 0.8 and ext > self.min_ext_ratio * 0.7:
                best_score = combined
                best_strike = {
                    "strike_type": StrikeType(stype),
                    "limb": limb_name,
                    "confidence": round(combined, 3),
                    "velocity_ms": round(vel, 2),
                    "extension_ratio": round(ext, 3),
                    "target_distance_m": round(dist, 2)
                }
        
        # UPDATE STATE AFTER DETECTION
        self.prev_kpts[fighter_id] = attacker.copy()
        
        if best_strike and best_score > 0.6:
            self.cooldown[fighter_id] = self.cooldown_frames
            return best_strike

        return {"strike_type": StrikeType.NONE}