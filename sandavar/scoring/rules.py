"""IWUF Sanda scoring rules engine."""
import numpy as np
from typing import Dict, List, Optional
from enum import Enum
from dataclasses import dataclass, field
from sandavar.scoring.strike_detector import StrikeType


class ScoreType(Enum):
    PUNCH_BODY = ("punch_body", 1)
    PUNCH_HEAD = ("punch_head", 1)
    KICK_BODY = ("kick_body", 2)
    KICK_HEAD = ("kick_head", 2)
    THROW = ("throw", 2)
    KNOCKDOWN = ("knockdown", 2)
    NONE = ("none", 0)

    def __init__(self, label: str, points: int):
        self.label = label
        self.points = points


@dataclass
class ScoreEvent:
    timestamp_frame: int
    fighter: str
    score_type: ScoreType
    confidence: float
    details: Dict = field(default_factory=dict)


class SandaScorer:
    """Applies IWUF adult Sanda scoring rules to detected strikes."""

    def __init__(self, head_height_m: float = 1.65, dt: float = 1/30):
        self.head_height_m = head_height_m
        self.dt = dt
        self.score_log: List[ScoreEvent] = []
        self.red_score = 0
        self.blue_score = 0
        
        # Cooldown tracking per fighter
        self.cooldown_frames = 15  # ~0.5s at 30fps
        self.last_score_frame: Dict[str, int] = {"red": -999, "blue": -999}

    def _estimate_strike_height_m(self, attacker_kpts: np.ndarray, 
                                tip_idx: int, H: np.ndarray,
                                frame_idx: int = -1, fighter_id: str = "") -> float:
        """Estimate strike height using pixel-space body proportions + local scale."""
        if attacker_kpts[tip_idx, 2] < 0.3:
            return 0.0
        
        # Get ankle Y-pixel reference (ground line in image space)
        left_ankle = attacker_kpts[15] if len(attacker_kpts) > 15 else None
        right_ankle = attacker_kpts[16] if len(attacker_kpts) > 16 else None
        
        ankle_ys_px = []
        for ankle in [left_ankle, right_ankle]:
            if ankle is not None and ankle[2] > 0.3:
                ankle_ys_px.append(ankle[1])
        
        if not ankle_ys_px:
            if frame_idx >= 0:
                print(f"  ⚠️ Frame {frame_idx} {fighter_id}: No valid ankles")
            return 0.0
        
        mean_ankle_y_px = np.mean(ankle_ys_px)
        
        # Find top landmark in PIXEL SPACE (not world space!)
        top_y_px = None
        ref_height_m = 1.65
        method = "none"
        
        # Level 1: Nose
        nose = attacker_kpts[0] if len(attacker_kpts) > 0 else None
        if nose is not None and nose[2] >= 0.3:
            top_y_px = nose[1]
            ref_height_m = 1.65
            method = "nose"
        else:
            # Level 2: Shoulders
            l_sh = attacker_kpts[5] if len(attacker_kpts) > 5 else None
            r_sh = attacker_kpts[6] if len(attacker_kpts) > 6 else None
            candidates = []
            if l_sh is not None and l_sh[2] >= 0.3:
                candidates.append(l_sh[1])
            if r_sh is not None and r_sh[2] >= 0.3:
                candidates.append(r_sh[1])
            
            if candidates:
                top_y_px = min(candidates)  # Smallest Y = highest in image
                ref_height_m = 1.35
                method = "shoulder"
            else:
                # Level 3: Wrist fallback for punching strikes
                if tip_idx in [9, 10]:
                    wrist = attacker_kpts[tip_idx]
                    if wrist[2] >= 0.3:
                        # When punching upward, wrist Y ≈ head level
                        # Use fixed proportion: wrist-to-ankle ≈ 0.7 × full height
                        tip_ground_px = abs(wrist[1] - mean_ankle_y_px)
                        h = (tip_ground_px / 0.7) * self._get_local_scale_at_y(H, mean_ankle_y_px)
                        h = max(0.0, min(h, 2.2))
                        return h
                
                return 0.0
        
        if top_y_px is None:
            return 0.0
        
        # Compute height in PIXELS first
        tip_y_px = attacker_kpts[tip_idx, 1]
        tip_ground_px = abs(tip_y_px - mean_ankle_y_px)
        body_height_px = abs(top_y_px - mean_ankle_y_px)
        
        if body_height_px < 20:  # Sanity: fighter must be at least 20px tall
            return 0.0
        
        # Convert to meters using LOCAL SCALE at fighter's Y position
        m_per_px = self._get_local_scale_at_y(H, mean_ankle_y_px)
        height_m = (tip_ground_px / body_height_px) * ref_height_m
        
        h = max(0.0, min(height_m, 2.2))
        if frame_idx >= 0 and h > 0:
            print(f"  📏 Frame {frame_idx} {fighter_id}: {method} h={h:.2f}m (body_px={body_height_px:.0f}, tip_ground_px={tip_ground_px:.0f})")
        return h

    def _get_local_scale_at_y(self, H: np.ndarray, y_px: float) -> float:
        """Get meters-per-pixel at a specific Y position."""
        pt_a = np.array([0.0, y_px, 1.0])
        pt_b = np.array([100.0, y_px, 1.0])
        wa = H @ pt_a; wa /= wa[2]
        wb = H @ pt_b; wb /= wb[2]
        world_dist = abs(wb[0] - wa[0])
        return world_dist / 100.0 if world_dist > 1e-6 else 1.0

    def classify_strike(self, strike: Dict, attacker_kpts: np.ndarray,
                       defender_kpts: np.ndarray, H: np.ndarray,
                       frame_idx: int, fighter_id: str) -> Optional[ScoreEvent]:
        """Classify a detected strike according to IWUF rules."""
        if strike["strike_type"] == StrikeType.NONE:
            return None

        # ENFORCE COOLDOWN
        frames_since_last = frame_idx - self.last_score_frame[fighter_id]
        if frames_since_last < self.cooldown_frames:
            return None

        tip_idx = {"left_arm": 9, "right_arm": 10, 
                   "left_leg": 15, "right_leg": 16}[strike["limb"]]

        strike_height = self._estimate_strike_height_m(
            attacker_kpts, tip_idx, H, 
            frame_idx=frame_idx, fighter_id=fighter_id
        )
        # ADJUSTED HEAD THRESHOLD: 1.30m captures face/neck/headgear zone
        is_head = strike_height >= 1.30
        is_body = not is_head and strike_height > 0.3

        if not (is_head or is_body):
            print(f"  ⏭️ Frame {frame_idx}: {fighter_id} strike REJECTED (height={strike_height:.2f}m)")
            return None

        stype = strike["strike_type"]
        if stype == StrikeType.PUNCH:
            score_type = ScoreType.PUNCH_HEAD if is_head else ScoreType.PUNCH_BODY
        elif stype == StrikeType.KICK:
            score_type = ScoreType.KICK_HEAD if is_head else ScoreType.KICK_BODY
        else:
            return None

        min_vel = {"punch": 2.0, "kick": 3.0}[stype.value]
        if strike["velocity_ms"] < min_vel:
            print(f"  ⏭️ Frame {frame_idx}: {fighter_id} strike REJECTED (vel={strike['velocity_ms']}m/s < {min_vel})")
            return None

        event = ScoreEvent(
            timestamp_frame=frame_idx,
            fighter=fighter_id,
            score_type=score_type,
            confidence=strike["confidence"],
            details={
                "velocity_ms": strike["velocity_ms"],
                "height_m": round(strike_height, 2),
                "extension": strike["extension_ratio"],
                "target_dist_m": strike["target_distance_m"]
            }
        )

        if fighter_id == "red":
            self.red_score += score_type.points
        else:
            self.blue_score += score_type.points

        self.score_log.append(event)
        self.last_score_frame[fighter_id] = frame_idx  # UPDATE COOLDOWN TIMER
        return event

    def get_scoreboard(self) -> Dict:
        return {
            "red": self.red_score,
            "blue": self.blue_score,
            "total_events": len(self.score_log)
        }