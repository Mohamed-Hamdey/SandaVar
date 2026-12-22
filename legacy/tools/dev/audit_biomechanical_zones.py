"""S5.2: Audit biomechanical zone patterns in legacy labels (fixed)."""
import numpy as np
import json
from pathlib import Path

# Load legacy labels
with open("data/candidates.json") as f:
    legacy = json.load(f)

# COCO keypoint indices
NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_WRIST, RIGHT_WRIST = 9, 10

def get_opponent_landmarks(kpts, side_idx):
    """Get opponent's head, shoulder, hip y-coordinates."""
    opp_idx = 1 - side_idx
    
    # Head (nose)
    head_y = kpts[:, opp_idx, NOSE, 1].mean()
    
    # Shoulders (average of left and right)
    shoulder_y = (kpts[:, opp_idx, LEFT_SHOULDER, 1].mean() + 
                  kpts[:, opp_idx, RIGHT_SHOULDER, 1].mean()) / 2
    
    # Hips (average of left and right)
    hip_y = (kpts[:, opp_idx, LEFT_HIP, 1].mean() + 
             kpts[:, opp_idx, RIGHT_HIP, 1].mean()) / 2
    
    return head_y, shoulder_y, hip_y

def predict_zone_heuristic(strike_y, head_y, shoulder_y, hip_y):
    """Predict zone based on strike limb position relative to opponent."""
    if strike_y < head_y:
        return "head"
    elif strike_y < hip_y:
        return "torso"
    else:
        return "thigh"

# Analyze each legacy label
print(f"{'='*60}")
print("BIOMECHANICAL ZONE PATTERN ANALYSIS")
print(f"{'='*60}\n")

correct = 0
total = 0
zone_predictions = []

for label in legacy[:20]:  # Analyze first 20 labels
    shot_id = label['shot_id']
    t_contact = label['t_contact']
    side = label['side']
    limb = label['limb']
    true_zone = label['zone']
    
    # Load track
    track_path = Path("data/tracks") / f"{shot_id}.npz"
    if not track_path.exists():
        continue
    
    with np.load(track_path) as z:
        kpts = z['kpts']
        valid = z['valid']
        fps = float(z['fps'])
    
    # Get frame index
    frame_idx = int(t_contact * fps)
    if frame_idx >= kpts.shape[0]:
        continue
    
    side_idx = 0 if side == "red" else 1
    
    if not valid[frame_idx, side_idx]:
        continue
    
    # Get strike limb position
    if limb == "l_wrist":
        strike_y = kpts[frame_idx, side_idx, LEFT_WRIST, 1]
    elif limb == "r_wrist":
        strike_y = kpts[frame_idx, side_idx, RIGHT_WRIST, 1]
    else:
        continue
    
    # Get opponent landmarks
    head_y, shoulder_y, hip_y = get_opponent_landmarks(kpts[frame_idx:frame_idx+1], side_idx)
    
    # Predict zone
    pred_zone = predict_zone_heuristic(strike_y, head_y, shoulder_y, hip_y)
    
    # Check if correct
    is_correct = pred_zone == true_zone
    correct += int(is_correct)
    total += 1
    
    zone_predictions.append({
        'shot_id': shot_id,
        't': t_contact,
        'side': side,
        'limb': limb,
        'true_zone': true_zone,
        'pred_zone': pred_zone,
        'correct': is_correct,
        'strike_y': strike_y,
        'head_y': head_y,
        'shoulder_y': shoulder_y,
        'hip_y': hip_y
    })
    
    status = "✓" if is_correct else "✗"
    print(f"{status} {shot_id} t={t_contact:.2f}s {side} {limb}")
    print(f"    True: {true_zone:6} | Pred: {pred_zone:6} | strike_y={strike_y:.0f} head={head_y:.0f} shoulder={shoulder_y:.0f} hip={hip_y:.0f}")

print(f"\n{'='*60}")
print(f"HEURISTIC ACCURACY (first 20 labels)")
print(f"{'='*60}")
print(f"Correct: {correct}/{total} ({100*correct/total:.1f}%)")

# Analyze zone distribution in predictions
from collections import Counter
pred_zones = Counter(p['pred_zone'] for p in zone_predictions)
true_zones = Counter(p['true_zone'] for p in zone_predictions)

print(f"\nPredicted zone distribution:")
for zone, count in pred_zones.most_common():
    print(f"  {zone}: {count}")

print(f"\nTrue zone distribution:")
for zone, count in true_zones.most_common():
    print(f"  {zone}: {count}")
