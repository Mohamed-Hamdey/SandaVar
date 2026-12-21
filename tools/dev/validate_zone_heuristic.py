"""S5.3: Validate biomechanical zone heuristic on all 175 legacy labels."""
import numpy as np
import json
from pathlib import Path
from collections import Counter

# Load legacy labels
with open("data/candidates.json") as f:
    legacy = json.load(f)

# COCO keypoint indices
NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_WRIST, RIGHT_WRIST = 9, 10

def predict_zone_heuristic(strike_y, head_y, hip_y):
    """Predict zone based on strike limb position relative to opponent."""
    if strike_y < head_y:
        return "head"
    elif strike_y < hip_y:
        return "torso"
    else:
        return "thigh"

# Analyze all legacy labels
correct = 0
total = 0
errors = []
zone_confusion = Counter()

for label in legacy:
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
    opp_idx = 1 - side_idx
    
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
    head_y = kpts[frame_idx, opp_idx, NOSE, 1]
    hip_y = (kpts[frame_idx, opp_idx, LEFT_HIP, 1] + 
             kpts[frame_idx, opp_idx, RIGHT_HIP, 1]) / 2
    
    # Predict zone
    pred_zone = predict_zone_heuristic(strike_y, head_y, hip_y)
    
    # Check if correct
    is_correct = pred_zone == true_zone
    correct += int(is_correct)
    total += 1
    
    if not is_correct:
        errors.append({
            'shot_id': shot_id,
            't': t_contact,
            'true_zone': true_zone,
            'pred_zone': pred_zone,
            'strike_y': strike_y,
            'head_y': head_y,
            'hip_y': hip_y
        })
        zone_confusion[(true_zone, pred_zone)] += 1

print(f"{'='*60}")
print(f"HEURISTIC ACCURACY (all {len(legacy)} labels)")
print(f"{'='*60}")
print(f"Correct: {correct}/{total} ({100*correct/total:.1f}%)")

if errors:
    print(f"\n{'='*60}")
    print(f"ERRORS ({len(errors)} total)")
    print(f"{'='*60}")
    for err in errors[:10]:  # Show first 10 errors
        print(f"  {err['shot_id']} t={err['t']:.2f}s")
        print(f"    True: {err['true_zone']:6} | Pred: {err['pred_zone']:6}")
        print(f"    strike_y={err['strike_y']:.0f} head={err['head_y']:.0f} hip={err['hip_y']:.0f}")
    
    print(f"\nConfusion matrix (true → predicted):")
    for (true, pred), count in zone_confusion.most_common():
        print(f"  {true:6} → {pred:6}: {count}")

# Decision
accuracy = 100 * correct / total if total > 0 else 0
if accuracy >= 80:
    print(f"\n✓ ACCEPT heuristic (accuracy {accuracy:.1f}% >= 80%)")
else:
    print(f"\n✗ REJECT heuristic (accuracy {accuracy:.1f}% < 80%)")
    print("  Need to train a zone classifier instead.")
