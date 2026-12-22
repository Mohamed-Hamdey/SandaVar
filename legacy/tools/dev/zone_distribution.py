"""S5.4b: Count zone distribution of predicted events."""
import numpy as np
import lightgbm as lgb
from pathlib import Path
from collections import Counter

# Load model and threshold
model = lgb.Booster(model_file="models/strike_classifier_v2.txt")
with open("models/threshold_v2.txt") as f:
    threshold = float(f.read().strip())

# Load features
features = np.load("data/features/strike_features.npy")
temporal = np.load("data/features/temporal_features.npy")

temporal_dict = {}
for f in temporal:
    key = (str(f['shot_id']), int(f['frame_idx']), str(f['side']), str(f['strike_type']))
    temporal_dict[key] = f['features']

# Merge and predict
X, metadata = [], []
for f in features:
    key = (str(f['shot_id']), int(f['frame_idx']), str(f['side']), str(f['strike_type']))
    if key in temporal_dict:
        X.append(np.concatenate([f['features'], temporal_dict[key]]))
        metadata.append({
            'shot_id': str(f['shot_id']),
            'frame_idx': int(f['frame_idx']),
            'side': str(f['side']),
            'strike_type': str(f['strike_type'])
        })

X = np.array(X, dtype=np.float32)
probs = model.predict(X)

# Count zones
zone_counts = Counter()
zone_by_technique = Counter()

for i, (prob, meta) in enumerate(zip(probs, metadata)):
    if prob > threshold:
        track_path = Path("data/tracks") / f"{meta['shot_id']}.npz"
        with np.load(track_path) as z:
            kpts = z['kpts']
            valid = z['valid']
        
        frame_idx = meta['frame_idx']
        side_idx = 0 if meta['side'] == "red" else 1
        
        if frame_idx >= kpts.shape[0] or not valid[frame_idx, side_idx]:
            continue
        
        opp_idx = 1 - side_idx
        
        # Strike limb Y
        if meta['strike_type'] == "punch":
            strike_y = max(kpts[frame_idx, side_idx, 9, 1], kpts[frame_idx, side_idx, 10, 1])
        else:
            strike_y = max(kpts[frame_idx, side_idx, 15, 1], kpts[frame_idx, side_idx, 16, 1])
        
        # Opponent landmarks
        head_y = kpts[frame_idx, opp_idx, 0, 1]
        hip_y = (kpts[frame_idx, opp_idx, 11, 1] + kpts[frame_idx, opp_idx, 12, 1]) / 2
        
        # Heuristic
        if strike_y < head_y:
            zone = "head"
        elif strike_y < hip_y:
            zone = "torso"
        else:
            zone = "thigh"
        
        zone_counts[zone] += 1
        zone_by_technique[(meta['strike_type'], zone)] += 1

print(f"{'='*60}")
print(f"ZONE DISTRIBUTION OF {sum(zone_counts.values())} PREDICTED EVENTS")
print(f"{'='*60}")
for zone, count in zone_counts.most_common():
    pct = 100 * count / sum(zone_counts.values())
    print(f"  {zone:<8} {count:>4} ({pct:5.1f}%)")

print(f"\n{'='*60}")
print(f"ZONE x TECHNIQUE BREAKDOWN")
print(f"{'='*60}")
print(f"{'Technique':<10} {'Head':>8} {'Torso':>8} {'Thigh':>8}")
print("-" * 40)
for tech in ['punch', 'kick']:
    head = zone_by_technique.get((tech, 'head'), 0)
    torso = zone_by_technique.get((tech, 'torso'), 0)
    thigh = zone_by_technique.get((tech, 'thigh'), 0)
    print(f"{tech:<10} {head:>8} {torso:>8} {thigh:>8}")

# Impact on scoring
print(f"\n{'='*60}")
print(f"SCORING IMPACT (per IWUF rules)")
print(f"{'='*60}")
print(f"Punch to head:  {zone_by_technique.get(('punch', 'head'), 0)} events x 1 pt  = {zone_by_technique.get(('punch', 'head'), 0)} pts")
print(f"Punch to torso: {zone_by_technique.get(('punch', 'torso'), 0)} events x 1 pt  = {zone_by_technique.get(('punch', 'torso'), 0)} pts")
print(f"Punch to thigh: {zone_by_technique.get(('punch', 'thigh'), 0)} events x 0 pt  = 0 pts (filtered!)")
print(f"Kick to head:   {zone_by_technique.get(('kick', 'head'), 0)} events x 2 pts = {zone_by_technique.get(('kick', 'head'), 0) * 2} pts")
print(f"Kick to torso:  {zone_by_technique.get(('kick', 'torso'), 0)} events x 1 pt  = {zone_by_technique.get(('kick', 'torso'), 0)} pts")
print(f"Kick to thigh:  {zone_by_technique.get(('kick', 'thigh'), 0)} events x 1 pt  = {zone_by_technique.get(('kick', 'thigh'), 0)} pts")
