"""End-to-end test with manually approved events."""
import numpy as np
import json
from pathlib import Path
import lightgbm as lgb
from kfe.core.types import Event
from kfe.rules.scoring import SandaRuleset
from collections import defaultdict

# COCO indices
NOSE = 0
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEFT_ANKLE, RIGHT_ANKLE = 15, 16

def predict_zone(kpts, frame_idx, side_idx, strike_type):
    """Biomechanical zone heuristic."""
    opp_idx = 1 - side_idx
    if strike_type == "punch":
        strike_y = max(kpts[frame_idx, side_idx, LEFT_WRIST, 1], kpts[frame_idx, side_idx, RIGHT_WRIST, 1])
    else:
        strike_y = max(kpts[frame_idx, side_idx, LEFT_ANKLE, 1], kpts[frame_idx, side_idx, RIGHT_ANKLE, 1])
    
    head_y = kpts[frame_idx, opp_idx, NOSE, 1]
    hip_y = (kpts[frame_idx, opp_idx, LEFT_HIP, 1] + kpts[frame_idx, opp_idx, RIGHT_HIP, 1]) / 2
    
    if strike_y < head_y: return "head"
    elif strike_y < hip_y: return "torso"
    else: return "thigh"

print("="*70)
print("END-TO-END TEST WITH MANUALLY APPROVED EVENTS")
print("="*70)

# 1. Load strike model
model = lgb.Booster(model_file="models/strike_classifier_v2.txt")
with open("models/threshold_v2.txt") as f:
    threshold = float(f.read().strip())

print(f"\n✓ Loaded strike model (threshold={threshold:.3f})")

# 2. Predict strikes
features = np.load("data/features/strike_features.npy")
temporal = np.load("data/features/temporal_features.npy")

temporal_dict = {}
for f in temporal:
    key = (str(f['shot_id']), int(f['frame_idx']), str(f['side']), str(f['strike_type']))
    temporal_dict[key] = f['features']

X, metadata = [], []
for f in features:
    key = (str(f['shot_id']), int(f['frame_idx']), str(f['side']), str(f['strike_type']))
    if key in temporal_dict:
        X.append(np.concatenate([f['features'], temporal_dict[key]]))
        metadata.append({'shot_id': str(f['shot_id']), 'frame_idx': int(f['frame_idx']), 'side': str(f['side']), 'strike_type': str(f['strike_type'])})

X = np.array(X, dtype=np.float32)
probs = model.predict(X)

# 3. Build strike events
events_by_match = defaultdict(list)
strike_count = 0

for i, (prob, meta) in enumerate(zip(probs, metadata)):
    if prob > threshold:
        track_path = Path("data/tracks") / f"{meta['shot_id']}.npz"
        with np.load(track_path) as z:
            kpts, valid, fps = z['kpts'], z['valid'], float(z['fps'])
        
        frame_idx = meta['frame_idx']
        side_idx = 0 if meta['side'] == "red" else 1
        if frame_idx >= kpts.shape[0] or not valid[frame_idx, side_idx]: continue
        
        zone = predict_zone(kpts, frame_idx, side_idx, meta['strike_type'])
        t = frame_idx / fps
        cls = 'punch_landed' if meta['strike_type'] == 'punch' else 'kick_landed'
        match_id = meta['shot_id'].rsplit('_s', 1)[0]
        
        events_by_match[match_id].append(Event(
            event_id=f"strike_{meta['shot_id']}_{frame_idx}", video_id=match_id, cls=cls,
            side=meta['side'], t=t, frame=frame_idx, zone=zone, start_t=None, end_t=None,
            start_frame=None, end_frame=None, source='model_v2', annotator='auto',
            session='test', ontology_version=1, ontology_hash='6d1943acbda6', confidence=prob
        ))
        strike_count += 1

print(f"✓ Predicted {strike_count} strikes")

# 4. Load APPROVED physics events
approved_path = Path("data/candidates/physics_events_approved.npy")
if approved_path.exists():
    physics_events = np.load(approved_path)
    print(f"✓ Loaded {len(physics_events)} approved physics events")
    
    for ev in physics_events:
        shot_id = str(ev['shot_id'])
        match_id = shot_id.rsplit('_s', 1)[0]
        frame_idx = int(ev['frame_idx'])
        side = str(ev['side'])
        cls = str(ev['cls'])
        conf = float(ev['confidence'])
        
        track_path = Path("data/tracks") / f"{shot_id}.npz"
        with np.load(track_path) as z:
            fps = float(z['fps'])
        
        t = frame_idx / fps
        
        events_by_match[match_id].append(Event(
            event_id=f"physics_{shot_id}_{frame_idx}_{cls}", video_id=match_id, cls=cls,
            side=side, t=t, frame=frame_idx, zone=None, start_t=None, end_t=None,
            start_frame=None, end_frame=None, source='manual_approved', annotator='human',
            session='test', ontology_version=1, ontology_hash='6d1943acbda6', confidence=conf
        ))
else:
    print("⚠ No approved events found. Run apply_manual_approvals.py first.")

# 5. Score
rules = SandaRuleset()
print(f"\n{'='*70}")
print("FINAL SCORES (with manually approved events)")
print(f"{'='*70}")

all_scores = {}
for match_id in sorted(events_by_match.keys()):
    events = sorted(events_by_match[match_id], key=lambda e: e.t)
    scores = rules.score_events(events)
    all_scores[match_id] = scores
    
    strikes = sum(1 for e in events if 'strike' in e.event_id)
    physics = sum(1 for e in events if 'physics' in e.event_id)
    
    print(f"\n{match_id}: {len(events)} events ({strikes} strikes, {physics} physics)")
    print(f"  Red:  {scores['red']} points")
    print(f"  Blue: {scores['blue']} points")

# 6. Summary
print(f"\n{'='*70}")
print("SUMMARY")
print(f"{'='*70}")
total_red = sum(s['red'] for s in all_scores.values())
total_blue = sum(s['blue'] for s in all_scores.values())
print(f"Total matches: {len(all_scores)}")
print(f"Total Red points: {total_red}")
print(f"Total Blue points: {total_blue}")

# Save results
output = {
    'n_matches': len(all_scores),
    'scores_by_match': all_scores,
    'total_red': total_red,
    'total_blue': total_blue,
    'approved_events': len(physics_events) if approved_path.exists() else 0,
    'strike_events': strike_count
}

out_path = Path("docs/results/final_scores_approved.json")
with open(out_path, 'w') as f:
    json.dump(output, f, indent=2)

print(f"\n✓ Saved results to {out_path}")
