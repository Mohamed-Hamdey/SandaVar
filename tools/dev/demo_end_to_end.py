"""S4.2 fix: score each match separately, not all matches combined."""
import numpy as np
import json
from pathlib import Path
import lightgbm as lgb
from kfe.core.types import Event
from kfe.rules.scoring import SandaRuleset
from collections import defaultdict

# 1. Load model and threshold
model = lgb.Booster(model_file="models/strike_classifier_v2.txt")
with open("models/threshold_v2.txt") as f:
    threshold = float(f.read().strip())

print(f"Model loaded: strike_classifier_v2.txt")
print(f"Threshold: {threshold:.3f}")

# 2. Load features
features = np.load("data/features/strike_features.npy")
temporal = np.load("data/features/temporal_features.npy")

temporal_dict = {}
for f in temporal:
    key = (str(f['shot_id']), int(f['frame_idx']), str(f['side']), str(f['strike_type']))
    temporal_dict[key] = f['features']

# 3. Merge features and predict
X, metadata = [], []
for f in features:
    key = (str(f['shot_id']), int(f['frame_idx']), str(f['side']), str(f['strike_type']))
    if key in temporal_dict:
        combined = np.concatenate([f['features'], temporal_dict[key]])
        X.append(combined)
        metadata.append({
            'shot_id': str(f['shot_id']),
            'frame_idx': int(f['frame_idx']),
            'side': str(f['side']),
            'strike_type': str(f['strike_type'])
        })

X = np.array(X, dtype=np.float32)
probs = model.predict(X)

# 4. Convert to Events and group by match_id
events_by_match = defaultdict(list)

for i, (prob, meta) in enumerate(zip(probs, metadata)):
    if prob > threshold:
        track_path = Path("data/tracks") / f"{meta['shot_id']}.npz"
        with np.load(track_path) as z:
            fps = float(z['fps'])
        
        t = meta['frame_idx'] / fps
        cls_map = {'punch': 'punch_landed', 'kick': 'kick_landed'}
        cls = cls_map.get(meta['strike_type'], 'punch_landed')
        
        # Extract match_id from shot_id
        match_id = meta['shot_id'].rsplit('_s', 1)[0]
        
        event = Event(
            event_id=f"pred_{meta['shot_id']}_{meta['frame_idx']}",
            video_id=match_id,
            cls=cls,
            side=meta['side'],
            t=t,
            frame=meta['frame_idx'],
            zone='torso',  # hardcoded for now
            start_t=None,
            end_t=None,
            start_frame=None,
            end_frame=None,
            source='model_v2',
            annotator='auto',
            session='demo',
            ontology_version=1,
            ontology_hash='6d1943acbda6',
            confidence=prob
        )
        events_by_match[match_id].append(event)

print(f"Predicted {sum(len(e) for e in events_by_match.values())} events across {len(events_by_match)} matches")

# 5. Score each match separately
rules = SandaRuleset()

print(f"\n{'='*60}")
print("PER-MATCH SCORES")
print(f"{'='*60}")

all_scores = {}
for match_id in sorted(events_by_match.keys())[:5]:  # Show first 5 matches
    events = sorted(events_by_match[match_id], key=lambda e: e.t)  # Sort by time
    scores = rules.score_events(events)
    all_scores[match_id] = scores
    
    print(f"\n{match_id}: {len(events)} events")
    print(f"  Red:  {scores['red']} points")
    print(f"  Blue: {scores['blue']} points")
    
    # Show first 5 scoring deltas
    deltas = rules.score_events_detailed(events)
    if deltas:
        print(f"  First 5 scoring events:")
        for delta in deltas[:5]:
            print(f"    t={delta.event.t:.2f}s | {delta.event.cls:15} ({delta.event.side:4}) | {delta.points:+d} pt | {delta.reason}")

# 6. Summary
print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
total_red = sum(s['red'] for s in all_scores.values())
total_blue = sum(s['blue'] for s in all_scores.values())
print(f"Total matches scored: {len(all_scores)}")
print(f"Total Red points: {total_red}")
print(f"Total Blue points: {total_blue}")

# Save
output = {
    'n_matches': len(all_scores),
    'scores_by_match': {k: v for k, v in list(all_scores.items())[:5]},
    'total_red': total_red,
    'total_blue': total_blue
}

Path("docs/results").mkdir(exist_ok=True)
with open("docs/results/demo_match_scores.json", "w") as f:
    json.dump(output, f, indent=2)

print(f"\nSaved: docs/results/demo_match_scores.json")
