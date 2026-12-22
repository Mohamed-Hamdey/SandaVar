"""S2.3 fix: properly match legacy labels using t_contact (seconds) -> frame_idx."""
import numpy as np
import json
from pathlib import Path
from collections import defaultdict

# Load physics candidates
cands = np.load("data/candidates/physics_candidates.npy")
print(f"Physics candidates: {len(cands)}")

# Build index by shot_id
cands_by_shot = defaultdict(list)
for i, c in enumerate(cands):
    cands_by_shot[str(c['shot_id'])].append(i)

# Load legacy labels
with open("data/candidates.json") as f:
    legacy = json.load(f)
print(f"Legacy labels: {len(legacy)}")

# Match each legacy label to closest physics candidate
FRAME_TOLERANCE = 15  # ±15 frames (~0.5s at 30fps)
matched = 0
unmatched_details = []
match_by_technique = defaultdict(lambda: [0, 0])  # technique -> [matched, total]

for label in legacy:
    shot_id = label['shot_id']
    t_contact = label['t_contact']  # seconds
    technique = label['technique']
    side = label['side']
    
    # Load track to get FPS
    track_path = Path("data/tracks") / f"{shot_id}.npz"
    if not track_path.exists():
        unmatched_details.append((shot_id, "no track"))
        match_by_technique[technique][1] += 1
        continue
    
    with np.load(track_path) as z:
        fps = float(z['fps'])
    
    target_frame = int(t_contact * fps)
    
    # Search within tolerance
    shot_cands = cands_by_shot.get(shot_id, [])
    best_idx = None
    best_dist = FRAME_TOLERANCE + 1
    
    for idx in shot_cands:
        c = cands[idx]
        dist = abs(int(c['frame_idx']) - target_frame)
        if dist < best_dist and str(c['side']) == side and str(c['strike_type']) == technique:
            best_dist = dist
            best_idx = idx
    
    match_by_technique[technique][1] += 1
    if best_idx is not None:
        matched += 1
        match_by_technique[technique][0] += 1
    else:
        unmatched_details.append((shot_id, f"t={t_contact:.2f}s frame={target_frame} {side} {technique}"))

print(f"\n{'='*60}")
print(f"MATCH RESULTS")
print(f"{'='*60}")
print(f"Matched: {matched}/{len(legacy)} ({100*matched/len(legacy):.1f}%)")
print(f"Unmatched: {len(legacy) - matched}")

print(f"\nBy technique:")
for tech, (m, t) in sorted(match_by_technique.items()):
    rate = 100*m/t if t > 0 else 0
    print(f"  {tech}: {m}/{t} ({rate:.1f}%)")

if unmatched_details:
    print(f"\nFirst 10 unmatched labels:")
    for shot, reason in unmatched_details[:10]:
        print(f"  {shot}: {reason}")
