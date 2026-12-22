"""Generate manual review CSV for all takedowns and ring-outs."""
import numpy as np
import csv
from pathlib import Path

# Load all events
events = np.load("data/candidates/physics_events.npy")
print(f"Total events: {len(events)}")

# Create review CSV
out_csv = Path("docs/manual_review.csv")
rows = []

for i, ev in enumerate(events):
    shot_id = str(ev['shot_id'])
    frame_idx = int(ev['frame_idx'])
    side = str(ev['side'])
    cls = str(ev['cls'])
    conf = float(ev['confidence'])
    
    # Extract match_id for video lookup
    match_id = shot_id.rsplit('_s', 1)[0]
    
    rows.append({
        'id': i,
        'shot_id': shot_id,
        'match_id': match_id,
        'frame': frame_idx,
        'side': side,
        'class': cls,
        'confidence': round(conf, 3),
        'approved': ''  # Leave blank for you to fill (1 or 0)
    })

# Write CSV
with open(out_csv, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"Created: {out_csv}")
print(f"Total rows: {len(rows)}")
print(f"  Takedowns: {sum(1 for r in rows if r['class'] == 'takedown')}")
print(f"  Ring-outs: {sum(1 for r in rows if r['class'] == 'ring_out')}")
print(f"\nNext steps:")
print(f"1. Open {out_csv} in Excel")
print(f"2. For each row, look at the video frame (use match_id + frame number)")
print(f"3. Mark 'approved' column with 1 (real event) or 0 (false)")
print(f"4. Save the CSV")
print(f"5. Run: python tools/dev/apply_manual_approvals.py")
