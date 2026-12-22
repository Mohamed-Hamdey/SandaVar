"""Apply manual approvals to filter physics events."""
import numpy as np
import csv
from pathlib import Path

# Load approvals
csv_path = Path("docs/manual_review.csv")
approved_ids = set()

with open(csv_path, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row.get('approved', '').strip() == '1':
            approved_ids.add(int(row['id']))

print(f"Approved {len(approved_ids)} events")

# Load all events
events = np.load("data/candidates/physics_events.npy")
print(f"Total events before filter: {len(events)}")

# Filter
approved_events = events[list(approved_ids)]
print(f"Approved events after filter: {len(approved_events)}")

# Breakdown
takedowns = sum(1 for e in approved_events if str(e['cls']) == 'takedown')
ringouts = sum(1 for e in approved_events if str(e['cls']) == 'ring_out')
print(f"  Takedowns: {takedowns}")
print(f"  Ring-outs: {ringouts}")

# Save filtered events
out_path = Path("data/candidates/physics_events_approved.npy")
np.save(out_path, approved_events)
print(f"\nSaved approved events to: {out_path}")
