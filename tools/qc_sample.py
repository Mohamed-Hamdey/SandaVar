"""Generate stratified QC sample from shots_qc.csv."""

import csv
import random
from pathlib import Path

random.seed(42)

rows = list(csv.DictReader(open("data/shots_qc.csv", encoding="utf-8")))
by_source = {}
for r in rows:
    by_source.setdefault(r["source"], []).append(r)

sample = []
for _src, shots in sorted(by_source.items()):
    n = min(5, len(shots))
    sample.extend(random.sample(shots, n))

out_path = Path("data/shots_sample.csv")
with open(out_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["shot_id", "source", "start_sec", "end_sec", "duration_sec"])
    w.writeheader()
    w.writerows(sample)

print(f"Sampled {len(sample)} shots for QC")
for s in sample:
    dur = min(5.0, float(s["duration_sec"]))
    print(f"  ffplay -ss {s['start_sec']} -t {dur} data/raw_videos/{s['source']}")
