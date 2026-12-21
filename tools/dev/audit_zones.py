"""S5.1: Audit zone distribution in legacy labels."""
import json
from pathlib import Path
from collections import Counter, defaultdict

# Load legacy labels
with open("data/candidates.json") as f:
    legacy = json.load(f)

print(f"Total legacy labels: {len(legacy)}")

# 1. Zone distribution
zone_counts = Counter(label['zone'] for label in legacy)
print(f"\n{'='*60}")
print("ZONE DISTRIBUTION")
print(f"{'='*60}")
for zone, count in zone_counts.most_common():
    pct = 100 * count / len(legacy)
    print(f"  {zone:<10} {count:>4} ({pct:5.1f}%)")

# 2. Zone x technique distribution
zone_tech = defaultdict(Counter)
for label in legacy:
    zone_tech[label['zone']][label['technique']] += 1

print(f"\n{'='*60}")
print("ZONE x TECHNIQUE BREAKDOWN")
print(f"{'='*60}")
print(f"{'Zone':<10} {'Punch':>8} {'Kick':>8} {'Total':>8}")
print("-" * 40)
for zone in ['head', 'torso', 'thigh', 'other']:
    punches = zone_tech[zone].get('punch', 0)
    kicks = zone_tech[zone].get('kick', 0)
    total = punches + kicks
    print(f"{zone:<10} {punches:>8} {kicks:>8} {total:>8}")

# 3. Zone x side distribution
zone_side = defaultdict(Counter)
for label in legacy:
    zone_side[label['zone']][label['side']] += 1

print(f"\n{'='*60}")
print("ZONE x SIDE BREAKDOWN")
print(f"{'='*60}")
print(f"{'Zone':<10} {'Red':>8} {'Blue':>8} {'Total':>8}")
print("-" * 40)
for zone in ['head', 'torso', 'thigh', 'other']:
    red = zone_side[zone].get('red', 0)
    blue = zone_side[zone].get('blue', 0)
    total = red + blue
    print(f"{zone:<10} {red:>8} {blue:>8} {total:>8}")

# 4. Sample a few labels per zone to verify
print(f"\n{'='*60}")
print("SAMPLE LABELS PER ZONE")
print(f"{'='*60}")
for zone in ['head', 'torso', 'thigh', 'other']:
    samples = [l for l in legacy if l['zone'] == zone][:2]
    print(f"\n{zone} (showing {len(samples)} samples):")
    for s in samples:
        print(f"  {s['shot_id']} t={s['t_contact']:.2f}s {s['side']} {s['technique']} limb={s['limb']}")
