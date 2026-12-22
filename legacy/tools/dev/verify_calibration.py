import json
import numpy as np
from pathlib import Path

rings_dir = Path("configs/rings")
print("Ring Calibration Audit (S1.4) - Fixed Keys\n")
print(f"{'Match':<15} {'Valid':<8} {'Polygon':<12} {'Size':<12} {'H Invertible':<12}")
print("-" * 60)

for p in sorted(rings_dir.glob("*.json")):
    match_id = p.stem
    with open(p) as f:
        cal = json.load(f)
    
    # Check polygon (correct key)
    poly = np.array(cal.get("source_points_px", []))
    poly_valid = poly.shape == (4, 2)
    
    # Check size (correct key)
    size = cal.get("ring_size_m", 0)
    size_valid = size > 0
    
    # Check homography
    H = np.array(cal.get("homography", []))
    H_valid = H.shape == (3, 3)
    if H_valid:
        try:
            np.linalg.inv(H)
            H_inv = "Yes"
        except:
            H_inv = "No"
    else:
        H_inv = "N/A"
    
    valid = "✓" if (poly_valid and size_valid and H_valid and H_inv == "Yes") else "✗"
    
    print(f"{match_id:<15} {valid:<8} {str(poly.shape):<12} {size:.1f}m{'':<8} {H_inv:<12}")

# Count gap
all_matches = [p.stem for p in Path("data/poses").glob("*.npz")]
all_matches = list(set(m.rsplit("_s", 1)[0] for m in all_matches))
calibrated = [p.stem for p in rings_dir.glob("*.json")]
missing = [m for m in all_matches if m not in calibrated]

print(f"\nCalibrated: {len(calibrated)}/{len(all_matches)} matches")
if missing:
    print(f"Missing calibration: {', '.join(sorted(missing))}")
