import numpy as np
from pathlib import Path

tracks_dir = Path("data/tracks")
print("Track Structure Audit (S1.5)\n")
print(f"{'Shot':<25} {'kpts':<20} {'boxes':<20} {'valid':<15} {'ring_xy':<20}")
print("-" * 100)

for p in sorted(tracks_dir.glob("*.npz"))[:10]:  # Check first 10
    with np.load(p) as z:
        kpts_shape = z['kpts'].shape if 'kpts' in z else 'MISSING'
        boxes_shape = z['boxes'].shape if 'boxes' in z else 'MISSING'
        valid_shape = z['valid'].shape if 'valid' in z else 'MISSING'
        ring_xy_shape = z['ring_xy'].shape if 'ring_xy' in z else 'MISSING'
        
        print(f"{p.stem:<25} {str(kpts_shape):<20} {str(boxes_shape):<20} {str(valid_shape):<15} {str(ring_xy_shape):<20}")

print(f"\nTotal tracks: {len(list(tracks_dir.glob('*.npz')))}")
