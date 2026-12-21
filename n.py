"""Validate mo3 homography mapping."""

import json
from pathlib import Path

import numpy as np

calib_path = Path("configs/rings/mo3.f399.json")
with open(calib_path) as f:
    calib = json.load(f)

H = np.array(calib["homography"])
ring_pts_px = np.array(calib["source_points_px"], dtype=np.float32)

print("🔍 Testing mo3 Homography Mapping:")
print(f"H determinant: {np.linalg.det(H):.2e}")

# Test ring corners (should map to 0,0 / 8,0 / 8,8 / 0,8)
print("\nRing Corners (px → m):")
labels = ["TL", "TR", "BR", "BL"]
for i, pt in enumerate(ring_pts_px):
    px = np.array([pt[0], pt[1], 1.0])
    world = H @ px
    world /= world[2]
    print(f"  {labels[i]}: ({pt[0]:.0f}, {pt[1]:.0f}) → ({world[0]:.2f}m, {world[1]:.2f}m)")

# Test center (should be ~4,4)
center_px = np.mean(ring_pts_px, axis=0)
px = np.array([center_px[0], center_px[1], 1.0])
world = H @ px
world /= world[2]
print(
    f"\nRing Center: ({center_px[0]:.0f}, {center_px[1]:.0f}) → ({world[0]:.2f}m, {world[1]:.2f}m)"
)

# Check if matrix needs inversion
if abs(world[0]) > 10 or abs(world[1]) > 10:
    print("\n⚠️  CRITICAL: Coordinates outside 8x8m ring!")
    print("Fix: Invert the matrix in configs/rings/mo3.f399.json")
    H_inv = np.linalg.inv(H)
    test_pt = ring_pts_px[0]
    px = np.array([test_pt[0], test_pt[1], 1.0])
    world_inv = H_inv @ px
    world_inv /= world_inv[2]
    print(f"Test with inverted H: {test_pt} → ({world_inv[0]:.2f}m, {world_inv[1]:.2f}m)")
else:
    print("\n✅ mo3 homography is valid")
