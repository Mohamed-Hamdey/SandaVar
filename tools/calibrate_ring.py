"""Calibrate ring homography by clicking 4 corners."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# Real world ring size (meters) from ruleset
RING_SIZE_M = 8.0


def mouse_callback(event, x, y, flags, param):
    """Handle mouse clicks for calibration points."""
    if event == cv2.EVENT_LBUTTONDOWN:
        # Prevent adding more than 4 points
        if len(param["points"]) >= 4:
            print("⚠️  Already have 4 points. Press Enter to finish or Esc to restart.")
            return

        param["points"].append((x, y))
        idx = len(param["points"])
        labels = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]
        print(f"  Point {idx} ({labels[idx - 1]}): ({x}, {y})")

        # Draw point and label
        cv2.circle(param["img"], (x, y), 6, (0, 255, 0), -1)
        cv2.putText(
            param["img"], str(idx), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
        )
        cv2.imshow("Calibrate Ring", param["img"])


def main():
    parser = argparse.ArgumentParser(description="Calibrate Sanda ring homography")
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument(
        "--time", type=float, default=30.0, help="Timestamp in seconds to grab frame"
    )
    parser.add_argument("--out", default="configs/rings", help="Output directory for JSON")
    args = parser.parse_args()

    # 1. Grab a frame
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {args.video}")
        return

    cap.set(cv2.CAP_PROP_POS_MSEC, args.time * 1000)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        print("❌ Failed to read frame at specified timestamp")
        return

    print("\n🖱️  INSTRUCTIONS:")
    print("1. Click the 4 corners of the RING PLATFORM (red border) in this order:")
    print("   Top-Left -> Top-Right -> Bottom-Right -> Bottom-Left")
    print("2. Press 'Enter' when done. Press 'Esc' to cancel.\n")

    data = {"points": [], "img": frame.copy()}
    cv2.namedWindow("Calibrate Ring", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Calibrate Ring", min(1280, frame.shape[1]), min(720, frame.shape[0]))
    cv2.setMouseCallback("Calibrate Ring", mouse_callback, data)

    while True:
        cv2.imshow("Calibrate Ring", data["img"])
        key = cv2.waitKey(1) & 0xFF
        if key == 13:  # Enter
            break
        if key == 27:  # Esc
            print("Cancelled")
            cv2.destroyAllWindows()
            return

    cv2.destroyAllWindows()
    pts_src = np.array(data["points"], dtype=np.float32)

    if len(pts_src) != 4:
        print(f"❌ Need exactly 4 points, got {len(pts_src)}. Restarting...")
        return

    # Validate that points form a reasonable quadrilateral (not all collinear)
    area = abs(cv2.contourArea(pts_src.reshape(-1, 1, 2).astype(np.int32)))
    if area < 1000:
        print(
            f"❌ Points are too close together or collinear (area={area:.0f}). Please click distinct corners."
        )
        return

    # 2. Define destination points (Real World Meters)
    pts_dst = np.array(
        [[0, 0], [RING_SIZE_M, 0], [RING_SIZE_M, RING_SIZE_M], [0, RING_SIZE_M]], dtype=np.float32
    )

    # 3. Compute Homography
    H, _status = cv2.findHomography(pts_src, pts_dst)
    if H is None:
        print("❌ Failed to compute homography matrix")
        return

    # 4. Save Calibration
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cam_id = Path(args.video).stem
    out_file = out_dir / f"{cam_id}.json"

    with open(out_file, "w") as f:
        json.dump(
            {
                "camera_id": cam_id,
                "homography": H.tolist(),
                "ring_size_m": RING_SIZE_M,
                "source_points_px": pts_src.tolist(),
            },
            f,
            indent=2,
        )

    print(f"\n✅ Saved calibration to {out_file}")

    # 5. Visual Verification with Correct Aspect Ratio
    # Calculate source aspect ratio to prevent extreme stretching
    src_top_width = np.linalg.norm(pts_src[1] - pts_src[0])
    src_left_height = np.linalg.norm(pts_src[3] - pts_src[0])
    aspect_ratio = src_top_width / max(src_left_height, 1)

    # Warp to a rectangle matching the ring's apparent perspective
    WARP_BASE = 800
    warp_w = int(WARP_BASE * aspect_ratio)
    warp_h = WARP_BASE

    warped = cv2.warpPerspective(frame, H, (warp_w, warp_h))
    check_path = f"data/ring_check_{cam_id}_{warp_w}x{warp_h}.jpg"
    cv2.imwrite(check_path, warped)
    print(f"👀 Saved warped check: {check_path} ({warp_w}x{warp_h})")

    # 6. Automatic Inverse-Homography Verification
    # Verify that ring center maps inside and outside point maps outside
    try:
        H_inv = np.linalg.inv(H)

        # Test ring center (4m, 4m)
        center_m = np.array([4.0, 4.0, 1.0])
        center_px = H_inv @ center_m
        center_px /= center_px[2]

        # Test clearly outside point (10m, 10m)
        outside_m = np.array([10.0, 10.0, 1.0])
        outside_px = H_inv @ outside_m
        outside_px /= outside_px[2]

        ring_poly = pts_src.reshape(-1, 1, 2)
        center_inside = cv2.pointPolygonTest(ring_poly, tuple(center_px[:2]), False) >= 0
        outside_inside = cv2.pointPolygonTest(ring_poly, tuple(outside_px[:2]), False) >= 0

        print("\n🔍 Verification:")
        print(
            f"  Ring center (4m,4m) → pixel ({center_px[0]:.0f}, {center_px[1]:.0f}) | Inside ring: {center_inside}"
        )
        print(
            f"  Outside (10m,10m) → pixel ({outside_px[0]:.0f}, {outside_px[1]:.0f}) | Inside ring: {outside_inside}"
        )

        if center_inside and not outside_inside:
            print("  ✅ Ring-out logic verified! Geometry is sound regardless of visual warp.")
        else:
            print(
                "  ⚠️  WARNING: Ring-out logic may be broken. Re-calibrate with more precise corners."
            )

    except Exception as e:
        print(f"  ⚠️  Could not verify inverse homography: {e}")


if __name__ == "__main__":
    main()
