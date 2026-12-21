"""Probe actual HSV values of fighter gear in mo1."""

from pathlib import Path

import cv2
import numpy as np

# Load frame
vid_path = Path("data/raw_videos/mo1.f137.mp4")
cap = cv2.VideoCapture(str(vid_path))
cap.set(cv2.CAP_PROP_POS_MSEC, 30000)  # 30s in
ret, frame = cap.read()
cap.release()

if not ret:
    print("❌ Failed to read frame")
    exit(1)

hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


# Click on RED gear and BLUE gear in the image to get their HSV values
def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        pixel_bgr = frame[y, x]
        pixel_hsv = hsv[y, x]
        print(
            f"Pixel ({x},{y}): BGR={pixel_bgr} | HSV=({pixel_hsv[0]}, {pixel_hsv[1]}, {pixel_hsv[2]})"
        )

        # Show 5x5 patch stats
        y1, y2 = max(0, y - 2), min(hsv.shape[0], y + 3)
        x1, x2 = max(0, x - 2), min(hsv.shape[1], x + 3)
        patch = hsv[y1:y2, x1:x2]
        h_mean = int(np.mean(patch[:, :, 0]))
        s_mean = int(np.mean(patch[:, :, 1]))
        v_mean = int(np.mean(patch[:, :, 2]))
        print(f"  5x5 Patch Mean HSV: H={h_mean}, S={s_mean}, V={v_mean}")


cv2.namedWindow("HSV Probe", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("HSV Probe", mouse_callback)
print("🖱️  Click on RED gear, then BLUE gear. Press ESC to exit.")
while True:
    cv2.imshow("HSV Probe", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break
cv2.destroyAllWindows()
