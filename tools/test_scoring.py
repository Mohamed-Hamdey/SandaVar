"""Test full pipeline: detection → classification → scoring."""

import json
from pathlib import Path

import cv2
import numpy as np

from kfe.scene.fighters import select_fighters
from kfe.scene.smoothing import KeypointSmoother
from kfe.scene.tracker import FighterTracker
from kfe.scoring.rules import SandaScorer
from kfe.scoring.strike_detector import StrikeDetector

pose_path = Path("data/poses/mo3.f399_s001.npz")  # Update to actual mo3 file
data = np.load(pose_path)
vid_path = Path("data/raw_videos/mo3.f399.mp4")
cap = cv2.VideoCapture(str(vid_path))

calib_path = Path("configs/rings/mo3.f399.json")
with open(calib_path) as f:
    calib = json.load(f)
ring_pts = np.array(calib["source_points_px"], dtype=np.float32)
H = np.array(calib["homography"])

tracker = FighterTracker()
smoother = KeypointSmoother(dt=1 / 30)
detector = StrikeDetector(homography=H, dt=1 / 30)
scorer = SandaScorer(head_height_m=1.65, dt=1 / 30)

print("🥊 Processing mo3.f399 through full scoring pipeline...\n")

for fi in range(min(180, len(data["frames"]))):
    frame_idx = data["frames"][fi]
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if not ret:
        break

    sel = select_fighters(data["boxes"][fi], data["kpts"][fi], frame, ring_polygon=ring_pts)
    tracked = tracker.update(sel)

    red_smooth = smoother.smooth(tracked["red"]["kpts"], "red") if tracked["red"] else None
    blue_smooth = smoother.smooth(tracked["blue"]["kpts"], "blue") if tracked["blue"] else None

    if red_smooth is not None and blue_smooth is not None:
        red_strike = detector.detect(red_smooth, blue_smooth, "red")
        blue_strike = detector.detect(blue_smooth, red_smooth, "blue")

        red_event = scorer.classify_strike(red_strike, red_smooth, blue_smooth, H, fi, "red")
        blue_event = scorer.classify_strike(blue_strike, blue_smooth, red_smooth, H, fi, "blue")

        if red_event:
            print(
                f"  ⚡ Frame {fi}: RED scores {red_event.score_type.label} "
                f"({red_event.score_type.points}pt) | "
                f"vel={red_event.details['velocity_ms']}m/s "
                f"h={red_event.details['height_m']}m"
            )
        if blue_event:
            print(
                f"  ⚡ Frame {fi}: BLUE scores {blue_event.score_type.label} "
                f"({blue_event.score_type.points}pt) | "
                f"vel={blue_event.details['velocity_ms']}m/s "
                f"h={blue_event.details['height_m']}m"
            )

cap.release()

sb = scorer.get_scoreboard()
print("\n🏆 FINAL SCOREBOARD:")
print(f"  RED:   {sb['red']} points")
print(f"  BLUE:  {sb['blue']} points")
print(f"  Total scored events: {sb['total_events']}")
