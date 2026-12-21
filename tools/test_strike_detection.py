"""Test strike detector with CORRECT homography and state management."""
import cv2
import numpy as np
import json
from pathlib import Path
from sandavar.scene.fighters import select_fighters
from sandavar.scene.tracker import FighterTracker
from sandavar.scene.smoothing import KeypointSmoother
from sandavar.scoring.strike_detector import StrikeDetector, StrikeType

pose_path = Path("E:/Desktop/SandaVar/data/poses/mo3.f399_s001.npz")
data = np.load(pose_path)
vid_path = Path("data/raw_videos/mo1.f137.mp4")
cap = cv2.VideoCapture(str(vid_path))

calib_path = Path("configs/rings/mo1.f137.json")
with open(calib_path) as f:
    calib = json.load(f)
ring_pts = np.array(calib["source_points_px"], dtype=np.float32)
H = np.array(calib["homography"])

tracker = FighterTracker()
smoother = KeypointSmoother(dt=1/30)
detector = StrikeDetector(homography=H, dt=1/30)

strikes_log = []
vis_frames = []

for fi in range(min(180, len(data["frames"]))):
    frame_idx = data["frames"][fi]
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if not ret: break
    
    sel = select_fighters(data["boxes"][fi], data["kpts"][fi], frame, ring_polygon=ring_pts)
    tracked = tracker.update(sel)
    
    red_smooth = smoother.smooth(tracked["red"]["kpts"], "red") if tracked["red"] else None
    blue_smooth = smoother.smooth(tracked["blue"]["kpts"], "blue") if tracked["blue"] else None
    
    # DEBUG: Null-safe px-disp check (prints every 10 frames)
    if fi % 10 == 0:
        red_disp = 0.0
        blue_disp = 0.0
        if red_smooth is not None and detector.prev_kpts.get("red") is not None:
            red_disp = np.linalg.norm(red_smooth[9,:2] - detector.prev_kpts["red"][9,:2])
        if blue_smooth is not None and detector.prev_kpts.get("blue") is not None:
            blue_disp = np.linalg.norm(blue_smooth[9,:2] - detector.prev_kpts["blue"][9,:2])
        print(f"Frame {fi}: Red wrist px-disp={red_disp:.1f} | Blue wrist px-disp={blue_disp:.1f}")
    
    # Detect strikes INDEPENDENTLY per fighter (handles occlusion)
    frame_strikes = {"frame": fi, "red": None, "blue": None}
    
    # In tools/test_strike_detection.py, replace the detection block with:
    if red_smooth is not None and blue_smooth is not None:
        # Test RED only (pass dummy opponent)
        dummy_blue = np.zeros_like(red_smooth)
        red_strike = detector.detect(red_smooth, dummy_blue, "red")
        
        # Test BLUE only  
        dummy_red = np.zeros_like(blue_smooth)
        blue_strike = detector.detect(blue_smooth, dummy_red, "blue")
        
        frame_strikes["red"] = red_strike
        frame_strikes["blue"] = blue_strike
        
        # Log strikes safely
        for side, strike in [("RED", frame_strikes["red"]), ("BLUE", frame_strikes["blue"])]:
            if strike and strike.get("strike_type") != StrikeType.NONE:
                strikes_log.append(
                    f"Frame {fi}: {side} {strike['strike_type'].value} "
                    f"({strike['limb']}) vel={strike['velocity_ms']}m/s "
                    f"conf={strike['confidence']}"
                )
        
    vis = frame.copy()
    for side, kpts, color in [("RED", red_smooth, (0,0,255)), 
                               ("BLUE", blue_smooth, (255,0,0))]:
        if kpts is not None:
            for kp_idx in range(min(17, len(kpts))):
                if kpts[kp_idx,2] > 0.3:
                    cv2.circle(vis, tuple(kpts[kp_idx,:2].astype(int)), 4, color, -1)
    vis_frames.append(vis)

cap.release()

out_dir = Path("data/strike_test")
out_dir.mkdir(exist_ok=True)
for idx, name in [(0,"start"), (90,"mid"), (-1,"end")]:
    cv2.imwrite(str(out_dir / f"mo1_strikes_{name}.jpg"), vis_frames[idx])

print(f"\n📊 Detected {len(strikes_log)} strikes:")
for s in strikes_log[:20]:
    print(f"  {s}")
if len(strikes_log) > 20:
    print(f"  ... and {len(strikes_log)-20} more")
print(f"\n✅ Saved to {out_dir}")
