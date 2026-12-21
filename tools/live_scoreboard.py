"""Live Scoreboard Overlay: Real-time visualization of Sanda match scoring."""
import cv2
import numpy as np
import json
from pathlib import Path
from ultralytics import YOLO
from sandavar.scene.fighters import select_fighters
from sandavar.scene.tracker import FighterTracker
from sandavar.scene.smoothing import KeypointSmoother
from sandavar.scoring.strike_detector import StrikeDetector
from sandavar.scoring.rules import SandaScorer

# COCO Skeleton connections for visualization
SKELETON = [
    (5,6),(5,11),(6,12),(11,12), # Torso
    (5,7),(6,8),(7,9),(8,10),   # Arms
    (11,13),(12,14),(13,15),(14,16) # Legs
]

def draw_scoreboard(frame, red_pts, blue_pts):
    """Draw persistent scoreboard overlay at the top of the frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    cv2.line(frame, (w//2, 0), (w//2, 80), (255, 255, 255), 2)
    
    cv2.putText(frame, f"RED: {red_pts}", (w//4 - 50, 55), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    cv2.putText(frame, f"BLUE: {blue_pts}", (3*w//4 - 60, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)
    return frame

def draw_fighter(vis, fighter_data, color):
    """Draw bounding box, skeleton, and keypoints for a fighter."""
    if fighter_data is None:
        return
    
    box = fighter_data["box"].astype(int)
    kpts = fighter_data["kpts"]
    
    # Draw Bounding Box
    cv2.rectangle(vis, (box[0], box[1]), (box[2], box[3]), color, 2)
    
    # Draw Skeleton
    for a, b in SKELETON:
        if a < len(kpts) and b < len(kpts):
            if kpts[a, 2] > 0.3 and kpts[b, 2] > 0.3:
                pt_a = tuple(kpts[a, :2].astype(int))
                pt_b = tuple(kpts[b, :2].astype(int))
                cv2.line(vis, pt_a, pt_b, color, 2)
    
    # Draw Keypoints
    for kp in kpts:
        if kp[2] > 0.3:
            cv2.circle(vis, tuple(kp[:2].astype(int)), 3, color, -1)

def run_live_scoreboard(video_path: str, calib_path: str, model_path: str = "yolo26m-pose.pt"):
    """Main loop for the live scoreboard."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Error: Could not open video {video_path}")
        return

    # Load Calibration
    with open(calib_path) as f:
        calib = json.load(f)
    ring_pts = np.array(calib["source_points_px"], dtype=np.float32)
    H = np.array(calib["homography"])

    # Initialize Pipeline Components
    print("🧠 Loading YOLO Pose Model...")
    model = YOLO(model_path)
    
    tracker = FighterTracker()
    smoother = KeypointSmoother(dt=1/30)
    detector = StrikeDetector(homography=H, dt=1/30)
    scorer = SandaScorer(head_height_m=1.65, dt=1/30)

    print("🎬 Starting Live Scoreboard... Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
# REPLACE THE POSE ESTIMATION SECTION IN live_scoreboard.py WITH:

        # 1. Pose Estimation
        results = model(frame, verbose=False, imgsz=640, half=True)[0]

        if results.boxes is None or len(results.boxes) == 0:
            boxes = np.array([])
            kpts = np.array([])
        else:
            # Get raw outputs
            raw_boxes = results.boxes.xyxy.cpu().numpy()
            raw_kpts = results.keypoints.xyn.cpu().numpy() if results.keypoints is not None else None
            
            h_frame, w_frame = frame.shape[:2]
            
            # CRITICAL: Convert normalized keypoints to pixel coordinates
            if raw_kpts is not None and raw_kpts.max() <= 1.0:
                kpts = raw_kpts.copy()
                kpts[:, :, 0] *= w_frame  # X to pixels
                kpts[:, :, 1] *= h_frame  # Y to pixels
            else:
                kpts = raw_kpts if raw_kpts is not None else np.array([])
            
            # Boxes from YOLO are usually already in pixels when using xyxy, 
            # but verify they match frame dimensions
            if raw_boxes.max() <= 1.0:
                boxes = raw_boxes.copy()
                boxes[:, [0, 2]] *= w_frame
                boxes[:, [1, 3]] *= h_frame
            else:
                boxes = raw_boxes

        # 2. Fighter Selection
        sel = select_fighters(boxes, kpts, frame, ring_polygon=ring_pts)
        
        # 3. Identity Tracking
        tracked = tracker.update(sel)
        
        # 4. Smoothing
        red_smooth = smoother.smooth(tracked["red"]["kpts"], "red") if tracked["red"] else None
        blue_smooth = smoother.smooth(tracked["blue"]["kpts"], "blue") if tracked["blue"] else None
        
        # 5. Strike Detection & Scoring
        if red_smooth is not None and blue_smooth is not None:
            r_strike = detector.detect(red_smooth, blue_smooth, "red")
            b_strike = detector.detect(blue_smooth, red_smooth, "blue")
            
            scorer.classify_strike(r_strike, red_smooth, blue_smooth, H, 0, "red")
            scorer.classify_strike(b_strike, blue_smooth, red_smooth, H, 0, "blue")

        # 6. Visualization
        vis = frame.copy()
        draw_fighter(vis, tracked["red"], (0, 0, 255))   # Red
        draw_fighter(vis, tracked["blue"], (255, 0, 0))  # Blue
        cv2.polylines(vis, [ring_pts.astype(int)], True, (0, 255, 0), 2)
        vis = draw_scoreboard(vis, scorer.red_score, scorer.blue_score)
        
        cv2.imshow("SandaVar Live Scoreboard", vis)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_live_scoreboard(
        "data/raw_videos/mo3.f399.mp4", 
        "configs/rings/mo3.f399.json",
        "yolo26m-pose.pt"
    )