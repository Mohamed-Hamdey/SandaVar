"""S6.4: Visual validation of takedown and ring-out candidates."""
import numpy as np
import cv2
import csv
import random
from pathlib import Path

# COCO 17 keypoints skeleton limbs (0-indexed)
LIMBS = [
    (0, 1), (0, 2), (1, 3), (2, 4),          # Head
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), # Arms
    (5, 11), (6, 12), (11, 12),              # Torso
    (11, 13), (13, 15), (12, 14), (14, 16)   # Legs
]

def draw_skeleton(frame, kpts, color):
    """Draw COCO skeleton on frame."""
    for (i, j) in LIMBS:
        if kpts[i, 2] > 0.3 and kpts[j, 2] > 0.3:
            pt1 = (int(kpts[i, 0]), int(kpts[i, 1]))
            pt2 = (int(kpts[j, 0]), int(kpts[j, 1]))
            cv2.line(frame, pt1, pt2, color, 2)
    for i in range(17):
        if kpts[i, 2] > 0.3:
            pt = (int(kpts[i, 0]), int(kpts[i, 1]))
            cv2.circle(frame, pt, 4, color, -1)

def main():
    events = np.load("data/candidates/physics_events.npy")
    videos_dir = Path("data/raw_videos")
    tracks_dir = Path("data/tracks")
    out_dir = Path("docs/validation")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Separate by class
    takedowns = [e for e in events if str(e['cls']) == 'takedown']
    ringouts = [e for e in events if str(e['cls']) == 'ring_out']

    # Sample 20 takedowns, all ringouts
    random.seed(42)
    sample_takedowns = random.sample(takedowns, min(20, len(takedowns)))
    sample_events = sample_takedowns + list(ringouts)
    
    print(f"Validating {len(sample_events)} events ({len(sample_takedowns)} takedowns, {len(ringouts)} ring-outs)...")

    checklist = []
    
    for idx, ev in enumerate(sample_events):
        shot_id = str(ev['shot_id'])
        match_id = shot_id.rsplit('_s', 1)[0]
        frame_idx = int(ev['frame_idx'])
        side = str(ev['side'])
        cls = str(ev['cls'])
        side_idx = 0 if side == 'red' else 1
        
        # Colors: Red for red side, Blue for blue side
        color = (0, 0, 255) if side == 'red' else (255, 0, 0)
        
        # Load track
        track_path = tracks_dir / f"{shot_id}.npz"
        if not track_path.exists(): continue
        
        with np.load(track_path) as z:
            kpts = z['kpts']
            valid = z['valid']
            fps = float(z['fps'])
            
        T = kpts.shape[0]
        
        # Frames to extract: t-15, t, t+15
        offsets = [-15, 0, 15]
        labels = ["PRE", "EVENT", "POST"]
        frames_grid = []
        
        # Try to open video
        video_path = videos_dir / f"{match_id}.mp4"
        cap = cv2.VideoCapture(str(video_path)) if video_path.exists() else None
        
        for offset, label in zip(offsets, labels):
            t = max(0, min(T - 1, frame_idx + offset))
            
            # Get background frame
            if cap is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, t)
                ret, bg_frame = cap.read()
                if not ret:
                    bg_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            else:
                bg_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            
            # Resize for grid
            h, w = bg_frame.shape[:2]
            scale = 360 / h
            bg_frame = cv2.resize(bg_frame, (int(w * scale), 360))
            
            # Draw skeleton
            if valid[t, side_idx]:
                # Scale keypoints
                k = kpts[t, side_idx].copy()
                k[:, 0] *= scale
                k[:, 1] *= scale
                draw_skeleton(bg_frame, k, color)
            
            # Add label
            cv2.putText(bg_frame, f"{label} (f={t})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            frames_grid.append(bg_frame)
            
        if cap is not None:
            cap.release()
            
        # Ensure all frames in grid have same width (pad if necessary)
        max_w = max(f.shape[1] for f in frames_grid)
        for i in range(len(frames_grid)):
            h, w, c = frames_grid[i].shape
            if w < max_w:
                pad = np.zeros((h, max_w - w, c), dtype=np.uint8)
                frames_grid[i] = np.hstack([frames_grid[i], pad])
                
        # Combine horizontally
        grid = np.hstack(frames_grid)
        
        # Add top banner with event info
        banner = np.zeros((40, grid.shape[1], 3), dtype=np.uint8)
        info_text = f"ID:{idx} | {shot_id} | {cls.upper()} | {side.upper()} | Frame:{frame_idx}"
        cv2.putText(banner, info_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        final_img = np.vstack([banner, grid])
        
        # Save image
        img_name = f"{idx:03d}_{shot_id}_{cls}_{side}.jpg"
        img_path = out_dir / img_name
        cv2.imwrite(str(img_path), final_img)
        
        checklist.append({
            'idx': idx,
            'shot_id': shot_id,
            'frame': frame_idx,
            'side': side,
            'cls': cls,
            'image_file': img_name,
            'is_true_event': '' # Leave blank for human to fill (1 or 0)
        })
        
        if (idx + 1) % 10 == 0:
            print(f"  Processed {idx + 1}/{len(sample_events)}...")

    # Save CSV checklist
    csv_path = out_dir / "checklist.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=checklist[0].keys())
        writer.writeheader()
        writer.writerows(checklist)
        
    print(f"\nDone! Saved {len(sample_events)} images to {out_dir}/")
    print(f"Checklist saved to {csv_path}")
    print("Next step: Open the images, review them, and fill in the 'is_true_event' column in the CSV with 1 (true) or 0 (false).")

if __name__ == "__main__":
    main()
