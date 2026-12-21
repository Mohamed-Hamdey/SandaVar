"""Batch score all cached pose files."""
import cv2
import numpy as np
import json
import csv
from pathlib import Path
from sandavar.scene.fighters import select_fighters
from sandavar.scene.tracker import FighterTracker
from sandavar.scene.smoothing import KeypointSmoother
from sandavar.scoring.strike_detector import StrikeDetector
from sandavar.scoring.rules import SandaScorer


def process_shot(pose_path: Path, video_dir: Path, calib_dir: Path, out_dir: Path):
    shot_id = pose_path.stem
    
    # RESUME CHECK: Must be FIRST to avoid wasting compute
    out_path = out_dir / f"{shot_id}.json"
    if out_path.exists():
        return None  # Signal to skip without reprocessing
    
    # Derive base name (e.g., "mo1.f137_s001" -> "mo1.f137")
    base_name = shot_id.rsplit('_s', 1)[0]
    
    vid_path = video_dir / f"{base_name}.mp4"
    calib_path = calib_dir / f"{base_name}.json"
    
    # SAFETY CHECK: Verify files exist before processing
    if not vid_path.exists():
        print(f"   ⚠️  SKIP {shot_id}: Video not found ({vid_path})")
        return None
    if not calib_path.exists():
        print(f"   ⚠️  SKIP {shot_id}: Calibration not found ({calib_path})")
        return None
    
    # SAFETY CHECK: Validate JSON before loading
    try:
        with open(calib_path) as f:
            content = f.read().strip()
            if not content:
                raise ValueError("Empty calibration file")
            calib = json.loads(content)
        H = np.array(calib["homography"])
        ring_pts = np.array(calib["source_points_px"], dtype=np.float32)
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        print(f"   ❌ SKIP {shot_id}: Invalid calibration JSON ({e})")
        return None
    
    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        print(f"   ❌ SKIP {shot_id}: Cannot open video")
        return None
    
    tracker = FighterTracker()
    smoother = KeypointSmoother(dt=1/30)
    detector = StrikeDetector(homography=H, dt=1/30)
    scorer = SandaScorer(head_height_m=1.65, dt=1/30)
    
    data = np.load(pose_path)
    for fi in range(len(data["frames"])):
        frame_idx = data["frames"][fi]
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
        
        sel = select_fighters(
            data["boxes"][fi], 
            data["kpts"][fi], 
            frame, 
            ring_polygon=ring_pts
        )
        tracked = tracker.update(sel)
        
        red_s = smoother.smooth(tracked["red"]["kpts"], "red") if tracked["red"] else None
        blue_s = smoother.smooth(tracked["blue"]["kpts"], "blue") if tracked["blue"] else None
        
        if red_s is not None and blue_s is not None:
            r_strike = detector.detect(red_s, blue_s, "red")
            b_strike = detector.detect(blue_s, red_s, "blue")
            
            scorer.classify_strike(r_strike, red_s, blue_s, H, fi, "red")
            scorer.classify_strike(b_strike, blue_s, red_s, H, fi, "blue")
    
    cap.release()
    
    # Convert ScoreEvents to serializable dicts
    serializable_events = []
    for evt in scorer.score_log:
        serializable_events.append({
            "timestamp_frame": evt.timestamp_frame,
            "fighter": evt.fighter,
            "score_type": evt.score_type.name,
            "confidence": evt.confidence,
            "details": evt.details
        })
    # ADD INSIDE process_shot(), RIGHT BEFORE out_path.parent.mkdir(...)
    MAX_EVENTS_PER_SHOT = 30
    if len(serializable_events) > MAX_EVENTS_PER_SHOT:
        print(f"   ⚠️  {shot_id}: {len(serializable_events)} events exceeds cap. Keeping top-{MAX_EVENTS_PER_SHOT} by confidence.")
        serializable_events.sort(key=lambda x: x['confidence'], reverse=True)
        serializable_events = serializable_events[:MAX_EVENTS_PER_SHOT]
        
        # Recalculate points from truncated list
        scorer.red_score = sum(1 for e in serializable_events if e['fighter']=='red' and 'punch' in e['score_type']) + \
                        sum(2 for e in serializable_events if e['fighter']=='red' and 'kick' in e['score_type'])
        scorer.blue_score = sum(1 for e in serializable_events if e['fighter']=='blue' and 'punch' in e['score_type']) + \
                            sum(2 for e in serializable_events if e['fighter']=='blue' and 'kick' in e['score_type'])
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({"shot_id": shot_id, "events": serializable_events}, f, indent=2)
    
    return {
        "shot_id": shot_id,
        "total_events": len(serializable_events),
        "red_pts": scorer.red_score,
        "blue_pts": scorer.blue_score
    }


if __name__ == "__main__":
    pose_dir = Path("data/poses")
    results = []
    
    print(f"🔍 Found {len(list(pose_dir.glob('*.npz')))} pose files\n")
    
    for p in sorted(pose_dir.glob("*.npz")):
        shot_id = p.stem  # DEFINE shot_id HERE for the else block
        print(f"🔄 Processing {shot_id}...")
        res = process_shot(
            p, 
            Path("data/raw_videos"), 
            Path("configs/rings"), 
            Path("data/auto_scores")
        )
        
        if res is not None:
            results.append(res)
            print(f"   ✅ {res['red_pts']} - {res['blue_pts']} ({res['total_events']} events)")
        else:
            # Check if it was skipped due to existing file or missing resources
            out_path = Path("data/auto_scores") / f"{shot_id}.json"
            if out_path.exists():
                print(f"   ⏭️  Already processed, skipping {shot_id}")
            # Else: skip message already printed inside process_shot
    
    # Save summary CSV
    if results:
        with open("data/auto_scores/summary.csv", 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=["shot_id", "total_events", "red_pts", "blue_pts"])
            writer.writeheader()
            writer.writerows(results)
        print(f"\n📊 Batch complete: {len(results)} shots processed")
        print(f"💾 Summary saved to data/auto_scores/summary.csv")
    else:
        print("\n❌ No shots were successfully processed")