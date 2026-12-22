"""Pose backend benchmark: compare YOLO26-pose n, s, m (S1.2).

Tests FPS and keypoint dropout rate on a representative video.
Dropout = frames where we don't detect 2 fighters with >= 13 confident keypoints.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

FRAMES_TO_TEST = 300
CONF_THRESHOLD = 0.5

def benchmark(video: Path, model_name: str) -> dict:
    print(f"\nBenchmarking {model_name} on {video.name}...")
    model = YOLO(model_name)
    cap = cv2.VideoCapture(str(video))
    
    # Warmup
    for _ in range(10):
        ret, frame = cap.read()
        if not ret: break
        model(frame, verbose=False)
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    start = time.time()
    dropout_frames = 0
    total_frames = 0
    
    for _ in range(FRAMES_TO_TEST):
        ret, frame = cap.read()
        if not ret: break
        results = model(frame, verbose=False)
        total_frames += 1
        
        kpts = results[0].keypoints
        if kpts is None or len(results[0].boxes) < 2:
            dropout_frames += 1
        else:
            # Check confidence of top 2 detected fighters
            # kpts.conf shape: [num_boxes, 17]
            top2_conf = kpts.conf[0][:2] 
            # If either fighter has more than 4 keypoints below confidence threshold, count as dropout
            if top2_conf.shape[0] < 2 or (top2_conf < CONF_THRESHOLD).sum() > 4:
                dropout_frames += 1
                
    elapsed = time.time() - start
    fps = total_frames / elapsed if elapsed > 0 else 0.0
    dropout_rate = dropout_frames / total_frames if total_frames > 0 else 1.0
    
    print(f"  -> {fps:.1f} FPS | {dropout_rate*100:.1f}% dropout ({dropout_frames}/{total_frames})")
    cap.release()
    return {"model": model_name, "fps": fps, "dropout": dropout_rate}

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, default=Path("data/raw_videos/mo8.f399.mp4"))
    p.add_argument("--frames", type=int, default=FRAMES_TO_TEST)
    args = p.parse_args()

    if not args.video.exists():
        raise FileNotFoundError(f"Video not found: {args.video}. Check data/raw_videos/")

    models = ["yolo26n-pose.pt", "yolo26s-pose.pt", "yolo26m-pose.pt"]
    results = []
    for m in models:
        res = benchmark(args.video, m)
        results.append(res)

    print("\n=== SUMMARY ===")
    for r in results:
        status = "PASS" if r["dropout"] <= 0.10 else "FAIL"
        print(f"{r['model']:<18} {r['fps']:>5.1f} FPS  |  {r['dropout']*100:>5.1f}% dropout  [{status}]")

if __name__ == "__main__":
    main()