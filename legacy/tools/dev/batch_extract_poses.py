"""Batch pose extraction for all matches (S1.3)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

def extract_video(video_path: Path, out_path: Path, model: YOLO, camera_id: str, backend: str, imgsz: int) -> None:
    if out_path.exists():
        print(f"SKIP {video_path.name} (exists)")
        return
    
    print(f"EXTRACT {video_path.name}...")
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    boxes_list, kpts_list, conf_list = [], [], []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame, verbose=False, imgsz=imgsz)
        res = results[0]
        
        b = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4), dtype=np.float32)
        k = res.keypoints.xyn.cpu().numpy() if res.keypoints is not None else np.zeros((0, 17, 2), dtype=np.float32)
        c = res.keypoints.conf.cpu().numpy() if res.keypoints is not None else np.zeros((0, 17), dtype=np.float32)
        
        # Convert normalized keypoints back to pixels for the cache
        k_px = k * np.array([width, height])
        
        boxes_list.append(b.astype(np.float32))
        kpts_list.append(k_px.astype(np.float32))
        conf_list.append(c.astype(np.float32))
        
    cap.release()
    
    # Pad to max boxes per frame if necessary, or just save as object array. 
    # For simplicity in this legacy bridge, we save as lists of arrays.
    np.savez(
        out_path,
        boxes=np.array(boxes_list, dtype=object),
        kpts=np.array(kpts_list, dtype=object),
        conf=np.array(conf_list, dtype=object),
        fps=np.float32(fps),
        width=np.int32(width),
        height=np.int32(height),
        camera_id=np.str_(camera_id),
        pose_backend=np.str_(backend),
        imgsz=np.int32(imgsz)
    )
    print(f"  -> Saved {out_path.name} ({len(boxes_list)} frames)")

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--videos", type=Path, default=Path("data/raw_videos"))
    p.add_argument("--out", type=Path, default=Path("data/poses"))
    p.add_argument("--config", type=Path, default=Path("configs/perception.yaml"))
    p.add_argument("--cameras", type=Path, default=Path("configs/cameras.json"))
    args = p.parse_args()

    import yaml
    cfg = yaml.safe_load(args.config.read_text())
    cams = json.loads(args.cameras.read_text()) if args.cameras.exists() else {}
    
    model = YOLO(f"{cfg['pose_backend']}.pt")
    args.out.mkdir(parents=True, exist_ok=True)
    
    for vid in sorted(args.videos.glob("*.mp4")):
        vid_id = vid.stem
        cam_id = cams.get(vid_id, "unknown")
        extract_video(vid, args.out / f"{vid_id}.npz", model, cam_id, cfg['pose_backend'], cfg['imgsz'])

if __name__ == "__main__":
    main()
