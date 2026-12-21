"""Verify identity accuracy by sampling frames and saving annotated images."""

import json
import random
from pathlib import Path

import cv2
import numpy as np

from kfe.scene.fighters import select_fighters
from kfe.scene.tracker import FighterTracker


def verify_identity(
    shots: list[str], frames_per_shot: int = 50, out_dir: str = "data/identity_check"
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Load all available ring calibrations
    calib_dir = Path("configs/rings")
    calibs = {}
    for p in calib_dir.glob("*.json"):
        match_id = p.stem
        with open(p) as f:
            data = json.load(f)
        calibs[match_id] = np.array(data["source_points_px"], dtype=np.float32)

    total_frames = 0
    for shot_id in shots:
        pose_path = Path(f"data/poses/{shot_id}.npz")
        if not pose_path.exists():
            print(f"Skipping {shot_id}: pose not found")
            continue

        match_id = shot_id.rsplit("_s", 1)[0]
        if match_id not in calibs:
            print(f"Skipping {shot_id}: calibration not found for {match_id}")
            continue

        vid_path = Path(f"data/raw_videos/{match_id}.mp4")
        if not vid_path.exists():
            print(f"Skipping {shot_id}: video not found")
            continue

        data = np.load(pose_path)
        ring_pts = calibs[match_id]
        cap = cv2.VideoCapture(str(vid_path))
        tracker = FighterTracker()

        total_frames_in_shot = len(data["frames"])
        indices = random.sample(
            range(total_frames_in_shot), min(frames_per_shot, total_frames_in_shot)
        )

        for idx in indices:
            frame_idx = data["frames"][idx]
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue

            boxes = data["boxes"][idx]
            kpts = data["kpts"][idx]

            sel = select_fighters(boxes, kpts, frame, ring_polygon=ring_pts)
            tracked = tracker.update(sel)

            vis = frame.copy()
            if tracked["red"] is not None:
                box = tracked["red"]["box"].astype(int)
                cv2.rectangle(vis, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 3)
                cv2.putText(
                    vis,
                    f"RED ({tracked['red']['red_score']:.2f})",
                    (box[0], box[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
            if tracked["blue"] is not None:
                box = tracked["blue"]["box"].astype(int)
                cv2.rectangle(vis, (box[0], box[1]), (box[2], box[3]), (255, 0, 0), 3)
                cv2.putText(
                    vis,
                    f"BLUE ({tracked['blue']['blue_score']:.2f})",
                    (box[0], box[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 0, 0),
                    2,
                )

            cv2.imwrite(str(out_path / f"{shot_id}_f{frame_idx}.jpg"), vis)
            total_frames += 1

        cap.release()
        print(f"Processed {shot_id}")

    print(f"\n✅ Saved {total_frames} annotated frames to {out_dir}")
    print("Please review the images and count how many have incorrect Red/Blue assignments.")
    print("Record the error rate in docs/decisions.md")


if __name__ == "__main__":
    # Update this list based on your actual data/poses directory
    shots_to_test = [
        "mo1.f137_s001",
        "mo1.f137_s050",
        "mo3.f399_s001",
        "mo3.f399_s155",
        "mo8.f399_s000",
        "mo8.f399_s088",
    ]
    verify_identity(shots_to_test)
