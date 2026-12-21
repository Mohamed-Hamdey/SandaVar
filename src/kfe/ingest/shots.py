"""Split downloaded match videos into stable wide shots using PySceneDetect."""

import argparse
import csv
from pathlib import Path

from scenedetect import SceneManager, open_video
from scenedetect.detectors import ContentDetector


def split_video(video_path: Path, threshold: float = 27.0) -> list[dict]:
    """Detect scene changes and return shot metadata."""
    video = open_video(str(video_path))
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold))
    scene_manager.detect_scenes(video)
    scene_list = scene_manager.get_scene_list()

    shots = []
    for i, (start, end) in enumerate(scene_list):
        shot_id = f"{video_path.stem}_s{i:03d}"
        shots.append(
            {
                "shot_id": shot_id,
                "source": video_path.name,
                "start_sec": round(start.get_seconds(), 2),
                "end_sec": round(end.get_seconds(), 2),
                "duration_sec": round((end - start).get_seconds(), 2),
            }
        )
    return shots


def main():
    parser = argparse.ArgumentParser(description="Split videos into shots")
    parser.add_argument("--in", dest="in_dir", default="data/raw_videos")
    parser.add_argument("--out", dest="out_csv", default="data/shots.csv")
    parser.add_argument("--threshold", type=float, default=27.0)
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    all_shots = []

    for vid in sorted(in_dir.glob("mo*.mp4")):
        print(f"🎬 Detecting scenes in {vid.name}...")
        shots = split_video(vid, threshold=args.threshold)
        all_shots.extend(shots)
        print(f"   → {len(shots)} shots found")

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["shot_id", "source", "start_sec", "end_sec", "duration_sec"]
        )
        writer.writeheader()
        writer.writerows(all_shots)

    total_dur = sum(s["duration_sec"] for s in all_shots)
    print(f"\n✅ {len(all_shots)} shots saved to {out_path}")
    print(f"⏱️  Total duration: {total_dur / 60:.1f} min")


if __name__ == "__main__":
    main()
