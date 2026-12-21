"""QC contact sheets: eyeball clip correctness in seconds."""

import json
import random
from pathlib import Path

import cv2
import numpy as np

OUT = Path("data/qc")


def tile(clip_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(clip_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n < 5:
        print(f"⚠️  {clip_path.name}: only {n} frames (truncated?)")
    frames = []
    for idx in (0, max(1, int(n * 0.6)), n - 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, fr = cap.read()
        if ret:
            if float(fr.mean()) < 10:
                print(f"⚠️  {clip_path.name}: frame {idx} is black")
            frames.append(cv2.resize(fr, (360, 202)))
    cap.release()
    while len(frames) < 3:
        frames.append(np.zeros((202, 360, 3), np.uint8))
    return np.hstack(frames)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cands = json.load(open("data/candidates.json"))
    if not cands:
        print("No candidates to QC!")
        exit()
    random.seed(0)
    sample = random.sample(cands, min(12, len(cands)))
    for k in range(0, len(sample), 4):
        rows = [tile(Path(c["clip_path"])) for c in sample[k : k + 4]]
        path = OUT / f"qc_{k // 4:02d}.jpg"
        cv2.imwrite(str(path), np.vstack(rows))
        print("wrote", path)
