"""Footage inventory + gap against Plan B S1.1 (D3)."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

TARGET_MIN_LO, TARGET_MIN_HI = 90.0, 120.0
TARGET_MATCHES, TARGET_CAMERAS = 8, 3


def probe(video: Path) -> tuple[float, float]:
    cap = cv2.VideoCapture(str(video))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
    n = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, (n / fps / 60.0 if fps > 0 else 0.0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--poses", type=Path, default=Path("data/poses"))
    p.add_argument("--videos", type=Path, default=Path("data/raw_videos"))
    p.add_argument("--cameras", type=Path, default=Path("configs/cameras.json"))
    p.add_argument("--out", type=Path, default=Path("docs/results/footage_inventory.md"))
    a = p.parse_args()

    cams: dict[str, str] = (
        json.loads(a.cameras.read_text(encoding="utf-8")) if a.cameras.exists() else {}
    )
    shots: dict[str, int] = defaultdict(int)
    backend: dict[str, str] = {}
    for f in sorted(a.poses.glob("*.npz")):
        m = f.stem.rsplit("_s", 1)[0]
        shots[m] += 1
        if m not in backend:
            with np.load(f) as z:
                backend[m] = str(z["pose_backend"]) if "pose_backend" in z else "UNRECORDED"

    rows, total = [], 0.0
    for m in sorted(shots):
        fps, mins = probe(a.videos / f"{m}.mp4")
        total += mins
        cam = cams.get(m, "UNCALIBRATED")
        rows.append(f"| {m} | {cam} | {mins:.1f} | {shots[m]} | {fps:.2f} | {backend[m]} | yes |")

    cameras = {r.split("|")[2].strip() for r in rows} - {"UNCALIBRATED"}
    gap_min = max(0.0, TARGET_MIN_LO - total)
    gap_match = max(0, TARGET_MATCHES - len(rows))
    gap_cam = max(0, TARGET_CAMERAS - len(cameras))

    text = "\n".join([
        "# Footage inventory (S1.1 / D3)", "",
        "| match_id | camera_id | minutes | shots | fps | pose backend | split-eligible |",
        "|---|---|---|---|---|---|---|", *rows, "",
        f"- total minutes: **{total:.1f}** (target {TARGET_MIN_LO:.0f}-{TARGET_MIN_HI:.0f})",
        f"- matches: **{len(rows)}** (target >= {TARGET_MATCHES})",
        f"- distinct calibrated cameras: **{len(cameras)}** (target >= {TARGET_CAMERAS})",
        f"- GAP: **+{gap_min:.1f} min, +{gap_match} matches, +{gap_cam} cameras**",
        "- `UNCALIBRATED` camera_id means no entry in configs/cameras.json.",
    ])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
