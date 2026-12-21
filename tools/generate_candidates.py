"""Offline pipeline: generate candidates and bake evidence clips."""

import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

from kfe.core.types import FighterTrack
from kfe.events.candidates import find_candidates
from kfe.features.geometry import body_scale
from kfe.io.clip_render import render_clip
from kfe.io.config_io import load_config
from kfe.scene.fighters import select_fighters
from kfe.scene.smoothing import KeypointSmoother
from kfe.scene.tracker import FighterTracker

CONFIG_PATH = Path("configs/pipeline.yaml")
POSES_DIR = Path("data/poses")
VIDEOS_DIR = Path("data/raw_videos")
CALIB_DIR = Path("configs/rings")
CLIPS_DIR = Path("data/clips")
OUT_JSON = Path("data/candidates.json")
TRACKS_DIR = Path("data/tracks")
TRACKS_DIR.mkdir(parents=True, exist_ok=True)

# Bump this number whenever you change fighters.py or selection logic
TRACK_VERSION = 4


def process_shot(pose_path: Path, cfg) -> list[dict]:
    shot_id = pose_path.stem
    match_id = shot_id.rsplit("_s", 1)[0]

    vid_path = VIDEOS_DIR / f"{match_id}.mp4"
    calib_path = CALIB_DIR / f"{match_id}.json"

    if not vid_path.exists() or not calib_path.exists():
        print(f"⏭️  Skipping {shot_id} (missing video or calib)")
        return []

    with open(calib_path) as f:
        ring_pts = np.array(json.load(f)["source_points_px"], dtype=np.float32)

    data = np.load(pose_path)
    fps = float(data["fps"]) if "fps" in data else 30.0

    # --- TRACK CACHE WITH VERSIONING ---
    track_cache_path = TRACKS_DIR / f"{shot_id}.npz"
    use_cache = False

    if track_cache_path.exists():
        cache = np.load(track_cache_path)
        try:
            if "version" in cache and int(cache["version"]) == TRACK_VERSION:
                print(f"⚡ Loading cached track for {shot_id}")
                kpts_track = cache["kpts"]
                valid_track = cache["valid"]
                body_scale_track = cache["body_scale"]
                T = kpts_track.shape[0]
                use_cache = True
        finally:
            cache.close()  # CRITICAL: Release file lock on Windows

    if not use_cache:
        print(f"🏃 Computing track for {shot_id}")
        cap = cv2.VideoCapture(str(vid_path))
        tracker = FighterTracker()
        smoother = KeypointSmoother(dt=1 / fps)

        T = len(data["frames"])
        kpts_track = np.zeros((T, 2, 17, 3), dtype=np.float32)
        valid_track = np.zeros((T, 2), dtype=bool)
        body_scale_track = np.zeros((T, 2), dtype=np.float32)

        for i, frame_idx in enumerate(data["frames"]):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ret, frame = cap.read()
            if not ret:
                continue

            sel = select_fighters(data["boxes"][i], data["kpts"][i], frame, ring_polygon=ring_pts)
            tracked = tracker.update(sel)

            for side_idx, side in enumerate(["red", "blue"]):
                fighter = tracked.get(side)
                if fighter is not None:
                    smoothed = smoother.smooth(fighter["kpts"], side)
                    kpts_track[i, side_idx] = smoothed
                    valid_track[i, side_idx] = True
                    body_scale_track[i, side_idx] = body_scale(smoothed)

        cap.release()

        # Windows-safe save: write to temp file then atomically replace
        try:
            fd, tmp_path = tempfile.mkstemp(dir=TRACKS_DIR, suffix=".npz")
            os.close(fd)
            np.savez(
                tmp_path,
                kpts=kpts_track,
                valid=valid_track,
                body_scale=body_scale_track,
                version=TRACK_VERSION,
            )
            os.replace(tmp_path, track_cache_path)
        except Exception as e:
            print(f"⚠️  Cache save failed for {shot_id}: {e}")
    # --- END TRACK CACHE ---

    track = FighterTrack(
        shot_id=shot_id,
        kpts=kpts_track,
        valid=valid_track,
        ring_xy=np.zeros((T, 2, 2), dtype=np.float32),
        body_scale=body_scale_track,
        fps=fps,
        camera_id="cam",
    )

    cands = find_candidates(track, cfg)
    print(f"{shot_id}: {len(cands)} candidates found")

    out_dicts = []
    for c in cands:
        clip_path = CLIPS_DIR / f"{c.cand_id}.mp4"
        if not clip_path.exists() or clip_path.stat().st_size < 2048:
            try:
                render_clip(
                    vid_path,
                    c,
                    kpts_track,
                    fps,
                    clip_path,
                    frame_offset=int(data["frames"][0]),
                )
            except Exception as e:
                print(f"Clip render failed for {c.cand_id}: {e}")
                continue

        out_dicts.append(
            {
                "cand_id": c.cand_id,
                "shot_id": c.shot_id,
                "match_id": c.match_id,
                "t_peak": float(c.t_peak),
                "t_contact": float(c.t_contact),
                "side": c.side,
                "limb": c.limb,
                "technique": c.technique,
                "zone": c.zone,
                "clinch": bool(c.clinch),
                "clip_path": str(clip_path),
            }
        )

    return out_dicts


if __name__ == "__main__":
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config(CONFIG_PATH)

    # STRICT FILTER: Only process Test matches for Day 1 labeling
    TEST_MATCHES = {"mo1.f137", "mo3.f399", "mo8.f399"}

    all_cands = []
    pose_files = sorted(POSES_DIR.glob("*.npz"))

    # Filter to test matches only
    test_poses = [p for p in pose_files if p.stem.rsplit("_s", 1)[0] in TEST_MATCHES]
    print(
        f"🔍 Processing {len(test_poses)} TEST shots (skipping {len(pose_files) - len(test_poses)} train/val shots)..."
    )

    for p in test_poses:
        all_cands.extend(process_shot(p, cfg))

    with open(OUT_JSON, "w") as f:
        json.dump(all_cands, f, indent=2)

    print(f"\n🎉 Done! Generated {len(all_cands)} test candidates and clips.")
