"""Parallel candidate + clip generation across shots (CPU-only)."""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from sandavar.config import PipelineConfig
from sandavar.io.config_io import load_config
from tools.generate_candidates import (
    CLIPS_DIR,
    CONFIG_PATH,
    OUT_JSON,
    POSES_DIR,
    process_shot,
)

TEST_MATCHES = {"mo1.f137", "mo3.f399", "mo8.f399"} # 


def _work(args: tuple[str, dict]) -> list[dict]:
    """Worker: process one shot in a separate process."""
    pose_str, cfg_dict = args
    cfg = PipelineConfig.model_validate(cfg_dict)
    return process_shot(Path(pose_str), cfg)


if __name__ == "__main__":
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config(CONFIG_PATH)
    cfg_dict = cfg.model_dump()

    pose_files = sorted(POSES_DIR.glob("*.npz"))
    test_poses = [p for p in pose_files if p.stem.rsplit("_s", 1)[0] in TEST_MATCHES]
    workers = min(12, os.cpu_count() or 4)
    print(f"🔥 Parallel processing {len(test_poses)} TEST shots on {workers} workers...")

    all_cands: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_work, (str(p), cfg_dict)): p.stem for p in test_poses}
        for fut in as_completed(futs):
            stem = futs[fut]
            try:
                cands = fut.result()
            except Exception as e:
                print(f"⚠️  {stem} failed: {e}")
                continue
            all_cands.extend(cands)
            print(f"✅ {stem}: {len(cands)} candidates")

    all_cands.sort(key=lambda c: c["cand_id"])
    with open(OUT_JSON, "w") as f:
        json.dump(all_cands, f, indent=2)
    print(f"\n🎉 Done! {len(all_cands)} test candidates saved to {OUT_JSON}")