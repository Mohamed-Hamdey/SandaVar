"""Re-render clips that are missing or too small (corrupt stubs)."""

import json
from pathlib import Path

from tools.generate_candidates import CONFIG_PATH, POSES_DIR, process_shot

from kfe.io.config_io import load_config

if __name__ == "__main__":
    cands = json.load(open("data/candidates.json"))
    broken = sorted(
        {
            c["shot_id"]
            for c in cands
            if not Path(c["clip_path"]).exists() or Path(c["clip_path"]).stat().st_size < 2048
        }
    )
    print(f"🔧 Repairing clips for {len(broken)} shots: {broken}")
    cfg = load_config(CONFIG_PATH)
    for shot in broken:
        process_shot(POSES_DIR / f"{shot}.npz", cfg)
    print("✅ Repair complete. Refresh the labeler.")
