import numpy as np
from pathlib import Path

p = list(Path("data/poses").glob("*.npz"))[0]
with np.load(p) as z:
    print(f"File: {p.name}")
    print(f"  kpts shape={z['kpts'].shape}, dtype={z['kpts'].dtype}")
    print(f"  boxes shape={z['boxes'].shape}, dtype={z['boxes'].dtype}")
    print(f"  pose_backend={z['pose_backend']}")
    print(f"  imgsz={z['imgsz']}")
    print(f"  camera_id={z['camera_id']}")
    print(f"  fps={z['fps']}, width={z['width']}, height={z['height']}")
