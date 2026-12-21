"""Test full QC renderer on mo1 shot."""
import cv2
import numpy as np
from pathlib import Path
from sandavar.ui.qc_renderer import QCRRenderer

pose_path = Path("data/poses/mo1.f137_s001.npz")
data = np.load(pose_path)

vid_path = Path("data/raw_videos/mo1.f137.mp4")
cap = cv2.VideoCapture(str(vid_path))

renderer = QCRRenderer("configs/rings/mo1.f137.json")

# Process 120 frames (~4 seconds)
out_frames = []
for fi in range(min(120, len(data["frames"]))):
    frame_idx = data["frames"][fi]
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if not ret:
        break
    
    vis = renderer.render(frame, data["boxes"][fi], data["kpts"][fi])
    out_frames.append(vis)

cap.release()

# Save key frames
out_dir = Path("data/qc_render_test")
out_dir.mkdir(exist_ok=True)
for idx, name in [(0,"start"), (60,"mid"), (-1,"end")]:
    cv2.imwrite(str(out_dir / f"mo1_qc_{name}.jpg"), out_frames[idx])

print(f"✅ Saved QC render frames to {out_dir}")
print("Check: Green skeletons, world coord labels, ring polygon")