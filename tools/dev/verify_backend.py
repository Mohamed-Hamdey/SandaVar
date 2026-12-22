"""Backend Verification: yolo26m vs stored yolo26n (Fixed for variable persons)."""
import numpy as np
from ultralytics import YOLO
import cv2
from pathlib import Path

# 1. Load stored cache
stored_path = 'data/poses/mo1.f137_s001.npz'
if not Path(stored_path).exists():
    print(f"ERROR: {stored_path} not found.")
    exit(1)

stored = np.load(stored_path)
stored_kpts = stored['kpts']  # [T, P_stored, 17, 3]
stored_fps = float(stored['fps'])
T_stored, P_stored = stored_kpts.shape[:2]
print(f'Stored: {stored_kpts.shape}, fps={stored_fps}, backend={stored.get("pose_backend", "unknown")}')

# 2. Re-extract with TRUE config (yolo26m)
try:
    model = YOLO('yolo26m-pose.pt')
except Exception as e:
    print(f'ERROR loading yolo26m: {e}')
    exit(1)

video_path = 'data/raw_videos/mo1.f137.mp4'
if not Path(video_path).exists():
    print(f"ERROR: {video_path} not found.")
    exit(1)

cap = cv2.VideoCapture(str(video_path))

# mo1.f137_s001 spans 0.96s to 6.68s
start_frame = int(0.96 * stored_fps)
end_frame = int(6.68 * stored_fps)
cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

reextracted_list = []
frame_idx = start_frame
while frame_idx < end_frame and cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    results = model(frame, imgsz=640, verbose=False)[0]
    if results.keypoints is not None:
        kpts = results.keypoints.data.cpu().numpy()  # [N_detected, 17, 3]
        reextracted_list.append(kpts)
    else:
        reextracted_list.append(np.zeros((0, 17, 3)))
    
    frame_idx += 1

cap.release()

if not reextracted_list:
    print('ERROR: Re-extraction failed.')
    exit(1)

# 3. Pad to match stored shape [T, P_stored, 17, 3]
T_new = len(reextracted_list)
# Use min length to avoid index errors if counts differ slightly
min_T = min(T_stored, T_new)

re_kpts_padded = np.zeros((min_T, P_stored, 17, 3), dtype=np.float32)

for t in range(min_T):
    kpts = reextracted_list[t]
    N_det = kpts.shape[0]
    if N_det > 0:
        # Copy detected persons up to P_stored
        copy_count = min(N_det, P_stored)
        re_kpts_padded[t, :copy_count] = kpts[:copy_count]
    # Rest remains zeros (invalid)

print(f'Re-extracted (padded): {re_kpts_padded.shape}')

# 4. Compare
valid_frames = 0
total_diff = 0.0
max_diff = 0.0

# Compare first 10 frames
check_frames = min(10, min_T)

for t in range(check_frames):
    # Check if both have at least 1 person with valid confidence
    s_pts = stored_kpts[t, 0, :, :]  # First person in stored
    r_pts = re_kpts_padded[t, 0, :, :]  # First person in re-extracted
    
    # Mask for visible keypoints (conf > 0.1)
    s_mask = s_pts[:, 2] > 0.1
    r_mask = r_pts[:, 2] > 0.1
    mask = s_mask & r_mask
    
    if mask.sum() > 0:
        diff = np.abs(s_pts[mask, :2] - r_pts[mask, :2])
        total_diff += diff.mean()
        max_diff = max(max_diff, diff.max())
        valid_frames += 1

if valid_frames == 0:
    print('No valid keypoints to compare (likely no overlap in detected persons).')
else:
    avg_diff = total_diff / valid_frames
    print(f'\nComparison (first {check_frames} frames, person 0):')
    print(f'  Mean keypoint difference (pixels): {avg_diff:.4f}')
    print(f'  Max keypoint difference (pixels): {max_diff:.4f}')
    
    if avg_diff < 1.0:
        print('\n✅ MATCH: Stored cache is consistent with yolo26m.')
        print('   The stamped "yolo26n" was likely a labeling error; values match yolo26m.')
        print('   ACTION: Keep existing cache. Update metadata if needed.')
    elif avg_diff < 5.0:
        print('\n⚠️ PARTIAL MATCH: Moderate difference.')
        print('   Might be NMS or quantization. Review visually if critical.')
    else:
        print('\n❌ MISMATCH: Stored cache does NOT match yolo26m.')
        print('   Conclusion: Cache was extracted with yolo26n (as stamped).')
        print('   ACTION: Decide whether to trust yolo26n or re-extract all with yolo26m.')
