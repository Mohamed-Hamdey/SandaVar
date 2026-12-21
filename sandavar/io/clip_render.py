"""Render 2.5s evidence clips with baked overlays using FFmpeg pipe."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from sandavar.core.types import Candidate
from sandavar.pose.coco import SKELETON_EDGES


def render_clip(
    video_path: str | Path,
    candidate: Candidate,
    kpts_track: np.ndarray,  # f32[T, 2, 17, 3], indexed from shot start
    fps: float,
    out_path: str | Path,
    max_width: int = 720,
    pre_sec: float = 1.5,
    post_sec: float = 1.0,
    frame_offset: int = 0,  # absolute video frame of shot frame 0
) -> None:
    """Render a clip centered on t_contact and save as H.264 MP4."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")

    lc = round(candidate.t_contact * fps)  # contact frame, shot-local
    f_start = max(frame_offset, frame_offset + lc - round(pre_sec * fps))
    f_end = frame_offset + lc + round(post_sec * fps)
    f_contact_abs = frame_offset + lc

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w == 0 or h == 0:
        ret, first = cap.read()
        if not ret:
            raise RuntimeError("Cannot read video frames")
        h, w = first.shape[:2]

    scale = min(1.0, max_width / w)
    out_w = int(w * scale)
    out_h = int(h * scale)
    out_w = out_w if out_w % 2 == 0 else out_w - 1
    out_h = out_h if out_h % 2 == 0 else out_h - 1

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{out_w}x{out_h}",
        "-pix_fmt",
        "bgr24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.stdin is None:
        raise RuntimeError("FFmpeg stdin pipe not available")
    pipe = proc.stdin
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

    for f_idx in range(f_start, f_end):
        ret, frame = cap.read()
        if not ret:
            break
        if scale < 1.0:
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

        local = f_idx - frame_offset
        if 0 <= local < kpts_track.shape[0]:
            _draw_skeletons(frame, kpts_track[local], scale)

        label = f"{candidate.side.upper()} {candidate.technique.upper()} {candidate.zone.upper()}"
        cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        if abs(f_idx - f_contact_abs) <= 1:
            cv2.rectangle(frame, (0, 0), (out_w - 1, out_h - 1), (0, 255, 255), 4)

        try:
            pipe.write(frame.tobytes())
        except BrokenPipeError:
            break

    cap.release()
    pipe.close()
    _, stderr = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {stderr.decode('utf-8', errors='ignore')[:500]}")


def _draw_skeletons(frame: np.ndarray, kpts_frame: np.ndarray, scale: float) -> None:
    colors = [(0, 0, 255), (255, 0, 0)]
    for i, color in enumerate(colors):
        kpts = kpts_frame[i]
        for a, b in SKELETON_EDGES:
            if kpts[a, 2] > 0.3 and kpts[b, 2] > 0.3:
                pt_a = (int(kpts[a, 0] * scale), int(kpts[a, 1] * scale))
                pt_b = (int(kpts[b, 0] * scale), int(kpts[b, 1] * scale))
                cv2.line(frame, pt_a, pt_b, color, 2)
        for kp in kpts:
            if kp[2] > 0.3:
                pt = (int(kp[0] * scale), int(kp[1] * scale))
                cv2.circle(frame, pt, 3, color, -1)
