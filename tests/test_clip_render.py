import cv2
import numpy as np
from sandavar.core.types import Candidate
from sandavar.io.clip_render import render_clip


def test_render_clip(tmp_path) -> None:
    vid_path = tmp_path / "test.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[reportAttributeAccessIssue]
    out = cv2.VideoWriter(str(vid_path), fourcc, 30.0, (320, 240))
    for _ in range(60):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        out.write(frame)
    out.release()

    cand = Candidate(
        cand_id="test_001",
        shot_id="test",
        match_id="test",
        t_peak=1.0,
        t_contact=1.0,
        side="red",
        limb="l_wrist",
        technique="punch",
        zone="torso",
        clinch=False,
    )
    kpts = np.zeros((60, 2, 17, 3), dtype=np.float32)

    out_path = tmp_path / "out.mp4"
    render_clip(vid_path, cand, kpts, 30.0, out_path)

    assert out_path.exists()
    assert out_path.stat().st_size > 0
