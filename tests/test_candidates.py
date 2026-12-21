from pathlib import Path

import numpy as np
from sandavar.core.types import FighterTrack
from sandavar.events.candidates import find_candidates
from sandavar.io.config_io import load_config

_CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "pipeline.yaml")


def _make_synthetic_track() -> FighterTrack:
    """60-frame track with a scripted punch (accelerate in, retract)."""
    T = 60
    kpts = np.zeros((T, 2, 17, 3), dtype=np.float32)
    valid = np.ones((T, 2), dtype=bool)
    ring_xy = np.zeros((T, 2, 2), dtype=np.float32)
    body_scale = np.ones((T, 2), dtype=np.float32) * 100.0

    for t in range(T):
        kpts[t, 0, 5] = [50, 100, 1.0]
        kpts[t, 0, 6] = [150, 100, 1.0]
        kpts[t, 0, 11] = [50, 200, 1.0]
        kpts[t, 0, 12] = [150, 200, 1.0]
        kpts[t, 0, 9] = [100, 150, 1.0]
        kpts[t, 0, 10] = [100, 150, 1.0]
        kpts[t, 0, 15] = [50, 300, 1.0]
        kpts[t, 0, 16] = [150, 300, 1.0]
        kpts[t, 1, 5] = [250, 100, 1.0]
        kpts[t, 1, 6] = [350, 100, 1.0]
        kpts[t, 1, 11] = [250, 200, 1.0]
        kpts[t, 1, 12] = [350, 200, 1.0]
        kpts[t, 1, 9] = [300, 150, 1.0]
        kpts[t, 1, 10] = [300, 150, 1.0]
        kpts[t, 1, 15] = [250, 300, 1.0]
        kpts[t, 1, 16] = [350, 300, 1.0]

    for t in range(20, 41):
        phase = (t - 20) / 20.0
        kpts[t, 0, 9, 0] = 100 + 180 * np.sin(phase * np.pi)

    return FighterTrack(
        shot_id="synthetic_01",
        kpts=kpts,
        valid=valid,
        ring_xy=ring_xy,
        body_scale=body_scale,
        fps=30.0,
        camera_id="test",
    )


def test_synthetic_punch_detected() -> None:
    track = _make_synthetic_track()
    cands = find_candidates(track, _CFG)
    assert len(cands) >= 1
    assert cands[0].side == "red"
    assert cands[0].technique == "punch"
    assert cands[0].zone == "torso"


def test_synthetic_kick_detected() -> None:
    track = _make_synthetic_track()
    for t in range(20, 41):
        phase = (t - 20) / 20.0
        track.kpts[t, 0, 15, 0] = 50 + 230 * np.sin(phase * np.pi)
        track.kpts[t, 0, 15, 1] = 300 - 75 * np.sin(phase * np.pi)
    cands = find_candidates(track, _CFG)
    kick_cands = [c for c in cands if c.technique == "kick"]
    assert len(kick_cands) >= 1
    assert kick_cands[0].zone == "thigh"
