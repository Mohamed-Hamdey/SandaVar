"""Alignment tests. Pure functions plus a CSV fixture."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kfe.perception.align import (
    alignment_deltas,
    convention_histogram,
    frame_bounds,
    read_shots,
    unmatched_ids,
)
from kfe.perception.audit import audit_file


def _shots_csv(path: Path) -> None:
    path.write_text(
        "shot_id,source,start_sec,end_sec,duration_sec\n"
        "mo1.f137_s000,mo1.f137.mp4,0.0,0.96,0.96\n"
        "mo1.f137_s001,mo1.f137.mp4,0.96,6.68,5.72\n",
        encoding="utf-8",
    )


def _npz(path: Path, first: int, last: int) -> None:
    n = last - first + 1
    np.savez(
        path,
        frames=np.arange(first, last + 1, dtype=np.int32),
        kpts=np.zeros((n, 8, 17, 3), dtype=np.float32),
        boxes=np.zeros((n, 8, 4), dtype=np.float32),
        fps=np.float32(25.0),
        width=np.int32(1920),
        height=np.int32(1080),
    )


def test_read_shots(tmp_path: Path) -> None:
    path = tmp_path / "shots.csv"
    _shots_csv(path)
    shots = read_shots(path)
    assert set(shots) == {"mo1.f137_s000", "mo1.f137_s001"}
    assert shots["mo1.f137_s001"].end_sec == 6.68


def test_frame_bounds_half_open() -> None:
    shot = read_shots.__wrapped__ if False else None
    from kfe.perception.align import Shot

    shot = Shot(shot_id="s", source="v.mp4", start_sec=0.96, end_sec=6.68, duration_sec=5.72)
    assert frame_bounds(shot, 25.0) == (24, 167)


def test_inclusive_end_detected(tmp_path: Path) -> None:
    from kfe.perception.align import Shot

    path = tmp_path / "mo1.f137_s001.npz"
    _npz(path, 24, 167)
    shot = Shot(
        shot_id="mo1.f137_s001", source="v.mp4", start_sec=0.96, end_sec=6.68, duration_sec=5.72
    )
    assert alignment_deltas(audit_file(path), shot, 25.0) == (0, 0)


def test_exclusive_end_detected(tmp_path: Path) -> None:
    from kfe.perception.align import Shot

    path = tmp_path / "mo1.f137_s001.npz"
    _npz(path, 24, 166)
    shot = Shot(
        shot_id="mo1.f137_s001", source="v.mp4", start_sec=0.96, end_sec=6.68, duration_sec=5.72
    )
    assert alignment_deltas(audit_file(path), shot, 25.0) == (0, -1)


def test_histogram_orders_by_frequency() -> None:
    hist = convention_histogram([(0, 0), (0, 0), (0, -1)])
    assert next(iter(hist)) == "start+0,end+0"
    assert hist["start+0,end-1"] == 1


def test_unmatched_ids(tmp_path: Path) -> None:
    path = tmp_path / "mo1.f137_s001.npz"
    _npz(path, 24, 167)
    csv_path = tmp_path / "shots.csv"
    _shots_csv(csv_path)
    poses_only, shots_only = unmatched_ids([audit_file(path)], read_shots(csv_path))
    assert poses_only == []
    assert shots_only == ["mo1.f137_s000"]
