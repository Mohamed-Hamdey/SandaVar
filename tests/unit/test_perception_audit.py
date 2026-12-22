"""Pose audit tests. Builds tiny .npz fixtures; no video or model needed."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kfe.media.probe import parse_probe, with_counts
from kfe.perception.audit import audit_file, covered_seconds, cross_check, persons_histogram


def _write_npz(path: Path, *, fps: float = 25.0, width: int = 1920, height: int = 1080) -> None:
    frames = np.arange(10, dtype=np.int32)
    kpts = np.zeros((10, 8, 17, 3), dtype=np.float32)
    kpts[:, :2, :, 2] = 0.9
    boxes = np.zeros((10, 8, 4), dtype=np.float32)
    boxes[:, :2] = np.array([10.0, 10.0, 50.0, 100.0])
    np.savez(
        path,
        frames=frames,
        kpts=kpts,
        boxes=boxes,
        fps=np.float32(fps),
        width=np.int32(width),
        height=np.int32(height),
        pose_backend="yolo26n-pose",
        imgsz=np.int32(640),
    )


def _probe(fps: float = 25.0, width: int = 1920, height: int = 1080):
    payload = {
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": width,
                "height": height,
                "pix_fmt": "yuv420p",
                "r_frame_rate": "25/1",
                "avg_frame_rate": "25/1",
                "duration": "671.0",
                "start_time": "0.0",
            }
        ],
        "format": {"duration": "671.0"},
    }
    return with_counts(parse_probe("mo1.f137", "x.mp4", payload), 16775, None)


def test_audit_reads_shapes_and_counts(tmp_path: Path) -> None:
    path = tmp_path / "mo1.f137_s001.npz"
    _write_npz(path)
    audit = audit_file(path)
    assert audit.match_id == "mo1.f137"
    assert audit.n_frames == 10
    assert audit.persons == 8
    assert audit.mean_persons == 2.0
    assert audit.max_persons == 2
    assert audit.contiguous is True
    assert audit.frame_min == 0
    assert audit.frame_max == 9


def test_cross_check_clean(tmp_path: Path) -> None:
    path = tmp_path / "mo1.f137_s001.npz"
    _write_npz(path)
    assert cross_check(audit_file(path), _probe()) == []


def test_cross_check_flags_fps_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "mo1.f137_s001.npz"
    _write_npz(path, fps=30.0)
    issues = cross_check(audit_file(path), _probe(fps=25.0))
    assert any("fps" in i for i in issues)


def test_cross_check_flags_resolution_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "mo1.f137_s001.npz"
    _write_npz(path, width=1280, height=720)
    issues = cross_check(audit_file(path), _probe())
    assert any("res" in i for i in issues)


def test_cross_check_flags_non_contiguous(tmp_path: Path) -> None:
    path = tmp_path / "mo1.f137_s001.npz"
    _write_npz(path)
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    data["frames"] = np.array([0, 1, 2, 4, 5, 6, 7, 8, 9, 10], dtype=np.int32)
    np.savez(path, **data)
    assert "frames not contiguous" in cross_check(audit_file(path), _probe())


def test_persons_histogram_counts_files(tmp_path: Path) -> None:
    a = tmp_path / "mo1.f137_s001.npz"
    b = tmp_path / "mo1.f137_s002.npz"
    _write_npz(a)
    _write_npz(b)
    audits = [audit_file(a), audit_file(b)]
    assert persons_histogram(audits) == {8: 2}


def test_covered_seconds_uses_source_fps(tmp_path: Path) -> None:
    path = tmp_path / "mo1.f137_s001.npz"
    _write_npz(path)
    audits = [audit_file(path)]
    assert covered_seconds(audits, {"mo1.f137": _probe(fps=25.0)}) == 10 / 25


def test_covered_seconds_skips_match_without_video(tmp_path: Path) -> None:
    path = tmp_path / "mo9.f399_s001.npz"
    _write_npz(path)
    assert covered_seconds([audit_file(path)], {}) == 0.0


def test_off_by_one_frame_max_is_flagged(tmp_path: Path) -> None:
    path = tmp_path / "mo3.f399_s160.npz"
    _write_npz(path)
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    data["frames"] = np.arange(16766, 16776, dtype=np.int32)
    np.savez(path, **data)
    issues = cross_check(audit_file(path), _probe())
    assert any("frame_max" in i for i in issues)
