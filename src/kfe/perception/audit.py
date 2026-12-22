"""Pose cache audit (Plan C sec.6.2).

fps, width, height in the .npz are ORIGINAL extraction metadata.
pose_backend, imgsz, camera_id were written later by S1.3 and are NOT provenance.
Cross-checking the original fields against ffprobe tests whether these poses
came from these exact videos.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from kfe.media.probe import VideoProbe, measured_frames

_STRICT = ConfigDict(extra="forbid", frozen=True)


class PoseAudit(BaseModel):
    model_config = _STRICT

    shot_id: str
    match_id: str
    pose_backend: str | None
    imgsz: int | None
    fps: float | None
    width: int | None
    height: int | None
    n_frames: int = Field(ge=0)
    frame_min: int
    frame_max: int
    contiguous: bool
    persons: int
    kpts_dtype: str
    mean_persons: float
    max_persons: int


def _scalar(z: np.lib.npyio.NpzFile, key: str) -> object | None:
    return z[key].item() if key in z.files else None


def audit_file(path: Path) -> PoseAudit:
    """Read one pose cache file. The only IO in this module."""
    with np.load(path) as z:
        keys = list(z.files)
        kpts = z["kpts"]
        frames = np.asarray(z["frames"]).reshape(-1)
        boxes = z["boxes"] if "boxes" in keys else None
        if boxes is not None:
            present = (boxes[..., 2] > boxes[..., 0]) & (boxes[..., 3] > boxes[..., 1])
            counts = present.sum(axis=1)
        else:
            counts = (kpts[..., 2].mean(axis=-1) > 0).sum(axis=1)
        shot_id = path.stem
        return PoseAudit(
            shot_id=shot_id,
            match_id=shot_id.rsplit("_s", 1)[0],
            pose_backend=str(_scalar(z, "pose_backend") or "") or None,
            imgsz=int(v) if (v := _scalar(z, "imgsz")) is not None else None,
            fps=float(v) if (v := _scalar(z, "fps")) is not None else None,
            width=int(v) if (v := _scalar(z, "width")) is not None else None,
            height=int(v) if (v := _scalar(z, "height")) is not None else None,
            n_frames=int(kpts.shape[0]),
            frame_min=int(frames.min()) if frames.size else -1,
            frame_max=int(frames.max()) if frames.size else -1,
            contiguous=bool(frames.size > 1 and np.all(np.diff(frames) == 1)),
            persons=int(kpts.shape[1]),
            kpts_dtype=str(kpts.dtype),
            mean_persons=float(counts.mean()) if counts.size else 0.0,
            max_persons=int(counts.max()) if counts.size else 0,
        )


def cross_check(audit: PoseAudit, probe: VideoProbe) -> list[str]:
    """Compare ORIGINAL pose metadata against the measured video."""
    issues: list[str] = []
    if audit.fps is None or abs(audit.fps - probe.fps) > 0.01:
        issues.append(f"fps {audit.fps} != video {probe.fps:.3f}")
    if (audit.width, audit.height) != (probe.width, probe.height):
        issues.append(f"res {audit.width}x{audit.height} != video {probe.width}x{probe.height}")
    total = measured_frames(probe)
    if total is not None and audit.frame_max >= total:
        issues.append(f"frame_max {audit.frame_max} >= video frames {total}")
    if not audit.contiguous:
        issues.append("frames not contiguous")
    return issues


def match_summary(audits: list[PoseAudit], probes: dict[str, VideoProbe]) -> str:
    lines = [
        "| match | shots | pose_frames | video_frames | coverage | fps | res | issues |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for match_id in sorted({a.match_id for a in audits} | set(probes)):
        rows = [a for a in audits if a.match_id == match_id]
        probe = probes.get(match_id)
        total = measured_frames(probe) if probe else None
        covered = sum(a.n_frames for a in rows)
        pct = f"{100 * covered / total:.1f}%" if total else "n/a"
        bad = sorted({i for a in rows if probe for i in cross_check(a, probe)})
        lines.append(
            f"| {match_id} | {len(rows)} | {covered} | {total} | {pct} |"
            f" {rows[0].fps if rows else None} |"
            f" {f'{rows[0].width}x{rows[0].height}' if rows else None} |"
            f" {'; '.join(bad) if bad else 'none'} |"
        )
    return "\n".join(lines) + "\n"


def persons_histogram(audits: list[PoseAudit]) -> dict[int, int]:
    """How many files have each person-slot count. The cache is NOT padded."""
    hist: dict[int, int] = {}
    for audit in audits:
        hist[audit.persons] = hist.get(audit.persons, 0) + 1
    return dict(sorted(hist.items()))


def covered_seconds(audits: list[PoseAudit], probes: dict[str, VideoProbe]) -> float:
    """Pose-covered footage in seconds, using each match's own source fps."""
    return sum(
        audit.n_frames / probes[audit.match_id].fps for audit in audits if audit.match_id in probes
    )
