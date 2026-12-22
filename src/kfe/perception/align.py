"""Shot-to-pose time alignment (Plan C sec.6.1, R1 gate).

shots.csv is time-based; pose caches are frame-based. This module determines the
extractor's boundary convention empirically instead of assuming it.
"""

from __future__ import annotations

import csv
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from kfe.perception.audit import PoseAudit

_STRICT = ConfigDict(extra="forbid", frozen=True)


class Shot(BaseModel):
    model_config = _STRICT

    shot_id: str
    source: str
    start_sec: float = Field(ge=0)
    end_sec: float = Field(ge=0)
    duration_sec: float = Field(ge=0)


def read_shots(path: Path) -> dict[str, Shot]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["shot_id"]: Shot(**row) for row in csv.DictReader(handle)}


def frame_bounds(shot: Shot, fps: float) -> tuple[int, int]:
    """Nominal half-open range [start, end) implied by the shot times."""
    return round(shot.start_sec * fps), round(shot.end_sec * fps)


def alignment_deltas(audit: PoseAudit, shot: Shot, fps: float) -> tuple[int, int]:
    """Observed minus nominal. end delta 0 means the extractor included end."""
    start, end = frame_bounds(shot, fps)
    return audit.frame_min - start, audit.frame_max - end


def convention_histogram(deltas: list[tuple[int, int]]) -> dict[str, int]:
    hist: dict[str, int] = {}
    for start, end in deltas:
        key = f"start{start:+d},end{end:+d}"
        hist[key] = hist.get(key, 0) + 1
    return dict(sorted(hist.items(), key=lambda item: -item[1]))


def unmatched_ids(audits: list[PoseAudit], shots: dict[str, Shot]) -> tuple[list[str], list[str]]:
    pose_ids = {a.shot_id for a in audits}
    shot_ids = set(shots)
    return sorted(pose_ids - shot_ids), sorted(shot_ids - pose_ids)
