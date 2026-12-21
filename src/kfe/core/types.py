"""Core records. Imports nothing from the project. float32 arrays.

SPEC FIX: Event.t (seconds) is the source of truth; Event.frame is in the
SOURCE video fps. The dataset maps t onto the canonical 30 Hz grid.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Side = Literal["red", "blue"]
Zone = Literal["head", "torso", "thigh", "other"]
ActorRole = Literal["attacker", "taker", "faller", "leaver", "none"]

F32 = NDArray[np.float32]
BOOL = NDArray[np.bool_]

CANONICAL_FPS = 30.0
TRACK_SCHEMA = 1
LABEL_SCHEMA = 1
MANIFEST_SCHEMA = 1


@dataclass(frozen=True, slots=True)
class Track:
    """Identity-resolved, smoothed, resampled to CANONICAL_FPS."""

    video_id: str
    kpts: F32          # [T, 2, 17, 3]  x, y (source px), conf
    boxes: F32         # [T, 2, 4]     x1, y1, x2, y2
    valid: BOOL        # [T, 2]
    ring_xy: F32       # [T, 2, 2]     ground points, metres
    fps: float         # CANONICAL_FPS
    source_fps: float
    camera_id: str
    pose_backend: str
    imgsz: int
    schema: int = TRACK_SCHEMA


@dataclass(frozen=True, slots=True)
class Event:
    """One labelled or predicted event. Instant: t/frame. Segment: start/end."""

    event_id: str
    video_id: str
    cls: str
    side: Side | None
    t: float | None
    frame: int | None
    zone: Zone | None
    start_t: float | None
    end_t: float | None
    start_frame: int | None
    end_frame: int | None
    source: str
    annotator: str
    session: str
    ontology_version: int
    ontology_hash: str
    deleted: bool = False
    identity_verified: bool = True
    exclude_from_dataset: bool = False
    confidence: float | None = None
    schema: int = LABEL_SCHEMA


@dataclass(frozen=True, slots=True)
class Candidate:
    """Physics suggestion. Never a ground-truth label."""

    cand_id: str
    video_id: str
    t: float
    frame: int
    side: Side
    cls: str
    zone: Zone | None
    clinch: bool
    score: float
