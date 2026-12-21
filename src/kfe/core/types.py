"""Frozen typed records shared across the pipeline. No I/O, no logic.

Array shapes are documented per field. Keypoints are COCO-17 (see pose/coco.py):
last axis is (x_px, y_px, conf). Image y grows downward. Ring coords are meters.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

Side = Literal["red", "blue"]
Limb = Literal["l_wrist", "r_wrist", "l_ankle", "r_ankle"]
Technique = Literal["punch", "kick", "none"]
Zone = Literal["head", "torso", "thigh", "other", "none"]
Kind = Literal["strike", "takedown", "ring_out", "fall"]
AspectGroup = Literal["attack", "defense", "displacement", "context"]


def side_to_idx(side: Side) -> int:
    """Map side to fighter index (red=0, blue=1)."""
    return 0 if side == "red" else 1


def idx_to_side(idx: int) -> Side:
    """Map fighter index to side. Raises on out-of-range index."""
    if idx == 0:
        return "red"
    if idx == 1:
        return "blue"
    raise ValueError(f"fighter index must be 0 or 1, got {idx}")


@dataclass(frozen=True, slots=True)
class PoseShot:
    """Cached pose for one shot (data/poses/<shot_id>.npz)."""

    shot_id: str
    match_id: str
    frames: np.ndarray  # i32[T]
    boxes: np.ndarray  # f32[T, P, 4] xyxy px
    kpts: np.ndarray  # f32[T, P, 17, 3] (x_px, y_px, conf)
    fps: float
    width: int
    height: int
    camera_id: str


@dataclass(frozen=True, slots=True)
class RingGeometry:
    """Ring calibration. Homography maps ground-contact px -> meters."""

    homography: np.ndarray  # f64[3, 3]
    polygon_px: np.ndarray  # f32[4, 2]
    width_m: float
    length_m: float


@dataclass(frozen=True, slots=True)
class FighterTrack:
    """Selected, smoothed fighters. Index 0 = red, 1 = blue."""

    shot_id: str
    kpts: np.ndarray  # f32[T, 2, 17, 3]
    valid: np.ndarray  # bool[T, 2]
    ring_xy: np.ndarray  # f32[T, 2, 2] ankle-midpoint meters
    body_scale: np.ndarray  # f32[T, 2] torso length L (px)
    fps: float
    camera_id: str

    @property
    def n_frames(self) -> int:
        return int(self.kpts.shape[0])


@dataclass(frozen=True, slots=True)
class Candidate:
    """A physics-proposed strike (one Parquet row identity)."""

    cand_id: str
    shot_id: str
    match_id: str
    t_peak: float  # seconds
    t_contact: float  # seconds
    side: Side  # attacker
    limb: Limb
    technique: Technique
    zone: Zone
    clinch: bool
    clip_path: str | None = None


@dataclass(frozen=True, slots=True)
class Event:
    """A scoring decision fed to the rules engine (spec 6.5)."""

    t: float
    kind: Kind
    side: Side  # who gets credit
    technique: Technique
    zone: Zone
    confidence: float
    aspects: dict[str, float]  # attack, defense, displacement contributions
    clip: str | None


@dataclass(frozen=True, slots=True)
class ScoreDelta:
    """Result of applying one Event to the rules engine."""

    side: Side
    points: int
    reason: str
    event: Event


@dataclass(frozen=True, slots=True)
class Window:
    """Track slice around a candidate, passed to feature functions."""

    t: np.ndarray  # f32[W] seconds
    att: np.ndarray  # f32[W, 17, 3] attacker keypoints
    deff: np.ndarray  # f32[W, 17, 3] defender keypoints
    i_peak: int
    i_contact: int
    limb: Limb
    l_att: float  # attacker body scale L (px)
    l_def: float  # defender body scale L (px)
    fps: float


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """One registered feature. Adding a group later requires no schema change."""

    name: str
    group: AspectGroup
    fn: Callable[[Window], float]
