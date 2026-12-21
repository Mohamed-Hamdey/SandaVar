"""Layer contracts. Declarations only; no I/O, no project imports."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from kfe.core.types import Event, Track


@runtime_checkable
class PerceptionBackend(Protocol):
    """Turns video into cached tracks."""
    name: str
    imgsz: int

    def extract(self, video: Path) -> dict[str, NDArray[np.float32]]: ...
    def to_track(self, video: Path, raw: dict[str, NDArray[np.float32]]) -> Track: ...


@runtime_checkable
class FeatureBuilder(Protocol):
    """Turns tracks into model-ready tensors."""
    feature_names: tuple[str, ...]

    def build(self, track: Track) -> NDArray[np.float32]: ...  # [T, 2, F]


@runtime_checkable
class Spotter(Protocol):
    """Predicts events from sequences."""
    ontology_hash: str

    def predict(self, features: NDArray[np.float32]) -> dict[str, NDArray[np.float32]]: ...
    def save(self, path: Path) -> None: ...
    @classmethod
    def load(cls, path: Path) -> Spotter: ...


@runtime_checkable
class Ruleset(Protocol):
    """Converts events to points."""
    name: str

    def score(self, events: Sequence[Event], track: Track) -> dict[str, int]: ...


@runtime_checkable
class Renderer(Protocol):
    """Draws the overlay."""
    def render(self, track: Track, events: Sequence[Event], out: Path) -> None: ...