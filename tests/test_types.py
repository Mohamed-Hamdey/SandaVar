import dataclasses

import pytest
from sandavar.core.types import Event, idx_to_side, side_to_idx


def test_event_is_frozen() -> None:
    e = Event(
        t=0.0,
        kind="strike",
        side="red",
        technique="punch",
        zone="torso",
        confidence=0.9,
        aspects={},
        clip=None,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        e.t = 1.0  # type: ignore[reportAttributeAccessIssue]


def test_side_mapping_roundtrip() -> None:
    assert side_to_idx("red") == 0
    assert side_to_idx("blue") == 1
    assert idx_to_side(0) == "red"
    assert idx_to_side(1) == "blue"


def test_bad_index_raises() -> None:
    with pytest.raises(ValueError):
        idx_to_side(2)
