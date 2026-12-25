"""Tests for zone assignment logic."""

from __future__ import annotations

import pytest

from kfe.data.zones import (
    assign_zone,
    landed_strike_indices,
    zone_summary,
    zones_needed_indices,
)


def _row(cls: str, zone=None) -> dict:
    return {
        "event_id": "x",
        "video_id": "v",
        "cls": cls,
        "side": "red",
        "t": 1.0,
        "frame": 30,
        "fps": 25.0,
        "zone": zone,
        "start_t": None,
        "end_t": None,
        "source": "manual",
        "tool": "t",
        "ontology_version": 1,
        "note": None,
    }


def test_landed_strike_indices() -> None:
    rows = [_row("punch_landed"), _row("kick_missed"), _row("kick_landed")]
    assert landed_strike_indices(rows) == [0, 2]


def test_zones_needed_skips_assigned() -> None:
    rows = [_row("punch_landed"), _row("kick_landed", zone="head"), _row("kick_landed")]
    assert zones_needed_indices(rows) == [0, 2]


def test_assign_zone_sets_value() -> None:
    rows = [_row("punch_landed")]
    assign_zone(rows, 0, "torso")
    assert rows[0]["zone"] == "torso"


def test_assign_zone_rejects_unknown_zone() -> None:
    with pytest.raises(ValueError, match="unknown zone"):
        assign_zone([_row("punch_landed")], 0, "knee")


def test_assign_zone_rejects_non_strike() -> None:
    with pytest.raises(ValueError, match="not a landed strike"):
        assign_zone([_row("fall")], 0, "head")


def test_zone_summary_counts() -> None:
    rows = [
        _row("punch_landed"),
        _row("kick_landed", zone="head"),
        _row("kick_landed", zone="head"),
        _row("punch_missed"),
    ]
    s = zone_summary(rows)
    assert s["head"] == 2
    assert s["none"] == 1
    assert s["torso"] == 0
