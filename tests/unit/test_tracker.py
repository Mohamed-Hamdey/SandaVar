"""FighterTracker invariants (Stage 1, task 1.2).

The load-bearing invariant: the tracker must NEVER lose a detection that
select_fighters already made. Colour is authoritative; position only flags
conflicts and fills gaps.
"""

from __future__ import annotations

import numpy as np

from kfe.scene.tracker import FighterTracker, compute_iou, compute_torso_distance


def _fighter(x: float, tag: str = "p", w: float = 80.0, h: float = 200.0) -> dict:
    box = np.array([x, 200.0, x + w, 200.0 + h], dtype=np.float32)
    kp = np.zeros((17, 3), dtype=np.float32)
    for i in (5, 6, 11, 12):
        kp[i] = [x + w / 2.0, 300.0, 0.9]
    return {"idx": 0, "box": box, "kpts": kp, "tag": tag}


def _sel(red: dict | None, blue: dict | None) -> dict:
    return {"red": red, "blue": blue, "referee_indices": [7], "ignored_indices": [9]}


def test_no_previous_accepts_current() -> None:
    tr = FighterTracker()
    r, b = _fighter(100, "r"), _fighter(300, "b")
    out = tr.update(_sel(r, b))
    assert out["red"] is r
    assert out["blue"] is b


def test_both_fresh_never_lost_crossover_collision() -> None:
    """The exact B1 regression: cross pairing + one far detection."""
    tr = FighterTracker()
    tr.update(_sel(_fighter(100, "r0"), _fighter(300, "b0")))
    r1, b1 = _fighter(800, "r1"), _fighter(105, "b1")
    out = tr.update(_sel(r1, b1))
    assert out["red"] is r1, "fresh red detection was dropped"
    assert out["blue"] is b1, "fresh blue detection was dropped"


def test_fresh_colour_wins_over_position() -> None:
    tr = FighterTracker()
    tr.update(_sel(_fighter(100, "r0"), _fighter(300, "b0")))
    r1, b1 = _fighter(300, "r1"), _fighter(100, "b1")
    out = tr.update(_sel(r1, b1))
    assert out["red"] is r1
    assert out["blue"] is b1


def test_continuity_conflict_is_flagged_not_applied() -> None:
    tr = FighterTracker()
    tr.update(_sel(_fighter(100, "r0"), _fighter(300, "b0")))
    out = tr.update(_sel(_fighter(300, "r1"), _fighter(100, "b1")))
    assert out["continuity_conflict"] is True
    assert out["red"]["tag"] == "r1"


def test_carry_forward_fills_missing_slot() -> None:
    tr = FighterTracker()
    b0 = _fighter(300, "b0")
    tr.update(_sel(_fighter(100, "r0"), b0))
    out = tr.update(_sel(_fighter(110, "r1"), None))
    assert out["blue"] is b0
    assert out["carried_blue"] is True
    assert out["carried_red"] is False


def test_carry_forward_expires_after_max_misses() -> None:
    tr = FighterTracker(max_misses=3)
    tr.update(_sel(_fighter(100, "r0"), _fighter(300, "b0")))
    for _ in range(3):
        out = tr.update(_sel(_fighter(110, "r"), None))
        assert out["blue"] is not None
    out = tr.update(_sel(_fighter(110, "r"), None))
    assert out["blue"] is None


def test_both_missing_carries_then_expires() -> None:
    tr = FighterTracker(max_misses=2)
    r0, b0 = _fighter(100, "r0"), _fighter(300, "b0")
    tr.update(_sel(r0, b0))
    out = tr.update(_sel(None, None))
    assert out["red"] is r0
    assert out["blue"] is b0
    assert out["carried_red"] and out["carried_blue"]
    tr.update(_sel(None, None))
    out = tr.update(_sel(None, None))
    assert out["red"] is None
    assert out["blue"] is None


def test_single_detection_keeps_fresh_colour_label() -> None:
    tr = FighterTracker()
    tr.update(_sel(_fighter(100, "r0"), _fighter(300, "b0")))
    b1 = _fighter(105, "b1")
    out = tr.update(_sel(None, b1))
    assert out["blue"] is b1
    assert out["carried_red"] is True


def test_referee_and_ignored_pass_through() -> None:
    tr = FighterTracker()
    out = tr.update(_sel(_fighter(100), _fighter(300)))
    assert out["referee_indices"] == [7]
    assert out["ignored_indices"] == [9]


def test_iou_and_torso_distance_basics() -> None:
    a, b = _fighter(100), _fighter(100)
    assert compute_iou(a["box"], b["box"]) > 0.99
    assert compute_torso_distance(a["kpts"], b["kpts"]) < 1e-6
    assert compute_iou(a["box"], _fighter(900)["box"]) == 0.0
