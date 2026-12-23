"""IWUF value assertions (Plan C sec.9 step 4).

These read the REAL configs/ruleset/sanda_adult.yaml. Edit a point value there
and this file fails.

ACTOR CONVENTION (settled R2, verified against labelled frames):
for fall / takedown / ring_out, Event.side is the fighter who went DOWN or LEFT,
and the points are credited to the OPPONENT.
"""

from __future__ import annotations

import pytest

from kfe.core.types import Event, Side, Zone
from kfe.rules.schema import load_ruleset
from kfe.rules.scoring import DEFAULT_RULESET_PATH, RulesEngine


@pytest.fixture(scope="module")
def engine() -> RulesEngine:
    return RulesEngine()


def _ev(
    cls: str,
    side: Side | None = "red",
    zone: Zone | None = None,
    t: float = 10.0,
    deleted: bool = False,
) -> Event:
    return Event(
        event_id=f"t_{cls}_{side}_{zone}_{t}",
        video_id="mo3.f399",
        cls=cls,
        side=side,
        t=t,
        frame=int(t * 30),
        zone=zone,
        start_t=None,
        end_t=None,
        start_frame=None,
        end_frame=None,
        source="manual",
        annotator="tester",
        session="r2",
        ontology_version=1,
        ontology_hash="test",
        deleted=deleted,
    )


def test_ruleset_yaml_iwuf_values() -> None:
    rs = load_ruleset(DEFAULT_RULESET_PATH)
    s = rs.scoring
    assert (s.punch_head, s.punch_body) == (1, 1)
    assert (s.kick_head, s.kick_body, s.kick_thigh) == (2, 2, 1)
    assert s.takedown == 2
    assert s.both_fall_later_faller == 1
    assert s.ring_out == 2
    assert rs.cumulative_scoring is True
    assert rs.legal_zones.punch == ["head", "torso"]
    assert rs.legal_zones.kick == ["head", "torso", "thigh"]


def test_no_negative_point_values() -> None:
    rs = load_ruleset(DEFAULT_RULESET_PATH)
    assert all(v >= 0 for v in rs.scoring.model_dump().values())


@pytest.mark.parametrize(
    ("cls", "zone", "expected"),
    [
        ("punch_landed", "head", 1),
        ("punch_landed", "torso", 1),
        ("kick_landed", "head", 2),
        ("kick_landed", "torso", 2),
        ("kick_landed", "thigh", 1),
    ],
)
def test_landed_strike_values(engine: RulesEngine, cls: str, zone: Zone, expected: int) -> None:
    delta = engine.score_event(_ev(cls, side="red", zone=zone))
    assert delta is not None
    assert delta.side == "red"
    assert delta.points == expected


@pytest.mark.parametrize(
    ("cls", "zone"),
    [
        ("punch_landed", "thigh"),
        ("punch_landed", "other"),
        ("kick_landed", "other"),
        ("punch_blocked", "head"),
        ("punch_missed", "head"),
        ("kick_blocked", "torso"),
        ("kick_missed", "thigh"),
        ("clinch", None),
        ("round_active", None),
        ("both_fall_later_faller", None),
        ("proactive_fall_stands_up", None),
        ("warning", None),
        ("forcible_count", None),
        ("not_a_class", None),
    ],
)
def test_no_score(engine: RulesEngine, cls: str, zone: Zone | None) -> None:
    assert engine.score_event(_ev(cls, zone=zone)) is None


def test_fall_credits_standing_opponent(engine: RulesEngine) -> None:
    """side is the FALLER; 2 points to the opponent who stayed up."""
    delta = engine.score_event(_ev("fall", side="blue"))
    assert delta is not None
    assert delta.side == "red"
    assert delta.points == 2


def test_takedown_credits_later_faller(engine: RulesEngine) -> None:
    """side is the FIRST faller; 1 point to the opponent who fell later."""
    delta = engine.score_event(_ev("takedown", side="red"))
    assert delta is not None
    assert delta.side == "blue"
    assert delta.points == 1


@pytest.mark.parametrize(("leaver", "credited"), [("red", "blue"), ("blue", "red")])
def test_ring_out_credits_opponent(engine: RulesEngine, leaver: Side, credited: Side) -> None:
    delta = engine.score_event(_ev("ring_out", side=leaver))
    assert delta is not None
    assert delta.side == credited
    assert delta.points == 2


@pytest.mark.parametrize(
    ("cls", "points"), [("fall", 2), ("takedown", 1), ("ring_out", 2)]
)
@pytest.mark.parametrize(("side", "credited"), [("red", "blue"), ("blue", "red")])
def test_physics_direction_is_always_opponent(
    engine: RulesEngine, cls: str, points: int, side: Side, credited: Side
) -> None:
    delta = engine.score_event(_ev(cls, side=side))
    assert delta is not None
    assert delta.side == credited
    assert delta.points == points


def test_landed_without_zone_is_not_guessed(engine: RulesEngine) -> None:
    assert engine.score_event(_ev("kick_landed", zone=None)) is None


def test_without_side_is_not_attributed(engine: RulesEngine) -> None:
    assert engine.score_event(_ev("fall", side=None)) is None


def test_deleted_label_does_not_score(engine: RulesEngine) -> None:
    assert engine.score_event(_ev("kick_landed", zone="head", deleted=True)) is None


def test_cumulative_scoring_sums_effect_types(engine: RulesEngine) -> None:
    """One attack: red kicks blue's torso (2 to red), then throws blue while
    staying standing -> fall(side=blue) -> 2 to red. No cross-class dedup."""
    events = [
        _ev("kick_landed", side="red", zone="torso", t=10.0),
        _ev("fall", side="blue", t=10.0),
    ]
    assert engine.score_events(events) == {"red": 4, "blue": 0}
    assert len(engine.score_deltas(events)) == 2


def test_rejects_both_ruleset_and_path() -> None:
    with pytest.raises(ValueError, match="not both"):
        RulesEngine(ruleset=load_ruleset(DEFAULT_RULESET_PATH), path=DEFAULT_RULESET_PATH)