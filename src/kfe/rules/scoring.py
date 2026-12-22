"""IWUF Sanda scoring engine.

Every point value comes from configs/ruleset/sanda_adult.yaml, loaded and
validated by kfe.rules.schema.load_ruleset. No point value is hardcoded here.

Actor convention (Plan C sec.5.3): Event.side is the actor of the label.
  takedown -> side is the TAKER   -> credited to side
  ring_out -> side is the LEAVER  -> credited to the OTHER fighter
  fall     -> side is the FALLER  -> 0 points (IWUF has no negative fall points)

Zone bridge: the ontology uses "torso"; the ruleset scoring keys use "body".
Legality is checked against ruleset.legal_zones (ontology names), then the
scoring key is built through _ZONE_TO_KEY.

De-duplication is NOT performed here. Plan C sec.7.1 places it in the detector
layer. cumulative_scoring: true means one attack may score several effect
types, so the engine sums every delta it is given.

Not scored in R0 (ambiguous beneficiary or operator-only):
  both_fall_later_faller, proactive_fall_*, appointed_attack_failure,
  forcible_count, warning, admonition.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from kfe.core.types import Event, Side
from kfe.rules.schema import SandaRuleset, load_ruleset

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RULESET_PATH = _REPO_ROOT / "configs" / "ruleset" / "sanda_adult.yaml"

_ZONE_TO_KEY = {"head": "head", "torso": "body", "thigh": "thigh"}
_STRIKE_KIND = {"punch_landed": "punch", "kick_landed": "kick"}


@dataclass(frozen=True, slots=True)
class ScoreDelta:
    """One award of points, traceable to the event that produced it."""

    side: Side
    points: int
    reason: str
    event_id: str


def _other(side: Side) -> Side:
    return "blue" if side == "red" else "red"


class RulesEngine:
    """Scores events against a validated ruleset. Pure: no IO beyond load."""

    def __init__(
        self,
        ruleset: SandaRuleset | None = None,
        path: Path | str | None = None,
    ) -> None:
        if ruleset is not None and path is not None:
            raise ValueError("pass ruleset or path, not both")
        self.ruleset = (
            ruleset if ruleset is not None else load_ruleset(path or DEFAULT_RULESET_PATH)
        )

    def score_event(self, event: Event) -> ScoreDelta | None:
        """Return the points this event awards, or None if it awards none."""
        if event.deleted or event.side is None:
            return None

        cls = event.cls
        if cls in _STRIKE_KIND:
            return self._score_strike(event)
        if cls == "takedown":
            return self._award(event.side, self.ruleset.scoring.takedown, "takedown", event)
        if cls == "ring_out":
            return self._award(
                _other(event.side),
                self.ruleset.scoring.ring_out,
                "ring_out: opponent of leaver",
                event,
            )
        return None

    def _score_strike(self, event: Event) -> ScoreDelta | None:
        kind = _STRIKE_KIND[event.cls]
        zone = event.zone
        if zone is None:
            return None
        if zone not in getattr(self.ruleset.legal_zones, kind):
            return None
        key = f"{kind}_{_ZONE_TO_KEY.get(zone, zone)}"
        points = getattr(self.ruleset.scoring, key, None)
        if points is None:
            return None
        return self._award(event.side, points, f"{kind} to {zone}", event)

    @staticmethod
    def _award(side: Side, points: int, reason: str, event: Event) -> ScoreDelta | None:
        if points <= 0:
            return None
        return ScoreDelta(side=side, points=points, reason=reason, event_id=event.event_id)

    def score_deltas(self, events: Iterable[Event]) -> list[ScoreDelta]:
        """Every award, in input order. No merging across effect types."""
        deltas = []
        for event in events:
            delta = self.score_event(event)
            if delta is not None:
                deltas.append(delta)
        return deltas

    def score_events(self, events: Iterable[Event]) -> dict[str, int]:
        totals = {"red": 0, "blue": 0}
        for delta in self.score_deltas(events):
            totals[delta.side] += delta.points
        return totals
