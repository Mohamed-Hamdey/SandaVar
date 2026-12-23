"""IWUF Sanda scoring engine.

Every point value comes from configs/ruleset/sanda_adult.yaml via
kfe.rules.schema.load_ruleset. No point value is hardcoded here.

ACTOR CONVENTION (settled R2, verified against labelled frames):
The annotation vocabulary records WHAT THE ANNOTATOR SAW. For the three
physics classes, `side` is the fighter who went DOWN or LEFT, and the points
go to the OPPONENT. This matches configs/ontology/v1.yaml actor fields.

  cls 'fall'      side = faller        -> ruleset takedown,               2 to opponent
                  (opponent stayed standing; Art. 21.1.2)
  cls 'takedown'  side = FIRST faller  -> ruleset both_fall_later_faller, 1 to opponent
                  (both down sequentially; the later faller scores; Art. 21.2.3)
  cls 'ring_out'  side = leaver        -> ruleset ring_out,               2 to opponent

Strikes use `side` = attacker and credit `side`.

Zone bridge: ontology uses "torso"; ruleset scoring keys use "body".
De-duplication is NOT done here (Plan C sec.7.1 places it in the detector).
cumulative_scoring: true, so every delta is summed.

Not scored: simultaneous mutual fall (no_score_when), proactive_fall_*,
and the operator-only classes (warning, admonition, forcible_count,
appointed_attack_failure).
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
        self.ruleset = ruleset if ruleset is not None else load_ruleset(path or DEFAULT_RULESET_PATH)

    def score_event(self, event: Event) -> ScoreDelta | None:
        if event.deleted or event.side is None:
            return None

        cls = event.cls
        if cls in _STRIKE_KIND:
            return self._score_strike(event)
        if cls == "fall":
            return self._award(
                _other(event.side),
                self.ruleset.scoring.takedown,
                "fall: opponent stayed standing",
                event,
            )
        if cls == "takedown":
            return self._award(
                _other(event.side),
                self.ruleset.scoring.both_fall_later_faller,
                "both fall: later faller scores",
                event,
            )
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