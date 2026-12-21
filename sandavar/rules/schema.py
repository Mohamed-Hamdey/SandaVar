"""Pydantic v2 schema for SandaVar IWUF Sanda Adult Ruleset.

Mirrors rulesets/sanda_adult.yaml exactly. Any null or missing required
field raises a ValidationError at load time.
"""

from __future__ import annotations

import logging
from enum import Enum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class EventSource(str, Enum):
    VISION = "vision"
    VISION_EXPERIMENTAL = "vision_experimental"
    OPERATOR = "operator"


class FighterColor(str, Enum):
    RED = "red"
    BLUE = "blue"


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------
class Athletes(BaseModel):
    adult_age_range: list[int] = Field(min_length=2, max_length=2)
    project_scope_min_age: int
    colors: list[FighterColor] = Field(min_length=2, max_length=2)


class Ring(BaseModel):
    width_m: float = Field(gt=0)
    length_m: float = Field(gt=0)
    height_m: float = Field(gt=0)
    border_line_cm: float = Field(gt=0)
    warning_line_inset_m: float = Field(gt=0)
    warning_line_cm: float = Field(gt=0)
    safety_mat_width_m: float = Field(gt=0)
    safety_mat_height_m: float = Field(gt=0)


class Round(BaseModel):
    rounds_to_win: int = Field(gt=0)
    max_rounds: int = Field(gt=0)
    round_seconds: int = Field(gt=0)
    rest_seconds: int = Field(gt=0)


class Scoring(BaseModel):
    # Strikes
    punch_head: int = Field(ge=0)
    punch_body: int = Field(ge=0)
    kick_head: int = Field(ge=0)
    kick_body: int = Field(ge=0)
    kick_thigh: int = Field(ge=0)

    # Falls and ring-outs
    takedown: int = Field(ge=0)
    ring_out: int = Field(ge=0)
    both_fall_later_faller: int = Field(ge=0)

    # Proactive falling
    proactive_fall_stands_up: int = Field(ge=0)
    proactive_fall_not_standing: int = Field(ge=0)
    proactive_fall_not_up_in_3s: int = Field(ge=0)

    # Referee-called events
    appointed_attack_failure: int = Field(ge=0)
    forcible_count: int = Field(ge=0)
    warning: int = Field(ge=0)
    admonition: int = Field(ge=0)


class LegalZones(BaseModel):
    punch: list[str] = Field(min_length=1)
    kick: list[str] = Field(min_length=1)


class Timing(BaseModel):
    clinch_stop_seconds: float = Field(gt=0)
    proactive_fall_standup_seconds: float = Field(gt=0)
    appointed_attack_seconds: float = Field(gt=0)
    forcible_count_seconds: float = Field(gt=0)
    knockdown_loss_seconds: float = Field(gt=0)


class RoundOutcome(BaseModel):
    forcible_counts_to_lose_round: int = Field(gt=0)
    off_platform_to_lose_round: int = Field(gt=0)
    tiebreak_order: list[str] = Field(min_length=1)


class BoutOutcome(BaseModel):
    forcible_counts_to_lose_bout: int = Field(gt=0)
    personal_fouls_to_disqualify: int = Field(gt=0)
    point_gap_to_end_bout: int = Field(gt=0)


class EngineParams(BaseModel):
    cooldown_seconds: float = Field(gt=0)


# ---------------------------------------------------------------------------
# Root model
# ---------------------------------------------------------------------------
class SandaRuleset(BaseModel):
    ruleset: str
    source: str
    source_url: str
    filled_on: str

    athletes: Athletes
    ring: Ring
    round: Round
    scoring: Scoring
    cumulative_scoring: bool
    legal_zones: LegalZones
    prohibited_zones: list[str] = Field(min_length=1)
    neutral_zones: list[str] = Field(min_length=1)
    no_score_when: list[str] = Field(min_length=1)
    timing: Timing
    round_outcome: RoundOutcome
    bout_outcome: BoutOutcome
    event_sources: dict[str, EventSource]
    engine: EngineParams

    @model_validator(mode="after")
    def warn_unimplemented_sources(self) -> "SandaRuleset":
        """Log events that are defined but not scored in v1."""
        unimplemented = [
            k
            for k, v in self.event_sources.items()
            if v in (EventSource.VISION_EXPERIMENTAL, EventSource.OPERATOR)
        ]
        if unimplemented:
            logger.warning(
                "Events defined in ruleset but NOT scored in v1: %s",
                unimplemented,
            )
        return self


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------
def load_ruleset(path: str | Path) -> SandaRuleset:
    """Load and validate a Sanda ruleset YAML file.

    Raises ValidationError on any missing/null/invalid field.
    """
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return SandaRuleset(**data)