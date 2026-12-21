"""S4.1: IWUF Sanda scoring rules engine.

Converts predicted events to points according to official rules.
"""
from dataclasses import dataclass
from typing import List, Dict
from kfe.core.types import Event

@dataclass
class ScoreDelta:
    side: str  # "red" or "blue"
    points: int
    reason: str
    event: Event

class SandaRuleset:
    """IWUF Sanda scoring rules."""
    
    def __init__(self):
        self.name = "sanda_iwuf_v1"
    
    def score_event(self, event: Event) -> ScoreDelta | None:
        """Score a single event. Returns None if no points awarded."""
        cls = event.cls
        side = event.side
        zone = event.zone
        
        # Punch scoring
        if cls == "punch_landed":
            if zone == "head":
                return ScoreDelta(side, 1, "punch to head", event)
            elif zone == "torso":
                return ScoreDelta(side, 1, "punch to torso", event)
            else:
                return None  # punch to thigh/other = 0 points
        
        # Kick scoring
        elif cls == "kick_landed":
            if zone == "head":
                return ScoreDelta(side, 2, "kick to head", event)
            elif zone in ["torso", "thigh"]:
                return ScoreDelta(side, 1, f"kick to {zone}", event)
            else:
                return None  # kick to other = 0 points
        
        # Takedown
        elif cls == "takedown":
            return ScoreDelta(side, 2, "takedown", event)
        
        # Ring out
        elif cls == "ring_out":
            # Opponent gets the point
            opp_side = "blue" if side == "red" else "red"
            return ScoreDelta(opp_side, 1, "ring out (opponent)", event)
        
        # Fall (penalty)
        elif cls == "fall":
            return ScoreDelta(side, -1, "fall (penalty)", event)
        
        # Blocked/missed = 0 points
        elif cls in ["punch_blocked", "punch_missed", "kick_blocked", "kick_missed"]:
            return None
        
        return None
    
    def score_events(self, events: List[Event]) -> Dict[str, int]:
        """Score a list of events. Returns {side: total_points}."""
        scores = {"red": 0, "blue": 0}
        
        for event in events:
            delta = self.score_event(event)
            if delta:
                scores[delta.side] += delta.points
        
        return scores
    
    def score_events_detailed(self, events: List[Event]) -> List[ScoreDelta]:
        """Score events and return all deltas (for debugging/HUD)."""
        deltas = []
        for event in events:
            delta = self.score_event(event)
            if delta:
                deltas.append(delta)
        return deltas
