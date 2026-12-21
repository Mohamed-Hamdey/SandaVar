"""S4.1 test: verify rules engine with sample events."""
from kfe.core.types import Event
from kfe.rules.scoring import SandaRuleset

# Create sample events
events = [
    Event(event_id="e1", video_id="v1", cls="punch_landed", side="red", t=1.0, frame=30, zone="head", start_t=None, end_t=None, start_frame=None, end_frame=None, source="model", annotator="auto", session="s1", ontology_version=1, ontology_hash="abc"),
    Event(event_id="e2", video_id="v1", cls="kick_landed", side="blue", t=2.0, frame=60, zone="head", start_t=None, end_t=None, start_frame=None, end_frame=None, source="model", annotator="auto", session="s1", ontology_version=1, ontology_hash="abc"),
    Event(event_id="e3", video_id="v1", cls="takedown", side="red", t=3.0, frame=90, zone=None, start_t=None, end_t=None, start_frame=None, end_frame=None, source="model", annotator="auto", session="s1", ontology_version=1, ontology_hash="abc"),
    Event(event_id="e4", video_id="v1", cls="punch_landed", side="blue", t=4.0, frame=120, zone="thigh", start_t=None, end_t=None, start_frame=None, end_frame=None, source="model", annotator="auto", session="s1", ontology_version=1, ontology_hash="abc"),
    Event(event_id="e5", video_id="v1", cls="ring_out", side="red", t=5.0, frame=150, zone=None, start_t=None, end_t=None, start_frame=None, end_frame=None, source="model", annotator="auto", session="s1", ontology_version=1, ontology_hash="abc"),
]

rules = SandaRuleset()

# Test individual scoring
print("Individual event scoring:")
for e in events:
    delta = rules.score_event(e)
    if delta:
        print(f"  {e.cls} ({e.side}, {e.zone}): {delta.points} pts -> {delta.reason}")
    else:
        print(f"  {e.cls} ({e.side}, {e.zone}): 0 pts")

# Test total scoring
scores = rules.score_events(events)
print(f"\nTotal scores: {scores}")
print(f"  Red: {scores['red']}")
print(f"  Blue: {scores['blue']}")

# Expected:
# e1: punch to head (red) = 1 pt
# e2: kick to head (blue) = 2 pts
# e3: takedown (red) = 2 pts
# e4: punch to thigh (blue) = 0 pts
# e5: ring out (red) -> blue gets 1 pt
# Total: Red = 3, Blue = 3
