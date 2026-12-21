"""Core package. Exports the fundamental data contracts."""
from kfe.core.ontology import Ontology, OntologyError
from kfe.core.ontology import load as load_ontology
from kfe.core.types import (
    CANONICAL_FPS,
    LABEL_SCHEMA,
    MANIFEST_SCHEMA,
    TRACK_SCHEMA,
    ActorRole,
    Candidate,
    Event,
    Side,
    Track,
    Zone,
)

__all__ = [
    "CANONICAL_FPS",
    "LABEL_SCHEMA",
    "MANIFEST_SCHEMA",
    "TRACK_SCHEMA",
    "ActorRole",
    "Candidate",
    "Event",
    "Ontology",
    "OntologyError",
    "Side",
    "Track",
    "Zone",
    "load_ontology",
]
