"""Core package. Exports the fundamental data contracts."""
from kfe.core.types import (
    Track,
    Event,
    Candidate,
    Side,
    Zone,
    ActorRole,
    CANONICAL_FPS,
    TRACK_SCHEMA,
    LABEL_SCHEMA,
    MANIFEST_SCHEMA,
)
from kfe.core.ontology import Ontology, OntologyError, load as load_ontology

__all__ = [
    "Track", "Event", "Candidate",
    "Side", "Zone", "ActorRole",
    "CANONICAL_FPS", "TRACK_SCHEMA", "LABEL_SCHEMA", "MANIFEST_SCHEMA",
    "Ontology", "OntologyError", "load_ontology",
]
