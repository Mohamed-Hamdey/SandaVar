"""Ontology loader + canonical hash. Pure; no project imports."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_ACTORS = frozenset({"attacker", "taker", "faller", "leaver", "none"})
_ATTRS = frozenset({"zone"})
HASH_LEN = 12


class OntologyError(ValueError):
    """Raised when an ontology file is malformed."""


@dataclass(frozen=True, slots=True)
class EventSpec:
    name: str
    actor: str
    attrs: tuple[str, ...]
    key: str
    is_segment: bool


@dataclass(frozen=True, slots=True)
class Ontology:
    version: int
    sides: tuple[str, ...]
    zones: tuple[str, ...]
    events: tuple[EventSpec, ...]
    macros: tuple[tuple[str, tuple[str, ...]], ...]
    zone_keys: tuple[tuple[str, str], ...]
    digest: str

    @property
    def instant(self) -> tuple[EventSpec, ...]:
        return tuple(e for e in self.events if not e.is_segment)

    @property
    def segments(self) -> tuple[EventSpec, ...]:
        return tuple(e for e in self.events if e.is_segment)

    def spec(self, name: str) -> EventSpec:
        for e in self.events:
            if e.name == name:
                return e
        raise OntologyError(f"unknown class: {name}")


def _canonical(raw: dict[str, Any]) -> str:
    return json.dumps(raw, sort_keys=True, separators=(",", ":"))


def _specs(raw: dict[str, Any], segment: bool) -> list[EventSpec]:
    out: list[EventSpec] = []
    for name, body in (raw or {}).items():
        actor, attrs = body.get("actor"), tuple(body.get("attrs", ()))
        if actor not in _ACTORS:
            raise OntologyError(f"{name}: bad actor {actor!r}")
        if not set(attrs) <= _ATTRS:
            raise OntologyError(f"{name}: bad attrs {attrs!r}")
        if segment and attrs:
            raise OntologyError(f"{name}: segments take no attrs")
        out.append(EventSpec(name, actor, attrs, str(body["key"]), segment))
    return out


def load(path: str | Path) -> Ontology:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    events = _specs(raw.get("instant_events"), False) + _specs(raw.get("segment_events"), True)
    if not events:
        raise OntologyError("no events defined")

    keys = [e.key for e in events]
    reserved = set(raw.get("reserved_keys", ()))
    zk = raw.get("zone_keys", {})
    if len(keys) != len(set(keys)):
        raise OntologyError("duplicate event key")
    forbidden = reserved | set(zk.values())
    if set(keys) & forbidden:
        raise OntologyError(f"event key collides with reserved/zone key: {set(keys) & forbidden}")

    names = {e.name for e in events}
    macros = tuple((k, tuple(v)) for k, v in (raw.get("macros") or {}).items())
    for k, targets in macros:
        if k not in names or not set(targets) <= names:
            raise OntologyError(f"macro {k!r} references unknown class")

    payload = {k: raw[k] for k in sorted(raw) if k not in {"reserved_keys"}}
    digest = hashlib.sha256(_canonical(payload).encode()).hexdigest()[:HASH_LEN]
    return Ontology(
        int(raw["ontology_version"]), tuple(raw["sides"]), tuple(raw["zones"]),
        tuple(events), macros, tuple(sorted(zk.items())), digest,
    )