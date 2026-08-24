"""The closed knowledge-graph schema — defined *before* extraction, never inferred from it.

A closed schema (fixed entity types + fixed relation predicates) is the deliberate choice
here (ADR-008): open-vocabulary extraction produces near-duplicate relation labels ("is the
capital of" / "capital of" / "serves as capital") that fragment the graph and make
graph_path traversal unreliable. Constraining the model to an enum trades a little recall
for a graph whose edges actually connect. The schema also *types* each relation
(domain -> range), which the extraction prompt uses to keep edges well-formed and which
entity resolution uses to avoid merging across types.

Types and predicates are chosen for MuSiQue's Wikipedia domain — 2-4 hop bridge questions
over people, places, organizations, creative works, and events. `associated_with` is an
explicit typed escape hatch so the model attaches a real but out-of-schema relationship to
the graph instead of forcing it into a wrong predicate or dropping it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# --- Entity types (closed set of 5) ---------------------------------------------------
ENTITY_TYPES: tuple[str, ...] = (
    "PERSON",
    "ORGANIZATION",
    "LOCATION",
    "WORK",  # creative/media work: film, book, song, album, painting, TV series, ...
    "EVENT",  # war, battle, election, tournament, ceremony, ...
)


@dataclass(frozen=True)
class RelationType:
    """One directed predicate and the entity types it connects (subject -> object).

    `domain`/`range` are the *allowed* subject/object entity types. Empty tuple means "any"
    (used only by the `associated_with` escape hatch). They are surfaced in the extraction
    prompt as guidance and then *enforced at parse time* via `is_well_typed`: an edge whose
    endpoint types don't match its predicate is dropped, not loaded."""

    predicate: str
    domain: tuple[str, ...]
    range: tuple[str, ...]
    description: str


# --- Relation predicates (closed set) -------------------------------------------------
# Oriented subject -> object. Kept to a compact, high-signal set; see ADR-008 for why a
# closed predicate vocabulary beats open extraction for graph connectivity.
RELATION_TYPES: tuple[RelationType, ...] = (
    RelationType("born_in", ("PERSON",), ("LOCATION",), "A person was born in a place."),
    RelationType("died_in", ("PERSON",), ("LOCATION",), "A person died in a place."),
    RelationType(
        "located_in",
        ("ORGANIZATION", "LOCATION", "EVENT", "WORK"),
        ("LOCATION",),
        "Something is physically located or set in a place.",
    ),
    RelationType(
        "part_of",
        ("ORGANIZATION", "LOCATION"),
        ("ORGANIZATION", "LOCATION"),
        "A smaller org/place is part of a larger one (subsidiary, district, region).",
    ),
    RelationType(
        "capital_of", ("LOCATION",), ("LOCATION",), "A city is the capital of a region/country."
    ),
    RelationType("spouse_of", ("PERSON",), ("PERSON",), "Two people are/were married."),
    RelationType("parent_of", ("PERSON",), ("PERSON",), "A person is the parent of another."),
    RelationType("sibling_of", ("PERSON",), ("PERSON",), "Two people are siblings."),
    RelationType(
        "member_of",
        ("PERSON",),
        ("ORGANIZATION",),
        "A person belongs to / is employed by / plays for an organization.",
    ),
    RelationType(
        "founded", ("PERSON", "ORGANIZATION"), ("ORGANIZATION",), "Founded/established an org."
    ),
    RelationType(
        "created",
        ("PERSON", "ORGANIZATION"),
        ("WORK",),
        "Authored/directed/composed/produced a creative work.",
    ),
    RelationType(
        "performed_in", ("PERSON",), ("WORK",), "Acted/performed/starred in a creative work."
    ),
    RelationType(
        "owns",
        ("PERSON", "ORGANIZATION"),
        ("ORGANIZATION", "WORK"),
        "Owns a company, brand, or the rights to a work.",
    ),
    RelationType(
        "participated_in",
        ("PERSON", "ORGANIZATION"),
        ("EVENT",),
        "Took part in an event (fought in, competed in, attended).",
    ),
    RelationType("occurred_in", ("EVENT",), ("LOCATION",), "An event took place in a location."),
    RelationType(
        "associated_with",
        (),
        (),
        "A clear, stated relationship that none of the specific predicates fit. Use sparingly.",
    ),
)

RELATION_PREDICATES: tuple[str, ...] = tuple(r.predicate for r in RELATION_TYPES)
_RELATION_BY_PREDICATE: dict[str, RelationType] = {r.predicate: r for r in RELATION_TYPES}

SCHEMA_VERSION = "1"  # bump on any type/predicate change; part of the extraction cache key


def relation_type(predicate: str) -> RelationType | None:
    return _RELATION_BY_PREDICATE.get(predicate)


def is_well_typed(predicate: str, subject_type: str, object_type: str) -> bool:
    """True iff an edge respects the schema's domain/range for its predicate.

    Unknown predicates are ill-typed. An empty domain/range means "any" (the
    `associated_with` escape hatch), which always passes."""
    rt = _RELATION_BY_PREDICATE.get(predicate)
    if rt is None:
        return False
    subject_ok = not rt.domain or subject_type in rt.domain
    object_ok = not rt.range or object_type in rt.range
    return subject_ok and object_ok


# --- Structured-output schema for one packed extraction request -----------------------
# The model returns entities + relations *per chunk* so provenance (which chunk an entity
# came from) is preserved. Relations reference entity names that must appear in the same
# chunk's `entities` list. `additionalProperties: false` everywhere is required by the
# structured-outputs API and also stops the model from inventing extra fields.
def extraction_output_schema() -> dict[str, Any]:
    entity = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "type": {"type": "string", "enum": list(ENTITY_TYPES)},
        },
        "required": ["name", "type"],
        "additionalProperties": False,
    }
    relation = {
        "type": "object",
        "properties": {
            "subject": {"type": "string"},
            "predicate": {"type": "string", "enum": list(RELATION_PREDICATES)},
            "object": {"type": "string"},
        },
        "required": ["subject", "predicate", "object"],
        "additionalProperties": False,
    }
    chunk_result = {
        "type": "object",
        "properties": {
            "chunk_id": {"type": "string"},
            "entities": {"type": "array", "items": entity},
            "relations": {"type": "array", "items": relation},
        },
        "required": ["chunk_id", "entities", "relations"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"chunks": {"type": "array", "items": chunk_result}},
        "required": ["chunks"],
        "additionalProperties": False,
    }
