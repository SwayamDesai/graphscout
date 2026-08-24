"""The closed schema is the Phase 4 contract — these lock its invariants."""

from graphscout.graph.schema import (
    ENTITY_TYPES,
    RELATION_PREDICATES,
    extraction_output_schema,
    is_well_typed,
    relation_type,
)


def test_schema_has_five_entity_types_and_the_escape_hatch() -> None:
    assert len(ENTITY_TYPES) == 5
    assert "associated_with" in RELATION_PREDICATES  # the typed escape hatch exists


def test_is_well_typed_enforces_domain_and_range() -> None:
    assert is_well_typed("born_in", "PERSON", "LOCATION")
    assert not is_well_typed("born_in", "PERSON", "PERSON")  # wrong range
    assert not is_well_typed("born_in", "ORGANIZATION", "LOCATION")  # wrong domain


def test_associated_with_accepts_any_types() -> None:
    assert is_well_typed("associated_with", "PERSON", "EVENT")
    assert is_well_typed("associated_with", "WORK", "LOCATION")


def test_unknown_predicate_is_ill_typed() -> None:
    assert not is_well_typed("nonexistent_predicate", "PERSON", "LOCATION")
    assert relation_type("nonexistent_predicate") is None


def test_output_schema_closes_every_object() -> None:
    schema = extraction_output_schema()

    def all_objects_closed(node: object) -> bool:
        if isinstance(node, dict):
            if node.get("type") == "object" and node.get("additionalProperties") is not False:
                return False
            return all(all_objects_closed(v) for v in node.values())
        if isinstance(node, list):
            return all(all_objects_closed(v) for v in node)
        return True

    assert all_objects_closed(schema)
    # entity type + predicate enums are wired from the schema module
    entity = schema["properties"]["chunks"]["items"]["properties"]["entities"]["items"]
    assert set(entity["properties"]["type"]["enum"]) == set(ENTITY_TYPES)
