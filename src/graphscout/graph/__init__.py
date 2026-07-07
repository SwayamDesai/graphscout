"""Phase 4: knowledge graph — closed-schema extraction, entity resolution, Leiden communities.

Schema is defined BEFORE extraction (5 entity types, ~15 canonical relations).
Extraction: Haiku 4.5, strict structured outputs, 10-paragraph packing, Batches API,
content-hash cached so no paragraph is ever paid for twice.
"""
