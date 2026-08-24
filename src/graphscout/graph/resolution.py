"""Entity resolution: collapse surface-form mentions into canonical graph nodes.

Extraction emits one entity per surface form per chunk ("Obama", "Barack Obama", "United
States", "United States of America"). Loading those as-is would fragment the graph and break
multi-hop traversal — the whole point of the graph arm. Resolution merges co-referent
mentions into one node, carrying provenance (which chunks) and aliases forward.

Three tiers, cheapest and highest-precision first (ADR-008), all **scoped within an entity
type** (a PERSON never merges with a LOCATION, even with the same string):

1. **Normalized-exact** — case/punctuation/article-insensitive string equality. Free,
   deterministic, no false merges.
2. **Alias/acronym + unambiguous containment** — "USA" == acronym("United States of
   America"); "Obama" ⊆ "Barack Obama". Containment merges only when the short form is
   contained in exactly one longer form, which preempts the classic bad merge (both "George
   Bush" and "Laura Bush" contain "Bush" — ambiguous, so left separate).
3. **Embedding fallback** — for the rest, merge pairs whose canonical-name embeddings are
   very close *and* whose strings are also close (a character-similarity gate rejects
   semantically-adjacent-but-distinct names like "New York"/"New Jersey"). Optional and
   injected, so unit tests run without loading the embedding model; the build passes the same
   local bge-small used for retrieval, so it stays free.

Output is deterministic given the same extractions + thresholds: node ids are content hashes
of the canonical key, so re-running produces a byte-identical graph (idempotent load).
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

from graphscout.graph.extraction import ChunkExtraction

# Dropped when normalizing names and when computing acronyms/containment. Small and
# domain-generic (articles, conjunctions, of/and) — not a full stopword list.
_NAME_STOPWORDS = frozenset({"the", "of", "and", "a", "an"})
_PUNCT = re.compile(r"[^\w\s]")
_WS = re.compile(r"\s+")

DEFAULT_SIM_THRESHOLD = 0.90  # cosine on canonical-name embeddings
DEFAULT_CHAR_GATE = 0.60  # SequenceMatcher ratio; rejects distinct names that embed close

EmbedFn = Callable[[list[str]], np.ndarray]


@dataclass(frozen=True)
class ResolvedEntity:
    entity_id: str
    name: str  # canonical display form
    type: str
    aliases: tuple[str, ...]  # every merged surface form (sorted)
    mention_count: int  # chunks this entity appeared in
    chunk_ids: tuple[str, ...]  # provenance (sorted)


@dataclass(frozen=True)
class ResolvedRelation:
    subject_id: str
    predicate: str
    object_id: str
    count: int
    chunk_ids: tuple[str, ...]  # chunks that stated this edge (sorted)


@dataclass(frozen=True)
class ResolutionResult:
    entities: tuple[ResolvedEntity, ...]
    relations: tuple[ResolvedRelation, ...]


def normalize_name(name: str) -> str:
    """Lowercase, strip punctuation, drop leading articles, collapse whitespace."""
    n = _PUNCT.sub(" ", name.lower())
    n = _WS.sub(" ", n).strip()
    tokens = n.split()
    while tokens and tokens[0] in {"the", "a", "an"}:
        tokens.pop(0)
    return " ".join(tokens)


def _significant_tokens(normalized: str) -> tuple[str, ...]:
    return tuple(t for t in normalized.split() if t not in _NAME_STOPWORDS)


def _acronym(normalized: str) -> str:
    toks = _significant_tokens(normalized)
    return "".join(t[0] for t in toks) if len(toks) > 1 else ""


class _UnionFind:
    def __init__(self, keys: Sequence[str]) -> None:
        self._parent = {k: k for k in keys}

    def find(self, k: str) -> str:
        root = k
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[k] != root:  # path compression
            self._parent[k], k = root, self._parent[k]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Deterministic root: smaller key wins, so ids don't depend on merge order.
            lo, hi = sorted((ra, rb))
            self._parent[hi] = lo


@dataclass
class _RawEntity:
    """A normalized-exact group: one entry per (type, normalized_name)."""

    type: str
    normalized: str
    surfaces: dict[str, int]  # surface form -> mention count
    chunk_ids: set[str]

    @property
    def key(self) -> str:
        return f"{self.type}\t{self.normalized}"

    @property
    def mention_count(self) -> int:
        return sum(self.surfaces.values())

    @property
    def display(self) -> str:
        """Canonical surface: most-mentioned, then longest, then lexical — deterministic."""
        return max(self.surfaces, key=lambda s: (self.surfaces[s], len(s), s))


def _aggregate(extractions: Sequence[ChunkExtraction]) -> dict[str, _RawEntity]:
    groups: dict[str, _RawEntity] = {}
    for ex in extractions:
        for e in ex.entities:
            norm = normalize_name(e.name)
            if not norm:
                continue
            key = f"{e.type}\t{norm}"
            grp = groups.get(key)
            if grp is None:
                grp = groups[key] = _RawEntity(e.type, norm, {}, set())
            grp.surfaces[e.name] = grp.surfaces.get(e.name, 0) + 1
            grp.chunk_ids.add(ex.chunk_id)
    return groups


def _merge_acronym_and_containment(by_type: dict[str, list[_RawEntity]], uf: _UnionFind) -> None:
    for group in by_type.values():
        norm_to_key = {g.normalized: g.key for g in group}
        sig = {g.key: set(_significant_tokens(g.normalized)) for g in group}
        for g in group:
            # Acronym: "usa" == acronym of "united states of america".
            acr = _acronym(g.normalized)
            if acr and acr in norm_to_key and norm_to_key[acr] != g.key:
                uf.union(g.key, norm_to_key[acr])
        # Unambiguous containment: short sig-token set ⊂ exactly one longer sig-token set.
        for g in group:
            if not sig[g.key]:
                continue
            supersets = [h.key for h in group if h.key != g.key and sig[g.key] < sig[h.key]]
            if len(supersets) == 1:
                uf.union(g.key, supersets[0])


def _block_key(normalized: str) -> str:
    """Blocking key for the embedding tier: the normalized name's first few characters.

    A naive all-pairs comparison within an entity type is O(n^2) in both memory and time — at
    corpus scale a single type can have tens of thousands of entities, so the dense similarity
    matrix would be gigabytes and OOM the (free) graph stage. Blocking restricts comparisons
    to entities sharing a prefix, which is where near-duplicate surface forms actually live
    (spelling/diacritic/format variants: "beyonce"/"beyoncé", "organisation"/"organization").
    It trades recall on word-order variants (already largely handled by the containment tier)
    for a bounded, laptop-safe pass."""
    return normalized[:_BLOCK_PREFIX]


_BLOCK_PREFIX = 4
_MAX_BLOCK = 400  # embedding a single block larger than this is skipped (see below)


def _merge_embeddings(
    by_type: dict[str, list[_RawEntity]],
    uf: _UnionFind,
    embed_fn: EmbedFn,
    sim_threshold: float,
    char_gate: float,
) -> None:
    for group in by_type.values():
        blocks: dict[str, list[_RawEntity]] = defaultdict(list)
        for g in group:
            blocks[_block_key(g.normalized)].append(g)
        for block in blocks.values():
            # A prefix block should be small; if a pathological one isn't, skip it rather than
            # build a huge matrix — the deterministic tiers already merged the exact/acronym/
            # containment cases, so the embedding tier is a bounded best-effort pass.
            if not 2 <= len(block) <= _MAX_BLOCK:
                continue
            names = [g.display for g in block]
            vecs = embed_fn(names)  # assumed L2-normalized (bge default) -> dot == cosine
            sims = vecs @ vecs.T
            for i in range(len(block)):
                for j in range(i + 1, len(block)):
                    if sims[i, j] < sim_threshold:
                        continue
                    if _char_ratio(block[i].normalized, block[j].normalized) < char_gate:
                        continue
                    uf.union(block[i].key, block[j].key)


def _char_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def _entity_id(type_: str, normalized: str) -> str:
    return "ent:" + hashlib.sha1(f"{type_}|{normalized}".encode()).hexdigest()[:16]


def resolve(
    extractions: Sequence[ChunkExtraction],
    *,
    embed_fn: EmbedFn | None = None,
    sim_threshold: float = DEFAULT_SIM_THRESHOLD,
    char_gate: float = DEFAULT_CHAR_GATE,
) -> ResolutionResult:
    """Resolve extracted mentions into canonical entities + relations (see module docstring)."""
    groups = _aggregate(extractions)
    by_type: dict[str, list[_RawEntity]] = defaultdict(list)
    for g in groups.values():
        by_type[g.type].append(g)

    uf = _UnionFind(list(groups.keys()))
    _merge_acronym_and_containment(by_type, uf)
    if embed_fn is not None:
        _merge_embeddings(by_type, uf, embed_fn, sim_threshold, char_gate)

    # Build clusters keyed by union-find root.
    clusters: dict[str, list[_RawEntity]] = defaultdict(list)
    for g in groups.values():
        clusters[uf.find(g.key)].append(g)

    # Canonical entity per cluster; also a raw (type, surface) -> entity_id map for relations.
    entities: list[ResolvedEntity] = []
    surface_to_id: dict[tuple[str, str], str] = {}
    for members in clusters.values():
        rep = max(members, key=lambda g: (g.mention_count, len(g.normalized), g.normalized))
        eid = _entity_id(rep.type, rep.normalized)
        surfaces: dict[str, int] = defaultdict(int)
        chunk_ids: set[str] = set()
        for m in members:
            for s, c in m.surfaces.items():
                surfaces[s] += c
                surface_to_id[(m.type, s)] = eid
            chunk_ids |= m.chunk_ids
        entities.append(
            ResolvedEntity(
                entity_id=eid,
                name=rep.display,
                type=rep.type,
                aliases=tuple(sorted(surfaces)),
                mention_count=sum(surfaces.values()),
                chunk_ids=tuple(sorted(chunk_ids)),
            )
        )

    relations = _resolve_relations(extractions, surface_to_id)
    entities.sort(key=lambda e: e.entity_id)
    return ResolutionResult(tuple(entities), tuple(relations))


def _resolve_relations(
    extractions: Sequence[ChunkExtraction],
    surface_to_id: dict[tuple[str, str], str],
) -> list[ResolvedRelation]:
    """Map each extracted relation to canonical endpoint ids and aggregate duplicates.

    A relation's subject/object surface forms are looked up in the same chunk's entity set
    (extraction guarantees they were listed there), so we know each endpoint's type. Edges
    that self-loop after resolution (subject and object merged to one node) are dropped."""
    # entity type lookup per (chunk, surface) — needed to resolve the endpoint's id.
    type_by_chunk_surface: dict[tuple[str, str], str] = {}
    for ex in extractions:
        for e in ex.entities:
            type_by_chunk_surface[(ex.chunk_id, e.name)] = e.type

    agg: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for ex in extractions:
        for r in ex.relations:
            s_type = type_by_chunk_surface.get((ex.chunk_id, r.subject))
            o_type = type_by_chunk_surface.get((ex.chunk_id, r.object))
            if s_type is None or o_type is None:
                continue
            s_id = surface_to_id.get((s_type, r.subject))
            o_id = surface_to_id.get((o_type, r.object))
            if s_id is None or o_id is None or s_id == o_id:
                continue
            agg[(s_id, r.predicate, o_id)].append(ex.chunk_id)

    relations = [
        ResolvedRelation(
            subject_id=s,
            predicate=p,
            object_id=o,
            count=len(chunks),
            chunk_ids=tuple(sorted(set(chunks))),
        )
        for (s, p, o), chunks in agg.items()
    ]
    relations.sort(key=lambda r: (r.subject_id, r.predicate, r.object_id))
    return relations
