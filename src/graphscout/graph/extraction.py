"""Entity/relation extraction: pack corpus chunks, run Haiku over the Batches API, parse.

Design points:
- **Packing.** ~10 chunks per request amortizes the (cached) system prompt over many chunks
  and cuts request count ~10x — the batch-cost lever from ADR-006. Pack size is bounded by
  an input-token budget so a few very long chunks don't blow the request context.
- **Prompt caching.** The system prefix (extraction instructions + the schema block) is
  byte-identical across every request, so it's sent with `cache_system=True` and read at
  ~0.1x after the first request in the batch.
- **Structured output.** The closed schema is enforced by `output_schema`, so parsing is a
  plain `json.loads` with light validation, not brittle free-text scraping.
- **Idempotent + resumable.** Each pack is one cache-keyed request (key includes the schema
  version). Re-running extraction serves completed packs from disk and only submits the
  misses — an interrupted batch resumes for free (pre-mortem mitigation #2).

The Postgres chunk read and the batch submission are separated so the whole pipeline up to
the paid boundary (building packs, projecting cost) runs without spending.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

import psycopg

from graphscout.graph.schema import (
    ENTITY_TYPES,
    RELATION_TYPES,
    SCHEMA_VERSION,
    extraction_output_schema,
    is_well_typed,
)
from graphscout.llm.client import LLMClient, LLMRequest
from graphscout.prompt_loader import load_prompt

EXTRACTION_PROMPT = "extraction.md"
DEFAULT_PACK_SIZE = 10
# A pack's chunk texts must fit comfortably under this so the request stays cheap and the
# model isn't truncated. Chunks are ~400 tokens each; 10 fit with room for the schema.
DEFAULT_PACK_TOKEN_BUDGET = 6000


@dataclass(frozen=True)
class ChunkRow:
    """The minimal chunk fields extraction needs (title gives the model disambiguation)."""

    chunk_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Entity:
    name: str
    type: str


@dataclass(frozen=True)
class Relation:
    subject: str
    predicate: str
    object: str


@dataclass(frozen=True)
class ChunkExtraction:
    """What one chunk yielded — provenance for every entity/relation is this chunk_id."""

    chunk_id: str
    entities: tuple[Entity, ...]
    relations: tuple[Relation, ...]


def build_system_prompt() -> tuple[str, str]:
    """Extraction instructions + the schema block, appended from schema.py so the prompt and
    the code can't drift. Returns (text, prompt_file_hash) — the hash is of the .md file only
    (its provenance identity); the appended schema block is versioned by SCHEMA_VERSION."""
    base, digest = load_prompt(EXTRACTION_PROMPT)
    lines = ["", "## Entity types", ""]
    lines += [f"- `{t}`" for t in ENTITY_TYPES]
    lines += ["", "## Relation predicates (subject type → object type)", ""]
    for rt in RELATION_TYPES:
        dom = "/".join(rt.domain) if rt.domain else "any"
        rng = "/".join(rt.range) if rt.range else "any"
        lines.append(f"- `{rt.predicate}` ({dom} → {rng}): {rt.description}")
    return base + "\n".join(lines) + "\n", digest


def pack_chunks(
    chunks: Sequence[ChunkRow],
    *,
    pack_size: int = DEFAULT_PACK_SIZE,
    token_budget: int = DEFAULT_PACK_TOKEN_BUDGET,
) -> Iterator[list[ChunkRow]]:
    """Group chunks into packs of <= pack_size, also cutting a pack early if adding the next
    chunk would exceed the token budget. A single chunk over budget still ships alone (never
    dropped). Token count is a cheap word-count proxy — exact billing uses count_tokens."""
    pack: list[ChunkRow] = []
    used = 0
    for c in chunks:
        cost = _approx_tokens(c.text) + _approx_tokens(c.title)
        if pack and (len(pack) >= pack_size or used + cost > token_budget):
            yield pack
            pack, used = [], 0
        pack.append(c)
        used += cost
    if pack:
        yield pack


def _approx_tokens(text: str) -> int:
    # ~0.75 words/token → ~1.33 tokens/word; a proxy for packing only, not for cost.
    return int(len(text.split()) * 1.33) + 1


def format_pack(chunks: Sequence[ChunkRow]) -> str:
    """The user message for a pack: each chunk tagged with its id and title."""
    blocks = [f"[chunk_id: {c.chunk_id}] {c.title}\n{c.text}" for c in chunks]
    return "Extract from the following chunks:\n\n" + "\n\n---\n\n".join(blocks)


def _pack_custom_id(pack: Sequence[ChunkRow]) -> str:
    """A Batches-API-safe custom_id (must match ^[a-zA-Z0-9_-]{1,64}$). Chunk ids can contain
    ':' / '#', so we hash the pack's first chunk id (unique per pack, since packs partition
    the ordered chunk list) rather than embed it raw."""
    return "extract_" + hashlib.sha1(pack[0].chunk_id.encode()).hexdigest()[:24]


def build_extraction_request(
    pack: Sequence[ChunkRow], *, model: str, system: str, max_tokens: int = 8192
) -> LLMRequest:
    # max_tokens is generous (8192) because a pack of 10 entity-dense chunks can emit a lot of
    # JSON; a too-small cap truncates the response into invalid JSON. run_extraction still
    # guards truncation, but headroom keeps it rare. The chunk-id set rides on `metadata`
    # (never sent to the API, not part of the cache key) so parse validation doesn't have to
    # scrape it back out of the prompt text.
    return LLMRequest(
        custom_id=_pack_custom_id(pack),
        system=system,
        messages=[{"role": "user", "content": format_pack(pack)}],
        model=model,
        max_tokens=max_tokens,
        output_schema=extraction_output_schema(),
        schema_version=SCHEMA_VERSION,
        cache_system=True,  # stable schema prefix -> cache read at ~0.1x within the batch
        metadata={"chunk_ids": [c.chunk_id for c in pack]},
    )


def build_requests(
    chunks: Sequence[ChunkRow], *, model: str, system: str, pack_size: int = DEFAULT_PACK_SIZE
) -> list[LLMRequest]:
    return [
        build_extraction_request(pack, model=model, system=system)
        for pack in pack_chunks(chunks, pack_size=pack_size)
    ]


def parse_extraction(text: str, *, valid_chunk_ids: set[str]) -> list[ChunkExtraction]:
    """Parse one pack's structured JSON into ChunkExtraction rows.

    Defensive by design (one bad response must not kill a 30k-chunk batch):
    - empty/refused text -> [] (the pack's chunks simply contribute nothing).
    - malformed JSON (e.g. a truncated response) -> [] rather than raising. Structured output
      only guarantees valid JSON on a *complete* generation; run_extraction additionally skips
      responses that stopped on `max_tokens`, so this is the belt to that suspenders.
    - a non-object top level (array/scalar) -> [].
    - unknown entity types are dropped, and relations are dropped unless the predicate is in
      the closed set AND the edge is well-typed for that predicate (schema domain/range) AND
      both endpoints are entities extracted from the same chunk. This is where the "mistyped
      edges are dropped" guarantee (ADR-008) is actually enforced.
    - chunk_ids the model echoes that weren't in the pack are ignored.
    """
    if not text.strip():
        return []
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, dict):
        return []
    out: list[ChunkExtraction] = []
    for ch in data.get("chunks", []):
        if not isinstance(ch, dict):
            continue
        cid = str(ch.get("chunk_id", ""))
        if cid not in valid_chunk_ids:
            continue
        entities: list[Entity] = []
        type_by_name: dict[str, str] = {}
        for e in ch.get("entities", []):
            name, etype = str(e.get("name", "")).strip(), str(e.get("type", ""))
            if name and etype in ENTITY_TYPES:
                entities.append(Entity(name=name, type=etype))
                type_by_name[name] = etype
        relations: list[Relation] = []
        for r in ch.get("relations", []):
            s, p, o = (
                str(r.get("subject", "")).strip(),
                str(r.get("predicate", "")),
                str(r.get("object", "")).strip(),
            )
            if s not in type_by_name or o not in type_by_name or s == o:
                continue  # dangling or self edge
            if is_well_typed(p, type_by_name[s], type_by_name[o]):
                relations.append(Relation(subject=s, predicate=p, object=o))
        out.append(ChunkExtraction(cid, tuple(_dedup(entities)), tuple(_dedup(relations))))
    return out


def _dedup[T](items: list[T]) -> list[T]:
    """Stable de-dup of frozen dataclasses within one chunk (the model may repeat)."""
    seen: set[T] = set()
    out: list[T] = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out


def load_chunk_rows(conn: psycopg.Connection, *, limit: int | None = None) -> list[ChunkRow]:
    """Read all corpus chunks (ordered for deterministic packing -> stable cache keys)."""
    sql = "SELECT chunk_id, title, parent_text FROM chunks ORDER BY chunk_id"
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    with conn.cursor() as cur:
        cur.execute(sql)
        return [ChunkRow(chunk_id=r[0], title=r[1], text=r[2]) for r in cur.fetchall()]


def order_gold_first(
    rows: Sequence[ChunkRow], priority_titles: set[str], *, max_chunks: int | None = None
) -> list[ChunkRow]:
    """Legacy budget/reproduction mode: gold-evidence articles first, then cap.

    Do not use this for unbiased benchmark claims. It intentionally uses eval labels to
    guarantee graph coverage under a budget cap, which is useful for old exploratory runs but
    not for a production-style graph evaluation. Use `order_neutral_sample` instead.
    """
    gold = [r for r in rows if r.title in priority_titles]
    rest = [r for r in rows if r.title not in priority_titles]
    ordered = gold + rest
    return ordered[:max_chunks] if max_chunks is not None else ordered


def order_neutral_sample(
    rows: Sequence[ChunkRow], *, seed: str, max_chunks: int | None = None
) -> list[ChunkRow]:
    """Order chunks by a stable hash of chunk_id, independent of eval labels.

    This is the unbiased budget mode for graph builds: a capped graph should be a deterministic
    sample of the corpus, not a prefix ordered by article title and not a gold-evidence-first
    list. The seed is recorded in the graph build artifact so the same scope can be reproduced.
    """

    def key(row: ChunkRow) -> str:
        return hashlib.sha256(f"{seed}\0{row.chunk_id}".encode()).hexdigest()

    ordered = sorted(rows, key=key)
    return ordered[:max_chunks] if max_chunks is not None else ordered


@dataclass(frozen=True)
class ExtractionStats:
    """Observability for one extraction run — real usage, so a smoke run's measured cost can
    be extrapolated to the full corpus before committing to the big batch."""

    packs: int
    parsed_packs: int
    truncated: int
    billed_input_tokens: int  # excludes cache hits — what actually cost money
    billed_output_tokens: int


def run_extraction(
    client: LLMClient, requests: Sequence[LLMRequest]
) -> tuple[list[ChunkExtraction], ExtractionStats]:
    """Submit the (cache-aware) batch and parse every result. PAID: only cache-missing
    requests are billed. Caller is responsible for the cost-approval gate before this runs.

    Responses that stopped on `max_tokens` are truncated (invalid/partial JSON) and skipped
    with a warning rather than parsed — a re-run with more headroom or a cleared cache picks
    them back up. Returns the parsed extractions plus real token usage (billed = cache misses
    only) so the caller can report actual cost, not just the pre-flight estimate."""
    valid_by_request = {req.custom_id: set(req.metadata["chunk_ids"]) for req in requests}
    results = client.batch_complete(list(requests))
    extractions: list[ChunkExtraction] = []
    truncated = parsed = billed_in = billed_out = 0
    for custom_id, result in results.items():
        if not result.cached:
            billed_in += result.input_tokens
            billed_out += result.output_tokens
        if result.stop_reason == "max_tokens":
            truncated += 1
            continue
        extractions.extend(
            parse_extraction(result.text, valid_chunk_ids=valid_by_request[custom_id])
        )
        parsed += 1
    if truncated:
        print(
            f"[extraction] {truncated} pack(s) truncated at max_tokens and skipped. These are "
            "cached with their stop_reason, so a plain re-run skips them again — run "
            "`build repair --yes` to re-issue just those packs at higher max_tokens.",
            file=sys.stderr,
        )
    stats = ExtractionStats(
        packs=len(requests),
        parsed_packs=parsed,
        truncated=truncated,
        billed_input_tokens=billed_in,
        billed_output_tokens=billed_out,
    )
    return extractions, stats


def find_truncated(client: LLMClient, requests: Sequence[LLMRequest]) -> list[LLMRequest]:
    """Requests whose cached response stopped on `max_tokens` (truncated → skipped by
    run_extraction). Read-only, never spends — safe to call in a free/estimate path."""
    out = []
    for req in requests:
        hit = client.cached(req)
        if hit is not None and hit.stop_reason == "max_tokens":
            out.append(req)
    return out


def repair_truncated(
    client: LLMClient, requests: Sequence[LLMRequest], *, repair_max_tokens: int = 16384
) -> int:
    """Re-issue each truncated pack as a single call with more output headroom, then overwrite
    the *original* request's cache entry with the good response — so a later (unchanged) build
    serves the full extraction instead of re-skipping the truncated one. PAID (one small
    non-batch call per truncated pack; gate on --yes upstream). Returns how many were repaired.

    Idempotent: a pack that now stops on `end_turn` is no longer truncated, so a second run
    finds nothing. A pack still truncated at the higher cap is left as-is and reported.
    """
    targets = find_truncated(client, requests)
    repaired = 0
    for req in targets:
        bigger = replace(req, max_tokens=repair_max_tokens)  # different cache key (new call)
        result = client.complete(bigger)
        if result.stop_reason == "max_tokens":
            print(
                f"[repair] pack {req.custom_id} still truncated at max_tokens="
                f"{repair_max_tokens}; leaving as-is (raise repair_max_tokens or split the pack).",
                file=sys.stderr,
            )
            continue
        client.store(req, result)  # overwrite the original (truncated) key with the full result
        repaired += 1
    return repaired
