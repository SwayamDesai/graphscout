"""Phase 4 knowledge-graph build CLI: extraction -> resolution -> Neo4j -> Leiden -> summaries.

Staged so the free work and the two paid boundaries are explicit and never crossed by
accident (ADR-006 spend safety; [[graphscout-spend-approval]]):

    estimate   (default, FREE)  build packs, project extraction cost, print, stop.
    extract    (PAID, --yes)    run Haiku extraction over the corpus (only misses billed).
    graph      (FREE)           resolve + load to Neo4j + Leiden. Refuses to run if
                                extraction isn't fully cached (would imply spend).
    summarize  (PAID, --yes)    project + run community summaries, write them back.

`estimate` and `graph` never spend. `extract`/`summarize` refuse to spend without `--yes`
and print a projected cost first. count_tokens (used for the projection) is free of charge.

    uv run python -m graphscout.graph.build                 # estimate neutral extraction cost
    uv run python -m graphscout.graph.build extract --yes   # run extraction (after approval)
    uv run python -m graphscout.graph.build graph           # resolve + load + communities
    uv run python -m graphscout.graph.build summarize --yes # community summaries
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import psycopg

from graphscout.config import settings
from graphscout.evals import provenance
from graphscout.evals.dataset import load_gold_map
from graphscout.graph import extraction, neo4j_loader, schema, summaries
from graphscout.graph.resolution import ResolutionResult, resolve
from graphscout.ingestion.embedder import Embedder
from graphscout.ingestion.indexer import connect as pg_connect
from graphscout.llm.client import LLMClient, LLMRequest
from graphscout.llm.pricing import estimate_cost

BUILD_RECORDS_DIR = Path(__file__).resolve().parents[3] / "evals" / "graph_builds"

# Measured on the 100-chunk smoke run (28,653 output tokens / 10 packs). The pre-flight cost
# projection uses this instead of a blind guess — extraction JSON for a pack of 10 entity-dense
# chunks runs ~3x longer than a naive 900-token assumption, and an honest projection is the
# whole point of the paid boundary (ADR-006 / [[graphscout-spend-approval]]).
MEASURED_OUTPUT_TOKENS_PER_PACK = 2900
DEFAULT_SCOPE_SEED = "graphscout-neutral-v1"
ScopeMode = str


def _gold_article_titles(conn: psycopg.Connection) -> set[str]:
    """Titles of every article holding gold evidence for any eval question.

    These are used only for reporting coverage in neutral graph builds, or for explicitly
    requested legacy `gold_first` scopes. They must not drive benchmark graph selection.
    """
    gold_map = load_gold_map()
    gold_ids = [
        cid
        for sets in gold_map.values()
        for grp in sets
        for cid in grp
        if not cid.startswith("goldfb:")  # fallback chunks aren't in the corpus table
    ]
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT title FROM chunks WHERE chunk_id = ANY(%s)", (gold_ids,))
        return {r[0] for r in cur.fetchall()}


def _extraction_requests(
    client_model: str,
    *,
    max_chunks: int | None = None,
    scope_mode: ScopeMode = "neutral",
    scope_seed: str = DEFAULT_SCOPE_SEED,
) -> tuple[list[LLMRequest], int, int]:
    """Build extraction requests over a reproducible graph scope.

    Neutral mode is the benchmark-safe default: capped builds use a deterministic hash sample
    independent of eval labels. `gold_first` exists only to reproduce old budget experiments.
    Returns (requests, n_chunks_in_scope, n_gold_article_chunks_in_scope).
    """
    system, _ = extraction.build_system_prompt()
    with pg_connect(settings.postgres_dsn) as conn:
        rows = extraction.load_chunk_rows(conn)
        gold_titles = _gold_article_titles(conn)
    if scope_mode == "gold_first":
        rows = extraction.order_gold_first(rows, gold_titles, max_chunks=max_chunks)
    elif scope_mode == "neutral":
        rows = extraction.order_neutral_sample(rows, seed=scope_seed, max_chunks=max_chunks)
    else:
        raise ValueError(f"unknown graph scope mode: {scope_mode}")
    n_gold = sum(1 for r in rows if r.title in gold_titles)
    requests = extraction.build_requests(rows, model=client_model, system=system)
    return requests, len(rows), n_gold


def _new_client() -> LLMClient:
    return LLMClient(cache_dir=settings.llm_cache_dir, default_model=settings.model_extraction)


def _scope_line(
    n_chunks: int,
    n_gold: int,
    max_chunks: int | None,
    *,
    scope_mode: ScopeMode,
    scope_seed: str,
) -> str:
    cap = f", capped at {max_chunks}" if max_chunks is not None else " (full corpus)"
    if scope_mode == "neutral":
        policy = f"neutral hash sample, seed={scope_seed!r}"
        coverage = "reported for audit only"
    else:
        policy = "legacy gold-first ordering"
        coverage = "gold labels influenced scope selection"
    return (
        f"Scope: {n_chunks} chunks{cap} — mode={scope_mode} ({policy}); "
        f"includes {n_gold} gold-article chunks ({coverage})"
    )


def _scope_hint(args: argparse.Namespace) -> str:
    parts = [f" --scope-mode {args.scope_mode}"]
    if args.scope_mode == "neutral":
        parts.append(f" --scope-seed {args.scope_seed}")
    if args.max_chunks is not None:
        parts.append(f" --max-chunks {args.max_chunks}")
    return "".join(parts)


def cmd_estimate(args: argparse.Namespace) -> int:
    client = _new_client()
    requests, n_chunks, n_gold = _extraction_requests(
        settings.model_extraction,
        max_chunks=args.max_chunks,
        scope_mode=args.scope_mode,
        scope_seed=args.scope_seed,
    )
    uncached = client.uncached_count(requests)
    print(
        _scope_line(
            n_chunks,
            n_gold,
            args.max_chunks,
            scope_mode=args.scope_mode,
            scope_seed=args.scope_seed,
        )
    )
    print(f"Extraction requests:  {len(requests)} packs (~{extraction.DEFAULT_PACK_SIZE}/pack)")
    print(f"Already cached:        {len(requests) - uncached}")
    print(f"To be billed (misses): {uncached}")
    if uncached:
        cost = client.estimate_requests_cost(
            requests, batch=True, assumed_output_tokens=MEASURED_OUTPUT_TOKENS_PER_PACK
        )
        print(f"\nProjected extraction cost (Haiku, batch, measured output rate): ~${cost:.2f}")
        print(f"PAID BOUNDARY — re-run with:  build extract --yes{_scope_hint(args)}   to spend.")
    else:
        print("\nAll packs cached — extraction would cost $0. Run:  build graph")
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    client = _new_client()
    requests, n_chunks, n_gold = _extraction_requests(
        settings.model_extraction,
        max_chunks=args.max_chunks,
        scope_mode=args.scope_mode,
        scope_seed=args.scope_seed,
    )
    uncached = client.uncached_count(requests)
    cost = client.estimate_requests_cost(
        requests, batch=True, assumed_output_tokens=MEASURED_OUTPUT_TOKENS_PER_PACK
    )
    print(
        _scope_line(
            n_chunks,
            n_gold,
            args.max_chunks,
            scope_mode=args.scope_mode,
            scope_seed=args.scope_seed,
        )
    )
    print(f"{len(requests)} packs, {uncached} to bill, projected ~${cost:.2f}")
    if uncached and not args.yes:
        print("Refusing to spend without --yes (ADR-006).", file=sys.stderr)
        return 1
    # Budget guardrail: refuse to submit a batch whose *projected* cost (measured output rate,
    # cache misses only) exceeds --max-cost. It bounds the projection, not the realized spend —
    # the Batches API submits all misses atomically, so once submitted there is no mid-batch
    # stop. The projection is honest (calibrated on the smoke run), and cache misses are what
    # actually bill, so in practice this keeps a mis-scoped run from ever being submitted.
    if cost > args.max_cost:
        print(
            f"Projected ${cost:.2f} exceeds the ceiling ${args.max_cost:.2f}. "
            f"Re-run with --max-cost above ${cost:.2f} to authorize this spend.",
            file=sys.stderr,
        )
        return 1
    extractions, stats = extraction.run_extraction(client, requests)
    n_ent = sum(len(e.entities) for e in extractions)
    n_rel = sum(len(e.relations) for e in extractions)
    actual = estimate_cost(
        settings.model_extraction,
        stats.billed_input_tokens,
        stats.billed_output_tokens,
        batch=True,
    )
    print(
        f"Extracted {n_ent} entity mentions, {n_rel} relations from {len(extractions)} chunks "
        f"({stats.parsed_packs}/{stats.packs} packs parsed, {stats.truncated} truncated)."
    )
    print(
        f"Actual billed: {stats.billed_input_tokens} in / {stats.billed_output_tokens} out "
        f"tokens = ${actual:.2f}."
    )
    return 0


def cmd_graph(args: argparse.Namespace) -> int:
    client = _new_client()
    requests, _n, _g = _extraction_requests(
        settings.model_extraction,
        max_chunks=args.max_chunks,
        scope_mode=args.scope_mode,
        scope_seed=args.scope_seed,
    )
    uncached = client.uncached_count(requests)
    if uncached:
        print(
            f"{uncached} extraction packs are not cached — run "
            f"`build extract --yes{_scope_hint(args)}` first "
            "(use the same scope arguments you extracted with). The graph stage is free.",
            file=sys.stderr,
        )
        return 1

    truncated = extraction.find_truncated(client, requests)  # read-only, free
    if truncated:
        print(
            f"note: {len(truncated)} pack(s) are cached-but-truncated and will be dropped from "
            "the graph. Run `build repair --yes` first for full coverage.",
            file=sys.stderr,
        )
    extractions, _stats = extraction.run_extraction(client, requests)  # all cache hits -> free
    embedder = Embedder(settings.embedding_model)
    result = resolve(extractions, embed_fn=lambda names: embedder.encode(names))
    print(f"Resolved {len(result.entities)} entities, {len(result.relations)} relations.")

    driver = neo4j_loader.connect(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
    try:
        neo4j_loader.init_constraints(driver)
        neo4j_loader.clear_graph(driver)
        neo4j_loader.load_graph(driver, result.entities, result.relations)
        stats = neo4j_loader.run_leiden(driver)
        print(
            f"Loaded graph. Leiden: {stats.community_count} communities over "
            f"{stats.node_count} nodes (modularity {stats.modularity:.3f})."
        )
    finally:
        driver.close()

    record_path = _write_build_record(args, result, stats, n_chunks=_n, n_gold=_g)
    print(f"Wrote build record: {record_path}")
    return 0


def _write_build_record(
    args: argparse.Namespace,
    result: ResolutionResult,
    stats: neo4j_loader.LeidenStats,
    *,
    n_chunks: int,
    n_gold: int,
) -> Path:
    """Persist a provenance-stamped record of this graph build (git sha, prompt/schema versions,
    scope, graph metrics) so a build is reproducible and comparable — the same discipline the
    eval RunRecord follows, applied to the artifact instead of a score."""
    ents_by_type: dict[str, int] = {}
    for e in result.entities:
        ents_by_type[e.type] = ents_by_type.get(e.type, 0) + 1
    record = {
        "kind": "graph_build",
        "created_at": datetime.now(UTC).isoformat(),
        "git_sha": provenance.git_sha(),
        "schema_version": schema.SCHEMA_VERSION,
        "extraction_prompt_hash": provenance.prompt_hash("prompts/extraction.md"),
        "model_ids": {
            "extraction": settings.model_extraction,
            "embedding": settings.embedding_model,
        },
        "scope": {
            "mode": args.scope_mode,
            "seed": args.scope_seed if args.scope_mode == "neutral" else None,
            "selection_policy": (
                "deterministic_hash_sample_independent_of_eval_labels"
                if args.scope_mode == "neutral"
                else "legacy_gold_article_first"
            ),
            "max_chunks": args.max_chunks,
            "chunks_in_scope": n_chunks,
            "gold_article_chunks": n_gold,
        },
        "graph": {
            "entities": len(result.entities),
            "relations": len(result.relations),
            "entities_by_type": ents_by_type,
            "communities": stats.community_count,
            "nodes_with_community": stats.node_count,
            "modularity": round(stats.modularity, 4),
        },
    }
    BUILD_RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    path = BUILD_RECORDS_DIR / f"graph_build_{ts}.json"
    path.write_text(json.dumps(record, indent=2))
    return path


def cmd_summarize(args: argparse.Namespace) -> int:
    client = _new_client()
    driver = neo4j_loader.connect(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
    try:
        communities = neo4j_loader.read_communities(driver)
        targets = summaries.summarizable(communities)
        system, _ = summaries.load_system_prompt()
        requests = summaries.build_requests(
            communities, model=settings.model_extraction, system=system
        )
        uncached = client.uncached_count(requests)
        cost = client.estimate_requests_cost(requests, batch=True, assumed_output_tokens=200)
        print(f"{len(targets)} communities to summarize, {uncached} to bill, ~${cost:.2f}")
        if uncached and not args.yes:
            print("Refusing to spend without --yes (ADR-006).", file=sys.stderr)
            return 1
        if cost > args.max_cost:
            print(
                f"Projected ${cost:.2f} exceeds the ceiling ${args.max_cost:.2f}. "
                f"Re-run with --max-cost above ${cost:.2f} to authorize.",
                file=sys.stderr,
            )
            return 1
        summs = summaries.run_summaries(client, communities, model=settings.model_extraction)
        summaries.write_summaries(driver, summs)
        print(f"Wrote {len(summs)} community summaries.")
    finally:
        driver.close()
    return 0


def cmd_repair(args: argparse.Namespace) -> int:
    """Re-issue cached-but-truncated packs at higher max_tokens so the graph gets full coverage.
    PAID but tiny: one small non-batch call per truncated pack (truncation is rare). This makes
    a clean `extract -> repair -> graph` reproducible from the CLI, without hand-patching."""
    client = _new_client()
    requests, _n, _g = _extraction_requests(
        settings.model_extraction,
        max_chunks=args.max_chunks,
        scope_mode=args.scope_mode,
        scope_seed=args.scope_seed,
    )
    truncated = extraction.find_truncated(client, requests)
    print(f"{len(truncated)} truncated pack(s) to repair.")
    if not truncated:
        return 0
    if not args.yes:
        print("Refusing to spend without --yes (ADR-006).", file=sys.stderr)
        return 1
    repaired = extraction.repair_truncated(client, requests)
    print(f"Repaired {repaired}/{len(truncated)} pack(s). Re-run `build graph` for full coverage.")
    return 0


def _add_scope_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--scope-mode",
        choices=("neutral", "gold_first"),
        default="neutral",
        help=(
            "graph chunk-selection policy. 'neutral' uses a deterministic hash sample "
            "independent of eval labels; 'gold_first' is legacy/repro only."
        ),
    )
    p.add_argument(
        "--scope-seed",
        default=DEFAULT_SCOPE_SEED,
        help="seed for neutral hash sampling; recorded in graph build provenance",
    )
    p.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help=(
            "cap extraction to N chunks selected by --scope-mode (budget lever). "
            "Use the SAME scope args for extract, repair, and graph. Omit for the full corpus."
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="GraphScout Phase 4 knowledge-graph build")
    sub = parser.add_subparsers(dest="stage")
    p_estimate = sub.add_parser("estimate", help="project extraction cost and stop (free; default)")
    _add_scope_args(p_estimate)
    p_extract = sub.add_parser("extract", help="run Haiku extraction (paid)")
    p_extract.add_argument("--yes", action="store_true", help="authorize spend")
    _add_scope_args(p_extract)
    p_extract.add_argument(
        "--max-cost",
        type=float,
        default=settings.max_batch_cost_usd,
        help="projection ceiling: refuse to submit a batch projected above this (USD)",
    )
    p_graph = sub.add_parser("graph", help="resolve + load to Neo4j + Leiden (free)")
    _add_scope_args(p_graph)
    p_repair = sub.add_parser("repair", help="re-issue truncated packs at higher max_tokens (paid)")
    p_repair.add_argument("--yes", action="store_true", help="authorize spend")
    _add_scope_args(p_repair)
    p_sum = sub.add_parser("summarize", help="community summaries (paid)")
    p_sum.add_argument("--yes", action="store_true", help="authorize spend")
    p_sum.add_argument(
        "--max-cost",
        type=float,
        default=settings.max_batch_cost_usd,
        help="projection ceiling: refuse to submit a batch projected above this (USD)",
    )
    args = parser.parse_args()

    dispatch = {
        None: cmd_estimate,
        "estimate": cmd_estimate,
        "extract": cmd_extract,
        "graph": cmd_graph,
        "repair": cmd_repair,
        "summarize": cmd_summarize,
    }
    return dispatch[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
