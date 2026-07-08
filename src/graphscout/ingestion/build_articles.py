"""Rebuild the corpus from full Wikipedia articles (Phase 1, production-realism upgrade).

    uv run python -m graphscout.ingestion.build_articles --target-chunks 30000

Steps: collect gold + distractor titles -> seeded-shuffle distractors -> fetch + chunk articles
(gold-guaranteed, with fallback chunks so recall ceiling stays 1.0) -> embed locally -> index
into pgvector -> write gold_chunks.json + a reproducible article-corpus manifest.

Free (no LLM). The ~2k-article fetch is disk-cached, so re-runs are offline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import UTC, datetime
from pathlib import Path

from graphscout.config import settings
from graphscout.evals.dataset import GOLD_MAP_PATH, GOLDEN_DIR, load_split_questions
from graphscout.ingestion.article_corpus import build_article_corpus, collect_titles
from graphscout.ingestion.embedder import Embedder
from graphscout.ingestion.indexer import connect, insert_chunks, reset_article_schema
from graphscout.ingestion.models import Chunk

MANIFEST_PATH = GOLDEN_DIR / "article_corpus_manifest.json"


def _fingerprint(items: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(items)).encode()).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild corpus from full Wikipedia articles")
    parser.add_argument("--target-chunks", type=int, default=30_000)
    parser.add_argument("--max-tokens", type=int, default=settings.chunk_max_tokens)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Gold must cover every question we score: test + dev_eval (ci_smoke/dev_slice are subsets).
    gold_questions = load_split_questions(
        "test", settings.dataset_id, settings.eval_source_split
    ) + load_split_questions("dev_eval", settings.dataset_id, settings.eval_source_split)
    # Distractor pool = every validation question's paragraphs (broad, realistic).
    from graphscout.ingestion import musique

    pool = list(musique.load_split(settings.dataset_id, settings.eval_source_split))

    gold_titles, distractor_titles, gold_paras = collect_titles(gold_questions, pool)
    random.Random(args.seed).shuffle(distractor_titles)  # seeded -> reproducible corpus
    print(f"{len(gold_titles)} gold titles, {len(distractor_titles)} distractor titles")

    embedder = Embedder(settings.embedding_model)
    from graphscout.ingestion.wikipedia import WikipediaClient

    client = WikipediaClient(Path("data/wiki_cache"))
    chunks, gold_map, stats = build_article_corpus(
        client,
        gold_titles,
        distractor_titles,
        gold_paras,
        max_tokens=args.max_tokens,
        target_chunks=args.target_chunks,
        count=embedder.token_counter,
        progress=True,
    )
    print(
        f"\ncorpus: {stats.n_articles} articles, {stats.n_chunks} chunks "
        f"({stats.n_chunks / max(stats.n_articles, 1):.1f}/article); "
        f"gold: {stats.n_gold_fetched} fetched, {stats.n_gold_missing} missing, "
        f"{stats.n_fallback_injected} fallback chunks injected (ceiling preserved)"
    )

    # Embed + index.
    print("Embedding chunks locally…")
    embeddings = embedder.encode([c.embed_text for c in chunks])
    conn = connect(settings.postgres_dsn)
    try:
        reset_article_schema(conn, settings.embedding_dim)
        insert_chunks(conn, chunks, embeddings)
    finally:
        conn.close()

    # Persist gold map + a reproducible manifest.
    GOLD_MAP_PATH.write_text(json.dumps(gold_map, ensure_ascii=False))
    _write_manifest(args, stats, chunks)
    print(f"Wrote {GOLD_MAP_PATH.name} and {MANIFEST_PATH.name}. Done.")


def _write_manifest(args: argparse.Namespace, stats: object, chunks: list[Chunk]) -> None:
    manifest = {
        "kind": "article_corpus",
        "seed": args.seed,
        "target_chunks": args.target_chunks,
        "max_tokens": args.max_tokens,
        "tokenizer": settings.embedding_model,
        "dataset_id": settings.dataset_id,
        "stats": vars(stats),
        "chunk_fingerprint": _fingerprint([c.chunk_id for c in chunks]),
        "created_at": datetime.now(UTC).isoformat(),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
