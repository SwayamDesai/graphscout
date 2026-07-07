"""Phase 1 ingestion CLI: splits -> corpus -> chunk -> embed -> index.

Idempotent and resumable: split/corpus builds are deterministic and rewrite identical
manifests; chunk inserts are ON CONFLICT DO NOTHING; `--dry-run` builds the corpus and
chunks and prints stats without loading the embedding model or touching Postgres.

    uv run python -m graphscout.ingestion.run --dry-run
    uv run python -m graphscout.ingestion.run            # full build + index
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

import yaml

from graphscout.config import settings
from graphscout.ingestion import corpus as corpus_mod
from graphscout.ingestion import musique
from graphscout.ingestion.chunking import TokenCounter, chunk_corpus, word_token_counter
from graphscout.ingestion.splits import (
    SplitSizes,
    assert_invariants,
    build_splits,
    write_manifests,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN_DIR = REPO_ROOT / "evals" / "golden"


def _load_base_config() -> dict[str, Any]:
    with (REPO_ROOT / "configs" / "base.yaml").open() as f:
        return cast(dict[str, Any], yaml.safe_load(f))


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphScout Phase 1 ingestion")
    parser.add_argument("--dry-run", action="store_true", help="build+chunk only; no embed/index")
    parser.add_argument("--target", type=int, help="override target corpus paragraphs")
    parser.add_argument(
        "--limit-distractor-questions",
        type=int,
        default=None,
        help="cap train questions loaded as distractor source (faster dev runs)",
    )
    args = parser.parse_args()

    cfg = _load_base_config()
    corpus_cfg, eval_cfg = cfg["corpus"], cfg["eval"]
    dataset_id = corpus_cfg["dataset_id"]
    seed = corpus_cfg["seed"]
    target = args.target or corpus_cfg["target_paragraphs"]

    print(f"Loading MuSiQue ({dataset_id})…")
    validation = musique.load_split(dataset_id, eval_cfg["eval_source_split"])
    print(f"  validation: {len(validation)} questions")

    # --- Splits (from validation, stratified, leakage-safe) ---
    sizes = SplitSizes(
        test=eval_cfg["test_questions"],
        dev_eval=eval_cfg["dev_eval_questions"],
        ci_smoke=eval_cfg["ci_smoke_questions"],
        dev_slice=eval_cfg["dev_slice_questions"],
    )
    splits = build_splits(validation, sizes, seed)
    assert_invariants(splits)
    write_manifests(splits, validation, GOLDEN_DIR, seed)
    print(f"  splits written -> {GOLDEN_DIR} " + str({k: len(v) for k, v in splits.items()}))

    # --- Corpus ---
    eval_ids = set(splits["dev_eval"]) | set(splits["test"])
    eval_questions = [q for q in validation if q.qid in eval_ids]
    distractor_questions = [q for q in validation if q.qid not in eval_ids]
    print("Loading train split as distractor source…")
    train = musique.load_split(dataset_id, "train")
    if args.limit_distractor_questions:
        train = train[: args.limit_distractor_questions]
    distractor_questions += train

    result = corpus_mod.build_corpus(
        eval_questions,
        distractor_questions,
        target=target,
        seed=seed,
        dataset_id=dataset_id,
        threshold=corpus_cfg["minhash_threshold"],
    )
    (GOLDEN_DIR / "corpus_manifest.json").write_text(json.dumps(result.manifest, indent=2))
    print(
        f"  corpus: {result.manifest['n_paragraphs']} paragraphs "
        f"({result.manifest['n_protected_paragraphs']} protected, "
        f"{result.manifest['n_near_dups_removed']} near-dups removed)"
    )

    # --- Chunk ---
    counter: TokenCounter = word_token_counter
    if not args.dry_run:
        from graphscout.ingestion.embedder import Embedder

        embedder = Embedder(settings.embedding_model, batch_size=64)
        counter = embedder.token_counter

    chunks = chunk_corpus(result.paragraphs, settings.chunk_max_tokens, counter)
    print(f"  chunks: {len(chunks)} (avg {len(chunks) / max(1, len(result.paragraphs)):.2f}/para)")

    if args.dry_run:
        print("Dry run complete — no embedding or indexing performed.")
        return

    # --- Embed + index ---
    from graphscout.ingestion import indexer

    print("Embedding chunks locally (bge-small)…")
    vectors = embedder.encode([c.embed_text for c in chunks])

    print("Indexing into pgvector…")
    conn = indexer.connect(settings.postgres_dsn)
    try:
        indexer.init_schema(conn, settings.embedding_dim)
        indexer.upsert_paragraphs(conn, result.paragraphs)
        indexer.insert_chunks(conn, chunks, vectors)
        total = indexer.existing_chunk_count(conn)
    finally:
        conn.close()
    print(f"Done. {total} chunks indexed.")


if __name__ == "__main__":
    main()
