"""Retrieval-only evaluation — free (no LLM calls).

Scores each retriever against gold supporting paragraphs, so we can lock in retrieval
numbers and run the dense-vs-hybrid ablation before spending a cent on generation.

    uv run python -m graphscout.evals.retrieval_eval --split dev_eval --k 8
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from graphscout.config import settings
from graphscout.evals.dataset import load_split_questions
from graphscout.evals.metrics import all_support_at_k, bootstrap_ci, mrr, recall_at_k
from graphscout.ingestion.embedder import Embedder
from graphscout.ingestion.indexer import connect
from graphscout.ingestion.models import MuSiQueQuestion
from graphscout.retrieval import (
    DenseRetriever,
    HybridRetriever,
    LexicalRetriever,
    Reranker,
    Retriever,
    dedup_to_paragraphs,
)


def _retrieved_pids(retriever: Retriever, query: str, k: int) -> list[str]:
    hits = dedup_to_paragraphs(retriever.retrieve(query, k))
    return [h.pid for h in hits[:k]]


def evaluate(
    retriever: Retriever, questions: Sequence[MuSiQueQuestion], k: int
) -> dict[str, tuple[float, float, float]]:
    recalls, all_supp, rrs = [], [], []
    for q in questions:
        pids = _retrieved_pids(retriever, q.question, k)
        recalls.append(recall_at_k(pids, q.support_pids, k))
        all_supp.append(all_support_at_k(pids, q.support_pids, k))
        rrs.append(mrr(pids, q.support_pids))
    return {
        f"recall@{k}": bootstrap_ci(recalls),
        f"all_support@{k}": bootstrap_ci(all_supp),
        "mrr": bootstrap_ci(rrs),
    }


def recall_sweep(
    retriever: Retriever, questions: Sequence[MuSiQueQuestion], ks: Sequence[int]
) -> dict[int, float]:
    """Retrieve once at max(k) per question, then report recall at each k.

    Diagnostic: if recall keeps climbing with k, the evidence is *findable but low-ranked*
    (iterative/agentic retrieval can recover it); if it plateaus low, later-hop paragraphs
    are effectively unreachable from the full question — the core motivation for the agent.
    """
    max_k = max(ks)
    per_k: dict[int, list[float]] = {k: [] for k in ks}
    for q in questions:
        pids = _retrieved_pids(retriever, q.question, max_k)
        for k in ks:
            per_k[k].append(recall_at_k(pids, q.support_pids, k))
    return {k: sum(v) / len(v) for k, v in per_k.items()}


def _fmt(stats: dict[str, tuple[float, float, float]]) -> str:
    return "  ".join(f"{name} {m:.3f} [{lo:.3f},{hi:.3f}]" for name, (m, lo, hi) in stats.items())


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval-only eval (no LLM cost)")
    parser.add_argument("--split", default="dev_eval")
    parser.add_argument("--k", type=int, default=settings.final_k)
    args = parser.parse_args()

    questions = load_split_questions(args.split, settings.dataset_id, settings.eval_source_split)
    print(f"Loaded {len(questions)} questions from split '{args.split}'")

    embedder = Embedder(settings.embedding_model)
    conn = connect(settings.postgres_dsn)
    try:
        dense = DenseRetriever(conn, embedder)
        lexical = LexicalRetriever(conn)
        reranker = Reranker(settings.rerank_model)
        hybrid = HybridRetriever(dense, lexical, reranker, first_stage_k=settings.first_stage_k)

        print("\n=== Arm 1: dense-only (baseline retrieval) ===")
        print(_fmt(evaluate(dense, questions, args.k)))
        print("\n=== Arm 2: hybrid + rerank (graph-arm retrieval, pre-graph) ===")
        print(_fmt(evaluate(hybrid, questions, args.k)))

        sweep = recall_sweep(hybrid, questions, [5, 8, 20, 50])
        print("\n=== Recall sweep (hybrid) — findable-but-low-ranked diagnostic ===")
        print("  " + "  ".join(f"recall@{k} {v:.3f}" for k, v in sweep.items()))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
