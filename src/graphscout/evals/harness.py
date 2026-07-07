"""The eval harness — runs an arm over a split, scores it, writes a versioned run record.

Two modes:
- retrieval-only (free): retrieval metrics only, no LLM calls.
- full (paid): adds single-shot answer generation + EM/F1, via the Batches API.

Spend safety: a full run prints a projected cost (count_tokens x pricing, batch-discounted)
and refuses to spend unless `--yes` is passed. Cached requests cost nothing and are excluded
from the estimate. This is the ADR-006 guardrail made executable.

    # estimate only (no spend):
    uv run python -m graphscout.evals.harness --arm baseline --split dev_slice
    # run + spend:
    uv run python -m graphscout.evals.harness --arm baseline --split dev_slice --yes
    # free retrieval-only metrics:
    uv run python -m graphscout.evals.harness --arm baseline --split dev_eval --retrieval-only
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass

from graphscout.config import settings
from graphscout.evals.answer import build_answer_request, load_answer_system, parse_answer
from graphscout.evals.dataset import load_split_questions
from graphscout.evals.metrics import (
    all_support_at_k,
    bootstrap_ci,
    exact_match,
    mrr,
    recall_at_k,
    token_f1,
)
from graphscout.evals.provenance import config_hash, git_sha, prompt_hash
from graphscout.evals.registry import RunRecord, make_run_id
from graphscout.ingestion.embedder import Embedder
from graphscout.ingestion.indexer import connect
from graphscout.ingestion.models import MuSiQueQuestion
from graphscout.llm.client import LLMClient
from graphscout.llm.pricing import estimate_cost
from graphscout.retrieval import (
    DenseRetriever,
    HybridRetriever,
    LexicalRetriever,
    Reranker,
    Retriever,
    ScoredChunk,
    dedup_to_paragraphs,
)


@dataclass
class EvalConfig:
    arm: str
    split: str
    k: int = settings.final_k
    gen_model: str = settings.model_generation
    retrieval_only: bool = False


def build_retriever(arm: str, conn: object, embedder: Embedder) -> Retriever:
    dense = DenseRetriever(conn, embedder)  # type: ignore[arg-type]
    if arm == "baseline":
        return dense
    if arm == "graph":
        lexical = LexicalRetriever(conn)  # type: ignore[arg-type]
        reranker = Reranker(settings.rerank_model)
        # Phase 4 adds a graph-expansion stage; retrieval-wise this is hybrid + rerank today.
        return HybridRetriever(dense, lexical, reranker, first_stage_k=settings.first_stage_k)
    raise ValueError(f"arm '{arm}' has no single-shot retriever (agentic arm is Phase 5)")


def _retrieve_all(
    retriever: Retriever, questions: Sequence[MuSiQueQuestion], k: int
) -> dict[str, list[ScoredChunk]]:
    return {q.qid: dedup_to_paragraphs(retriever.retrieve(q.question, k))[:k] for q in questions}


def run_eval(cfg: EvalConfig, *, confirm_spend: bool = False) -> RunRecord | None:
    questions = load_split_questions(cfg.split, settings.dataset_id, settings.eval_source_split)
    print(f"[{cfg.arm}] {len(questions)} questions from split '{cfg.split}' (k={cfg.k})")

    embedder = Embedder(settings.embedding_model)
    conn = connect(settings.postgres_dsn)
    try:
        retriever = build_retriever(cfg.arm, conn, embedder)
        retrieved = _retrieve_all(retriever, questions, cfg.k)
    finally:
        conn.close()

    rows: list[dict[str, float | str]] = []
    for q in questions:
        pids = [c.pid for c in retrieved[q.qid]]
        rows.append(
            {
                "qid": q.qid,
                "hop": q.hop_count,
                "recall": recall_at_k(pids, q.support_pids, cfg.k),
                "all_support": all_support_at_k(pids, q.support_pids, cfg.k),
                "mrr": mrr(pids, q.support_pids),
            }
        )

    cost = 0.0
    prompt_hashes: dict[str, str] = {}
    model_ids = {"embedding": settings.embedding_model, "rerank": settings.rerank_model}

    if not cfg.retrieval_only:
        cost = _run_generation(cfg, questions, retrieved, rows, confirm_spend=confirm_spend)
        if cost < 0:  # estimate-only (no --yes): abort before writing a record
            return None
        prompt_hashes["answer_baseline"] = prompt_hash("prompts/answer_baseline.md")
        model_ids["generation"] = cfg.gen_model

    metric_names = ["recall", "all_support", "mrr"] + (
        [] if cfg.retrieval_only else ["em", "f1", "sufficient"]
    )
    metrics = {name: list(bootstrap_ci([float(r[name]) for r in rows])) for name in metric_names}

    record = RunRecord(
        run_id=make_run_id(cfg.arm, cfg.split),
        arm=cfg.arm,
        split=cfg.split,
        k=cfg.k,
        dataset_id=settings.dataset_id,
        n_questions=len(questions),
        git_sha=git_sha(),
        config_hash=config_hash(
            {"arm": cfg.arm, "k": cfg.k, "gen_model": cfg.gen_model, "split": cfg.split}
        ),
        prompt_hashes=prompt_hashes,
        model_ids=model_ids,
        metrics=metrics,
        cost_usd=cost,
        retrieval_only=cfg.retrieval_only,
        per_question=rows,
    )
    path = record.write()
    print(f"\nRun written -> {path}")
    for name, (m, lo, hi) in ((n, tuple(v)) for n, v in metrics.items()):
        print(f"  {name:12s} {m:.3f}  [{lo:.3f}, {hi:.3f}]")
    if not cfg.retrieval_only:
        print(f"  cost         ${cost:.4f}")
    return record


def _run_generation(
    cfg: EvalConfig,
    questions: Sequence[MuSiQueQuestion],
    retrieved: dict[str, list[ScoredChunk]],
    rows: list[dict[str, float | str]],
    *,
    confirm_spend: bool,
) -> float:
    llm = LLMClient(settings.llm_cache_dir, cfg.gen_model)
    system = load_answer_system()
    requests = [
        build_answer_request(
            q.qid, q.question, retrieved[q.qid], model=cfg.gen_model, system=system
        )
        for q in questions
    ]

    projected = llm.estimate_requests_cost(requests, batch=True)
    print(f"Projected generation cost (uncached, batch): ${projected:.4f}")
    if not confirm_spend:
        print("Estimate only — re-run with --yes to spend.")
        return -1.0

    results = llm.batch_complete(requests)
    by_qid = {q.qid: q for q in questions}
    cost = 0.0
    row_by_qid = {r["qid"]: r for r in rows}
    for qid, res in results.items():
        if not res.cached:
            cost += estimate_cost(res.model, res.input_tokens, res.output_tokens, batch=True)
        ans = parse_answer(res.text)
        golds = [by_qid[qid].answer, *by_qid[qid].answer_aliases]
        row = row_by_qid[qid]
        row["em"] = exact_match(ans.answer, golds)
        row["f1"] = token_f1(ans.answer, golds)
        row["sufficient"] = float(ans.sufficient)
    return cost


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphScout eval harness")
    parser.add_argument("--arm", default="baseline", choices=["baseline", "graph"])
    parser.add_argument("--split", default="dev_slice")
    parser.add_argument("--k", type=int, default=settings.final_k)
    parser.add_argument("--model", default=settings.model_generation)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--yes", action="store_true", help="confirm spend for a full run")
    args = parser.parse_args()

    cfg = EvalConfig(
        arm=args.arm,
        split=args.split,
        k=args.k,
        gen_model=args.model,
        retrieval_only=args.retrieval_only,
    )
    run_eval(cfg, confirm_spend=args.yes)


if __name__ == "__main__":
    main()
