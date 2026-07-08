"""The eval harness — runs an arm over a split, scores it, writes a versioned run record.

The arm's retrieval pipeline and k come from its config (configs/arms/<arm>.yaml), so the
experiment is defined by config, not hardcoded branches (see evals/arm_config.py).

Two modes:
- retrieval-only (free): retrieval metrics only, no LLM calls.
- full (paid): adds single-shot answer generation + EM/F1, via the Batches API.

Spend safety: a full run prints a projected cost (count_tokens x pricing, batch-discounted)
and refuses to spend unless `--yes` is passed. Cached requests cost nothing and are excluded
from the estimate. Partial batch failures are scored as misses and reported, never silently
dropped. This is the ADR-006 guardrail made executable.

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
from typing import Any

from graphscout.config import settings
from graphscout.evals.answer import build_answer_request, load_answer_system, parse_answer
from graphscout.evals.arm_config import build_retriever, load_arm_config, retrieval_params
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
from graphscout.retrieval import Retriever, ScoredChunk, dedup_to_paragraphs


@dataclass
class EvalConfig:
    arm: str
    split: str
    k: int | None = None  # override; defaults to the arm config's k
    gen_model: str = settings.model_generation
    retrieval_only: bool = False


def _retrieve_all(
    retriever: Retriever, questions: Sequence[MuSiQueQuestion], pool: int
) -> dict[str, list[ScoredChunk]]:
    """Retrieve a `pool`-sized candidate set and dedup to paragraphs (full ranked pool, not
    truncated). Every arm draws from a comparably sized pool; callers slice to top-k for
    scoring/context, and the recall sweep uses the full pool (fair-comparison rule)."""
    return {q.qid: dedup_to_paragraphs(retriever.retrieve(q.question, pool)) for q in questions}


def _recall_sweep(
    retrieved: dict[str, list[ScoredChunk]], questions: Sequence[MuSiQueQuestion], ks: Sequence[int]
) -> dict[str, float]:
    """Mean recall at each k from the already-retrieved pool. Diagnostic: if recall keeps
    climbing with k, evidence is findable-but-low-ranked (agentic re-querying can recover it);
    a low plateau means later-hop paragraphs are unreachable from the full question."""
    out: dict[str, float] = {}
    for k in ks:
        vals = [
            recall_at_k([c.pid for c in retrieved[q.qid]], q.support_pids, k) for q in questions
        ]
        out[f"recall@{k}"] = sum(vals) / len(vals)
    return out


def run_eval(cfg: EvalConfig, *, confirm_spend: bool = False) -> RunRecord | None:
    arm_cfg = load_arm_config(cfg.arm)
    pipeline, first_stage_k, cfg_k = retrieval_params(arm_cfg)
    k = cfg.k or cfg_k

    questions = load_split_questions(cfg.split, settings.dataset_id, settings.eval_source_split)
    print(f"[{cfg.arm}] {len(questions)} questions from '{cfg.split}' (k={k}, pipeline={pipeline})")

    embedder = Embedder(settings.embedding_model)
    conn = connect(settings.postgres_dsn)
    try:
        retriever = build_retriever(arm_cfg, conn, embedder)
        retrieved = _retrieve_all(retriever, questions, first_stage_k)
    finally:
        conn.close()

    rows: list[dict[str, float | str]] = []
    for q in questions:
        pids = [c.pid for c in retrieved[q.qid]]
        rows.append(
            {
                "qid": q.qid,
                "hop": q.hop_count,
                "recall": recall_at_k(pids, q.support_pids, k),
                "all_support": all_support_at_k(pids, q.support_pids, k),
                "mrr": mrr(pids, q.support_pids),
            }
        )

    cost = 0.0
    extra: dict[str, Any] = {}
    prompt_hashes: dict[str, str] = {}
    model_ids = {"embedding": settings.embedding_model, "rerank": settings.rerank_model}

    if cfg.retrieval_only:
        extra["recall_sweep"] = _recall_sweep(retrieved, questions, [5, 8, 20, 50])
    else:
        cost = _run_generation(
            cfg, questions, retrieved, rows, k, extra, confirm_spend=confirm_spend
        )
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
        k=k,
        dataset_id=settings.dataset_id,
        n_questions=len(questions),
        git_sha=git_sha(),
        config_hash=config_hash(
            {
                "arm": cfg.arm,
                "k": k,
                "pipeline": pipeline,
                "first_stage_k": first_stage_k,
                "gen_model": cfg.gen_model,
                "split": cfg.split,
            }
        ),
        prompt_hashes=prompt_hashes,
        model_ids=model_ids,
        metrics=metrics,
        cost_usd=cost,
        retrieval_only=cfg.retrieval_only,
        per_question=rows,
        extra=extra,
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
    k: int,
    extra: dict[str, Any],
    *,
    confirm_spend: bool,
) -> float:
    llm = LLMClient(settings.llm_cache_dir, cfg.gen_model)
    system = load_answer_system()
    # Answer context is the top-k paragraphs (fair-comparison budget), not the full pool.
    requests = [
        build_answer_request(
            q.qid, q.question, retrieved[q.qid][:k], model=cfg.gen_model, system=system
        )
        for q in questions
    ]

    projected = llm.estimate_requests_cost(requests, batch=True)
    print(f"Projected generation cost (uncached, batch): ${projected:.4f}")
    if not confirm_spend:
        print("Estimate only — re-run with --yes to spend.")
        return -1.0

    results = llm.batch_complete(requests)
    n_failed = len(questions) - len(results)
    extra["n_failed"] = n_failed
    if n_failed:
        print(
            f"WARNING: {n_failed}/{len(questions)} requests returned no result "
            f"(failed/expired) — scored as misses (em=f1=0)."
        )

    by_qid = {q.qid: q for q in questions}
    row_by_qid = {r["qid"]: r for r in rows}
    cost = 0.0
    for q in questions:  # iterate the full expected set, not just what came back
        row = row_by_qid[q.qid]
        res = results.get(q.qid)
        if res is None:
            row["em"] = row["f1"] = row["sufficient"] = 0.0
            continue
        if not res.cached:
            cost += estimate_cost(res.model, res.input_tokens, res.output_tokens, batch=True)
        ans = parse_answer(res.text)
        golds = [by_qid[q.qid].answer, *by_qid[q.qid].answer_aliases]
        row["em"] = exact_match(ans.answer, golds)
        row["f1"] = token_f1(ans.answer, golds)
        row["sufficient"] = float(ans.sufficient)
    return cost


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphScout eval harness")
    parser.add_argument("--arm", default="baseline", choices=["baseline", "graph"])
    parser.add_argument("--split", default="dev_slice")
    parser.add_argument("--k", type=int, default=None, help="override the arm config's k")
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
