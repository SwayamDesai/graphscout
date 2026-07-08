"""The eval harness — runs an arm over a split, scores it, writes a versioned run record.

The arm's retrieval pipeline and k come from its config (configs/arms/<arm>.yaml), so the
experiment is defined by config, not hardcoded branches (see evals/arm_config.py).

Scoring is chunk-level coverage (full-article corpus): retrieval returns chunks; a gold
paragraph counts as retrieved iff any chunk covering it is in the top-k (see evals/metrics.py
coverage_*). The gold mapping comes from the committed gold_chunks.json.

Two modes:
- retrieval-only (free): retrieval metrics only, no LLM calls.
- full (paid): adds single-shot answer generation + EM/F1, via the Batches API.

Spend safety: a full run prints a projected cost and refuses to spend unless `--yes` is passed;
cached requests are excluded and never re-billed; partial batch failures are scored as misses
and reported (ADR-006).

    uv run python -m graphscout.evals.harness --arm baseline --split dev_eval --retrieval-only
    uv run python -m graphscout.evals.harness --arm baseline --split dev_slice --yes
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import psycopg

from graphscout.config import settings
from graphscout.evals.answer import build_answer_request, load_answer_system, parse_answer
from graphscout.evals.arm_config import build_retriever, load_arm_config, retrieval_params
from graphscout.evals.dataset import EvalQuestion, load_corpus_fingerprint, load_eval_questions
from graphscout.evals.metrics import (
    bootstrap_ci,
    coverage_all_support_at_k,
    coverage_mrr,
    coverage_recall_at_k,
    exact_match,
    token_f1,
)
from graphscout.evals.provenance import config_hash, git_sha, prompt_hash
from graphscout.evals.registry import RunRecord, make_run_id
from graphscout.ingestion.embedder import Embedder
from graphscout.ingestion.indexer import connect
from graphscout.llm.client import LLMClient
from graphscout.llm.pricing import estimate_cost
from graphscout.retrieval import Retriever, ScoredChunk


@dataclass
class EvalConfig:
    arm: str
    split: str
    k: int | None = None  # override; defaults to the arm config's k
    gen_model: str = settings.model_generation
    retrieval_only: bool = False


def _retrieve_all(
    retriever: Retriever, questions: Sequence[EvalQuestion], pool: int
) -> dict[str, list[ScoredChunk]]:
    """Retrieve a `pool`-sized chunk set per question (full ranked pool, not truncated). Every
    arm draws from a comparably sized pool; callers slice to top-k for scoring/context."""
    return {q.qid: retriever.retrieve(q.question, pool) for q in questions}


def _recall_sweep(
    retrieved: dict[str, list[ScoredChunk]], questions: Sequence[EvalQuestion], ks: Sequence[int]
) -> dict[str, float]:
    """Mean coverage recall at each k from the retrieved pool. Diagnostic: recall climbing with
    k means evidence is findable-but-low-ranked (agentic re-querying can recover it); a low
    plateau means later-hop evidence is unreachable from the full question."""
    out: dict[str, float] = {}
    for k in ks:
        vals = [
            coverage_recall_at_k([c.chunk_id for c in retrieved[q.qid]], q.gold_chunk_sets, k)
            for q in questions
        ]
        out[f"recall@{k}"] = sum(vals) / len(vals)
    return out


def _validate_corpus(questions: Sequence[EvalQuestion], conn: psycopg.Connection) -> None:
    """Fail loudly (not silently score 0) on a bad/stale gold map — the guardrails the second
    review asked for. M-1: every scored question must have a non-empty gold mapping. M-2: the
    gold chunk-ids must actually exist in the live corpus (catches gold_chunks.json vs DB drift,
    e.g. after a chunk-size change re-indexes with new positional ids)."""
    missing = [q.qid for q in questions if not any(q.gold_chunk_sets)]
    if missing:
        raise SystemExit(
            f"{len(missing)}/{len(questions)} questions have no gold mapping "
            f"(e.g. {missing[:3]}). Rebuild the corpus + gold map before scoring."
        )
    sample = list({cid for q in questions[:20] for s in q.gold_chunk_sets for cid in s})[:100]
    if sample:
        row = conn.execute(
            "SELECT count(*) FROM chunks WHERE chunk_id = ANY(%s)", (sample,)
        ).fetchone()
        found = int(row[0]) if row else 0
        if found < len(sample):
            raise SystemExit(
                f"gold_chunks.json references chunk-ids absent from the DB "
                f"({found}/{len(sample)} found). Corpus and gold map are out of sync — rebuild."
            )


def run_eval(cfg: EvalConfig, *, confirm_spend: bool = False) -> RunRecord | None:
    arm_cfg = load_arm_config(cfg.arm)
    pipeline, first_stage_k, cfg_k = retrieval_params(arm_cfg)
    k = cfg.k or cfg_k

    questions = load_eval_questions(cfg.split, settings.dataset_id, settings.eval_source_split)
    print(f"[{cfg.arm}] {len(questions)} questions from '{cfg.split}' (k={k}, pipeline={pipeline})")

    embedder = Embedder(settings.embedding_model)
    conn = connect(settings.postgres_dsn)
    try:
        _validate_corpus(questions, conn)
        retriever = build_retriever(arm_cfg, conn, embedder)
        retrieved = _retrieve_all(retriever, questions, first_stage_k)
    finally:
        conn.close()

    rows: list[dict[str, float | str]] = []
    for q in questions:
        cids = [c.chunk_id for c in retrieved[q.qid]]
        rows.append(
            {
                "qid": q.qid,
                "hop": q.hop_count,
                "recall": coverage_recall_at_k(cids, q.gold_chunk_sets, k),
                "all_support": coverage_all_support_at_k(cids, q.gold_chunk_sets, k),
                "mrr": coverage_mrr(cids, q.gold_chunk_sets),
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
                "corpus": load_corpus_fingerprint(),  # corpus swap changes the hash (M6)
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
    if cfg.retrieval_only:
        print(
            "  recall sweep " + "  ".join(f"{n} {v:.3f}" for n, v in extra["recall_sweep"].items())
        )
    else:
        print(f"  cost         ${cost:.4f}")
    return record


def _run_generation(
    cfg: EvalConfig,
    questions: Sequence[EvalQuestion],
    retrieved: dict[str, list[ScoredChunk]],
    rows: list[dict[str, float | str]],
    k: int,
    extra: dict[str, Any],
    *,
    confirm_spend: bool,
) -> float:
    llm = LLMClient(settings.llm_cache_dir, cfg.gen_model)
    system = load_answer_system()
    # Answer context is the top-k chunks (fair-comparison budget), not the full pool.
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
            f"WARNING: {n_failed}/{len(questions)} requests returned no result — scored as em=f1=0."
        )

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
        golds = [q.answer, *q.answer_aliases]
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
