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
import sys
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import psycopg

from graphscout.agent.loop import DEFAULT_MAX_ITERS, AgentResult
from graphscout.agent.runner import AGENT_PROMPT, AgentRunner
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
from graphscout.graph import neo4j_loader
from graphscout.ingestion.embedder import Embedder
from graphscout.ingestion.indexer import connect
from graphscout.llm.client import LLMClient
from graphscout.llm.pricing import estimate_cost
from graphscout.observability.tracing import span
from graphscout.prompt_loader import load_prompt
from graphscout.retrieval import DenseRetriever, Retriever, ScoredChunk

# Per-question cost for the agentic arm's pre-flight (Sonnet 5, non-batch tool loop). Measured
# on the dev_slice smoke: $0.5478 / 10 questions ≈ $0.055/q at ~5.9 iters. The loop length is
# variable so this is a projection, not a ceiling — actual billed cost is reported after the
# run. (Same calibrate-on-measured-data lesson as the extraction output-token constant.)
APPROX_AGENT_COST_PER_Q = 0.055


@dataclass
class EvalConfig:
    arm: str
    split: str
    k: int | None = None  # override; defaults to the arm config's k
    gen_model: str = settings.model_generation
    retrieval_only: bool = False
    concurrency: int = 1  # agentic arm only: run this many questions in parallel (I/O-bound)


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
    if cfg.arm == "agentic":
        return _run_agentic_eval(cfg, confirm_spend=confirm_spend)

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
        with span("retrieval", arm=cfg.arm, pipeline=pipeline, pool=first_stage_k):
            retrieved = _retrieve_all(retriever, questions, first_stage_k)
        # Graph-expand retriever holds a Neo4j driver; close it (no-op for the others).
        getattr(retriever, "close", lambda: None)()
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

    with span("generation", n=len(requests), model=cfg.gen_model):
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


class _LockedEmbedder:
    """A shared embedder made safe for concurrent worker threads by serializing encode calls.
    Cheap: query encoding is milliseconds, and it overlaps the seconds-long LLM turns it feeds,
    so the lock never becomes the bottleneck — it just prevents concurrent PyTorch/MPS calls."""

    def __init__(self, inner: Embedder, lock: threading.Lock) -> None:
        self._inner = inner
        self._lock = lock

    def encode_query(self, query: str) -> Any:
        with self._lock:
            return self._inner.encode_query(query)


def _score_agentic_row(q: EvalQuestion, res: AgentResult) -> dict[str, float | str]:
    """Per-question metrics for the agentic arm.

    `evidence_*` is over everything the agent gathered while exploring. It measures tool coverage,
    not final answer quality, and is deliberately not named recall@k.

    `cited_*` is over the final supporting_chunk_ids the agent chose in `finish`. This is the more
    honest answer-grounding metric: did the answer cite the gold evidence, and how much irrelevant
    evidence did it cite?
    """
    golds = [q.answer, *q.answer_aliases]
    prov = list(res.gathered_provenance)
    cited = list(res.supporting_chunk_ids)
    evidence_depth = max(len(prov), 1)
    cited_depth = max(len(cited), 1)
    gold_ids = {cid for grp in q.gold_chunk_sets for cid in grp}
    evidence_precision = len(set(prov) & gold_ids) / evidence_depth
    cited_precision = len(set(cited) & gold_ids) / cited_depth
    valid_answer = float(res.finished and res.grounded)
    return {
        "qid": q.qid,
        "hop": q.hop_count,
        "evidence_recall": coverage_recall_at_k(prov, q.gold_chunk_sets, evidence_depth),
        "evidence_all_support": coverage_all_support_at_k(prov, q.gold_chunk_sets, evidence_depth),
        "evidence_precision": evidence_precision,
        "gathered_n": float(len(prov)),
        "cited_recall": coverage_recall_at_k(cited, q.gold_chunk_sets, cited_depth),
        "cited_all_support": coverage_all_support_at_k(cited, q.gold_chunk_sets, cited_depth),
        "cited_precision": cited_precision,
        "cited_n": float(len(cited)),
        "ungrounded_n": float(len(res.ungrounded_ids)),
        "valid_answer": valid_answer,
        "em": exact_match(res.answer, golds),
        "f1": token_f1(res.answer, golds),
        "grounded": float(res.grounded),
        "finished": float(res.finished),
        "iterations": float(res.iterations),
    }


def _failed_agentic_row(q: EvalQuestion) -> dict[str, float | str]:
    """A zeroed row for a question whose agent loop raised — so one failure never aborts the run
    (the metric a reviewer cares about, EM, is correctly 0 for an unanswered question)."""
    keys = (
        "evidence_recall",
        "evidence_all_support",
        "evidence_precision",
        "gathered_n",
        "cited_recall",
        "cited_all_support",
        "cited_precision",
        "cited_n",
        "ungrounded_n",
        "valid_answer",
        "em",
        "f1",
        "grounded",
        "finished",
        "iterations",
    )
    return {"qid": q.qid, "hop": q.hop_count, **{k: 0.0 for k in keys}}


def _map_agentic(
    questions: Sequence[EvalQuestion],
    work: Callable[[EvalQuestion], tuple[dict[str, float | str], float]],
    concurrency: int,
) -> list[tuple[dict[str, float | str], float]]:
    """Run `work` over each question, concurrently when concurrency>1 — the loop is I/O-bound on
    the LLM API, so threads overlap the network waits (150 serial questions ≈ 30-60 min collapses
    ~linearly with workers). Per-question errors are isolated: one failure yields a zeroed row and
    a warning, never aborts the whole run. Results are returned in question order."""

    def guarded(q: EvalQuestion) -> tuple[dict[str, float | str], float]:
        try:
            return work(q)
        except Exception as exc:  # isolate one bad question from the whole run
            print(f"[agentic] question {q.qid} failed: {exc!r}", file=sys.stderr)
            return _failed_agentic_row(q), 0.0

    if concurrency <= 1:
        return [guarded(q) for q in questions]
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        return list(executor.map(guarded, questions))


def _run_agentic_eval(cfg: EvalConfig, *, confirm_spend: bool) -> RunRecord | None:
    """Arm 3. Unlike arms 1-2 (fixed retrieve → single-shot), the agent retrieves *itself* via
    tools, so this path runs AgentRunner per question. It scores answer quality (EM/F1), evidence
    coverage on the chunks the agent's tools actually surfaced (recall/all_support on gathered
    provenance — the agent's analog of retrieval recall), and agent-specific honesty/completion
    signals (grounded rate, finished rate). PAID: one tool-use loop per question; gated on --yes."""
    arm_cfg = load_arm_config(cfg.arm)
    agent_cfg = arm_cfg.get("agent", {})
    max_iters = int(agent_cfg.get("max_iterations", DEFAULT_MAX_ITERS))
    final_k = int(agent_cfg.get("final_context_k", settings.final_k))

    questions = load_eval_questions(cfg.split, settings.dataset_id, settings.eval_source_split)
    approx = len(questions) * APPROX_AGENT_COST_PER_Q
    print(
        f"[agentic] {len(questions)} questions from '{cfg.split}' "
        f"(model={cfg.gen_model}, max_iters={max_iters}, concurrency={cfg.concurrency})"
    )
    print(
        f"Approx agentic cost (~${APPROX_AGENT_COST_PER_Q}/q, variable loop length): ~${approx:.2f}"
    )
    if not confirm_spend:
        print("Estimate only — re-run with --yes to spend.")
        return None

    embedder = Embedder(settings.embedding_model)
    driver = neo4j_loader.connect(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
    client = LLMClient(settings.llm_cache_dir, cfg.gen_model)
    embed_lock = threading.Lock()  # one shared embedder, serialized (encode is ms, LLM turns s)
    conns: list[psycopg.Connection] = []  # every conn opened (validation + per-thread), for close
    conns_lock = threading.Lock()
    thread_state = threading.local()

    def runner_for_thread() -> AgentRunner:
        # Each worker thread gets its own Postgres connection (psycopg conns are not thread-safe)
        # but shares the thread-safe Neo4j driver + LLM client and the lock-guarded embedder.
        runner = getattr(thread_state, "runner", None)
        if runner is None:
            tconn = connect(settings.postgres_dsn)
            with conns_lock:
                conns.append(tconn)
            runner = AgentRunner.build(
                client=client,
                driver=driver,
                retriever=DenseRetriever(tconn, _LockedEmbedder(embedder, embed_lock)),
                model=cfg.gen_model,
                max_iters=max_iters,
            )
            thread_state.runner = runner
        return runner

    def work(q: EvalQuestion) -> tuple[dict[str, float | str], float]:
        res = runner_for_thread().answer(q.question)
        cost = estimate_cost(
            cfg.gen_model, res.billed_input_tokens, res.billed_output_tokens, batch=False
        )
        return _score_agentic_row(q, res), cost

    val_conn = connect(settings.postgres_dsn)
    conns.append(val_conn)
    try:
        _validate_corpus(questions, val_conn)
        with span("agentic_eval", arm=cfg.arm, split=cfg.split, n=len(questions)):
            scored = _map_agentic(questions, work, cfg.concurrency)
        rows: list[dict[str, float | str]] = [row for row, _ in scored]
        cost = sum(c for _, c in scored)
    finally:
        with conns_lock:
            for cn in conns:
                cn.close()
        driver.close()

    metric_names = [
        "evidence_recall",
        "evidence_all_support",
        "evidence_precision",
        "gathered_n",
        "cited_recall",
        "cited_all_support",
        "cited_precision",
        "cited_n",
        "ungrounded_n",
        "valid_answer",
        "em",
        "f1",
        "grounded",
        "finished",
        "iterations",
    ]
    metrics = {n: list(bootstrap_ci([float(r[n]) for r in rows])) for n in metric_names}
    record = RunRecord(
        run_id=make_run_id(cfg.arm, cfg.split),
        arm=cfg.arm,
        split=cfg.split,
        k=final_k,
        dataset_id=settings.dataset_id,
        n_questions=len(questions),
        git_sha=git_sha(),
        config_hash=config_hash(
            {
                "arm": cfg.arm,
                "max_iters": max_iters,
                "final_k": final_k,
                "gen_model": cfg.gen_model,
                "split": cfg.split,
                "corpus": load_corpus_fingerprint(),
            }
        ),
        prompt_hashes={"agent": load_prompt(AGENT_PROMPT)[1]},
        model_ids={"generation": cfg.gen_model, "embedding": settings.embedding_model},
        metrics=metrics,
        cost_usd=cost,
        retrieval_only=False,
        per_question=rows,
        extra={
            # Honesty notes a reviewer needs to interpret this record: the agent answers from
            # its full multi-turn context (context parity with the single-shot arms' k chunks
            # is NOT enforced), and evidence_* metrics are over the variable-size gathered
            # set, not a fixed top-k. cited_* metrics score only the final citations selected
            # by the finish tool and are the honest grounding view for the final answer.
            "context_parity_enforced": False,
            "evidence_metrics_note": "scored over gathered provenance (see gathered_n), "
            "not comparable to single-shot recall@k",
            "cited_metrics_note": "scored over final supporting_chunk_ids from finish; use "
            "with grounded/finished/valid_answer for answer-level claims",
        },
    )
    path = record.write()
    print(f"\nRun written -> {path}")
    for name, (m, lo, hi) in ((n, tuple(v)) for n, v in metrics.items()):
        print(f"  {name:12s} {m:.3f}  [{lo:.3f}, {hi:.3f}]")
    print(f"  cost         ${cost:.4f}")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphScout eval harness")
    parser.add_argument("--arm", default="baseline", choices=["baseline", "graph", "agentic"])
    parser.add_argument("--split", default="dev_slice")
    parser.add_argument("--k", type=int, default=None, help="override the arm config's k")
    parser.add_argument("--model", default=settings.model_generation)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--yes", action="store_true", help="confirm spend for a full run")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="agentic arm: run this many questions in parallel (I/O-bound; default 1)",
    )
    args = parser.parse_args()

    if args.arm == "agentic" and args.retrieval_only:
        parser.error("--retrieval-only is not valid for the agentic arm (it retrieves via tools)")

    cfg = EvalConfig(
        arm=args.arm,
        split=args.split,
        k=args.k,
        gen_model=args.model,
        retrieval_only=args.retrieval_only,
        concurrency=max(1, args.concurrency),
    )
    run_eval(cfg, confirm_spend=args.yes)


if __name__ == "__main__":
    main()
