"""Phase 3 calibration run: generate baseline answers on a sample, judge them, and validate
the judge — automatically against gold labels, and (optionally) against human labels.

    # estimate only (no spend):
    uv run python -m graphscout.evals.run_calibration --split dev_eval --n 40
    # run + spend (generation + judging, both batched):
    uv run python -m graphscout.evals.run_calibration --split dev_eval --n 40 --yes
    # after you fill the labeling sheet, compute judge-vs-human kappa:
    uv run python -m graphscout.evals.run_calibration --human-labels evals/calibration/labels.json

Outputs land in evals/calibration/: judge_scores.json and labeling_sheet.json (fill the
score fields in the latter to run the human calibration).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from graphscout.config import settings
from graphscout.evals.answer import (
    AnswerOutput,
    build_answer_request,
    load_answer_system,
    parse_answer,
)
from graphscout.evals.calibration import (
    SCORE_DIMENSIONS,
    agreement_with_gold,
    load_human_labels,
    weighted_cohen_kappa,
)
from graphscout.evals.dataset import load_split_questions
from graphscout.evals.judge import Judge, JudgeItem, JudgeScore
from graphscout.evals.metrics import exact_match, token_f1
from graphscout.ingestion.embedder import Embedder
from graphscout.ingestion.indexer import connect
from graphscout.ingestion.models import MuSiQueQuestion
from graphscout.llm.client import LLMClient
from graphscout.llm.pricing import estimate_cost
from graphscout.retrieval import DenseRetriever, dedup_to_paragraphs

OUT_DIR = Path(__file__).resolve().parents[3] / "evals" / "calibration"


def _sample(split: str, n: int) -> list[MuSiQueQuestion]:
    questions = load_split_questions(split, settings.dataset_id, settings.eval_source_split)
    return sorted(questions, key=lambda q: q.qid)[:n]


def _golds(q: MuSiQueQuestion) -> list[str]:
    return [q.answer, *q.answer_aliases]


def run(split: str, n: int, gen_model: str, judge_model: str, confirm_spend: bool) -> None:
    questions = _sample(split, n)
    print(f"Calibration sample: {len(questions)} questions from '{split}'")
    if judge_model == gen_model:
        print(
            f"NOTE: judge and generator are the same model ({gen_model}) — self-preference bias "
            "risk. For the headline arm comparison, use a different/higher judge tier "
            "(--judge-model) and rely on the pairwise position-bias check."
        )

    embedder = Embedder(settings.embedding_model)
    conn = connect(settings.postgres_dsn)
    try:
        dense = DenseRetriever(conn, embedder)
        evidence = {
            q.qid: dedup_to_paragraphs(dense.retrieve(q.question, settings.first_stage_k))[
                : settings.final_k
            ]
            for q in questions
        }
    finally:
        conn.close()

    gen_llm = LLMClient(settings.llm_cache_dir, gen_model)
    judge_llm = LLMClient(settings.llm_cache_dir, judge_model)
    judge = Judge(judge_llm, judge_model)
    system = load_answer_system()
    gen_reqs = [
        build_answer_request(q.qid, q.question, evidence[q.qid], model=gen_model, system=system)
        for q in questions
    ]

    # Combined pre-flight estimate (generation + judging). Judge estimate uses a placeholder
    # answer; the answer text is short, so the estimate is dominated by evidence + rubric.
    gen_est = gen_llm.estimate_requests_cost(gen_reqs, batch=True)
    est_items = [
        JudgeItem(
            q.qid,
            q.question,
            _golds(q)[0],
            "placeholder",
            [(c.pid, c.text) for c in evidence[q.qid]],
        )
        for q in questions
    ]
    judge_est = judge.estimate_cost(est_items)
    print(
        f"Projected cost (batch): generation ${gen_est:.4f} + judging ${judge_est:.4f} = "
        f"${gen_est + judge_est:.4f}"
    )
    if not confirm_spend:
        print("Estimate only — re-run with --yes to spend.")
        return

    # 1. Generate answers (drop refusals/empties so we never judge or score a non-answer).
    gen_results = gen_llm.batch_complete(gen_reqs)
    answers = {
        qid: parse_answer(res.text)
        for qid, res in gen_results.items()
        if res.text and not res.refused
    }
    n_gen_missing = len(questions) - len(answers)
    gen_cost = sum(
        estimate_cost(r.model, r.input_tokens, r.output_tokens, batch=True)
        for r in gen_results.values()
        if not r.cached
    )

    # 2. Judge them (rubric prompt-cached, terse output, batched).
    items = [
        JudgeItem(
            q.qid,
            q.question,
            _golds(q)[0],
            answers[q.qid].answer,
            [(c.pid, c.text) for c in evidence[q.qid]],
        )
        for q in questions
        if q.qid in answers
    ]
    scores = judge.score(items)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_outputs(questions, answers, scores)

    # 3. Validate against gold. Use EM OR high token-F1 — strict EM would count the judge as
    # wrong precisely when it correctly credits a paraphrase ("USA" vs "United States"), which
    # the rubric tells it to reward. This is a proxy; the human-kappa study is the real check.
    by_qid = {q.qid: q for q in questions}
    common = [qid for qid in scores if qid in answers]
    n_judge_refused = len(items) - len(scores)
    if not common:
        print(
            f"\nNothing to validate: {n_gen_missing} generation misses, "
            f"{n_judge_refused} judge refusals — no answer was both generated and scored."
        )
        return
    judge_correctness = [scores[qid].correctness for qid in common]
    gold_correct = [
        bool(exact_match(answers[qid].answer, _golds(by_qid[qid])))
        or token_f1(answers[qid].answer, _golds(by_qid[qid])) >= 0.6
        for qid in common
    ]
    agree = agreement_with_gold(judge_correctness, gold_correct)

    # 4. Report.
    print(
        f"\n=== Judge calibration ({len(scores)}/{len(questions)} scored; "
        f"{n_gen_missing} gen misses, {n_judge_refused} judge refusals) ==="
    )
    print(f"  generator           {gen_model}")
    print(f"  judge model         {judge_model}")
    print(f"  rubric hash         {judge.rubric_hash}")
    for dim in SCORE_DIMENSIONS:
        vals = [getattr(scores[qid], dim) for qid in common]
        print(f"  mean {dim:18s} {sum(vals) / len(vals):.2f}")
    print(f"  agreement w/ gold   {agree['accuracy']:.3f}  (judge correctness>=4 vs EM or F1>=0.6)")
    print(f"  generation cost     ${gen_cost:.4f}")
    print(f"\nLabeling sheet -> {OUT_DIR / 'labeling_sheet.json'}")
    print("Fill its score fields, then re-run with --human-labels to get judge-vs-human kappa.")


def _write_outputs(
    questions: list[MuSiQueQuestion],
    answers: dict[str, AnswerOutput],
    scores: dict[str, JudgeScore],
) -> None:
    import json

    (OUT_DIR / "judge_scores.json").write_text(
        json.dumps({qid: vars(s) for qid, s in scores.items()}, indent=2, ensure_ascii=False)
    )
    sheet = [
        {
            "qid": q.qid,
            "question": q.question,
            "gold": _golds(q)[0],
            "answer": answers[q.qid].answer if q.qid in answers else "",
            **{d: "" for d in SCORE_DIMENSIONS},
        }
        for q in questions
    ]
    (OUT_DIR / "labeling_sheet.json").write_text(json.dumps(sheet, indent=2, ensure_ascii=False))


def report_human_kappa(labels_path: str) -> None:
    import json

    human = load_human_labels(labels_path)
    judge_raw = json.loads((OUT_DIR / "judge_scores.json").read_text())
    common = [qid for qid in human if qid in judge_raw]
    if not common:
        print("No overlapping qids between human labels and judge_scores.json.")
        return
    print(f"=== Judge vs human ({len(common)} labeled) — quadratic-weighted Cohen's kappa ===")
    for dim in SCORE_DIMENSIONS:
        h = [human[qid][dim] for qid in common]
        j = [int(judge_raw[qid][dim]) for qid in common]
        print(f"  {dim:18s} kappa {weighted_cohen_kappa(j, h):.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 judge calibration")
    parser.add_argument("--split", default="dev_eval")
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--model", default=settings.model_generation, help="generator model")
    parser.add_argument(
        "--judge-model",
        default=settings.model_generation,
        help="judge model; use a different/higher tier than --model to reduce self-preference",
    )
    parser.add_argument("--yes", action="store_true", help="confirm spend")
    parser.add_argument("--human-labels", help="path to a filled labeling sheet (kappa mode)")
    args = parser.parse_args()

    if args.human_labels:
        report_human_kappa(args.human_labels)
    else:
        run(args.split, args.n, args.model, args.judge_model, args.yes)


if __name__ == "__main__":
    main()
