"""Judge calibration — the statistics that turn "an LLM scored it" into a trustworthy judge.

- weighted_cohen_kappa: judge-vs-human agreement on the 1-5 scores. Quadratic weights, because
  the scale is ordinal — disagreeing 5-vs-1 is worse than 5-vs-4.
- agreement_with_gold: does the judge's correctness track the benchmark's gold labels? Uses
  labels we already have, so it validates the judge with no human effort.
- position_bias: for pairwise comparison, judge each pair in both orders; a consistent judge
  returns the mirror verdict. Measures (and lets us report) order sensitivity.

Plus a labeling-sheet writer so a human can score a sample once and we compute kappa against it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

SCORE_DIMENSIONS = ("correctness", "faithfulness", "completeness", "citation_accuracy")


def weighted_cohen_kappa(
    a: Sequence[int], b: Sequence[int], categories: Sequence[int] = (1, 2, 3, 4, 5)
) -> float:
    """Quadratic-weighted Cohen's kappa between two ordinal ratings. 1.0 = perfect,
    0.0 = chance, <0 = worse than chance."""
    if len(a) != len(b):
        raise ValueError("rating sequences must be equal length")
    n = len(a)
    if n == 0:
        return 0.0
    k = len(categories)
    idx = {c: i for i, c in enumerate(categories)}
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b, strict=True):
        obs[idx[x]][idx[y]] += 1
    row = [sum(obs[i]) for i in range(k)]
    col = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    exp = [[row[i] * col[j] / n for j in range(k)] for i in range(k)]
    w = [[((i - j) ** 2) / ((k - 1) ** 2) for j in range(k)] for i in range(k)]
    num = sum(w[i][j] * obs[i][j] for i in range(k) for j in range(k))
    den = sum(w[i][j] * exp[i][j] for i in range(k) for j in range(k))
    if den == 0:  # one rater used a single category — no expected disagreement
        return 1.0
    return 1.0 - num / den


def agreement_with_gold(
    judge_correctness: Sequence[int], gold_correct: Sequence[bool], threshold: int = 4
) -> dict[str, float]:
    """How often the judge's correctness (>= threshold => 'correct') agrees with the
    benchmark's gold labels. Free validation using labels we already have."""
    n = len(judge_correctness)
    if n == 0:
        return {"accuracy": 0.0, "n": 0.0}
    hits = sum(
        (jc >= threshold) == bool(g) for jc, g in zip(judge_correctness, gold_correct, strict=True)
    )
    return {"accuracy": hits / n, "n": float(n)}


def position_bias(verdict_pairs: Sequence[tuple[str, str]]) -> dict[str, float]:
    """Given (verdict_AB, verdict_BA) per item — the second judged with answers swapped —
    measure how order-sensitive the judge is.

    Consistent means the verdict tracks the answer, not the slot: if forward says 'A',
    the swapped run should say 'B'. Returns consistency, bias_rate (1 - consistency), and
    first_slot_preference (tendency to pick whatever is listed first)."""
    if not verdict_pairs:
        return {"consistency": 0.0, "bias_rate": 0.0, "first_slot_preference": 0.0}
    remap = {"A": "B", "B": "A", "tie": "tie"}  # map swapped verdict back to original answers
    consistent = 0
    first_slot_picks = 0
    for ab, ba in verdict_pairs:
        if ab == remap[ba]:
            consistent += 1
        first_slot_picks += (ab == "A") + (ba == "A")
    n = len(verdict_pairs)
    return {
        "consistency": consistent / n,
        "bias_rate": 1.0 - consistent / n,
        "first_slot_preference": first_slot_picks / (2 * n),
    }


# --- human labeling sheet IO ------------------------------------------------------
def write_labeling_sheet(items: Sequence[dict[str, object]], path: str | Path) -> None:
    """Write a JSON sheet a human fills in (correctness/faithfulness/... per qid), which we
    then load and compare to the judge via weighted_cohen_kappa."""
    Path(path).write_text(json.dumps(list(items), indent=2, ensure_ascii=False))


def load_human_labels(path: str | Path) -> dict[str, dict[str, int]]:
    """Read a filled labeling sheet -> {qid: {dimension: score}}. Only the score dimensions
    are parsed; context fields (question, answer, gold) are ignored. Unfilled rows are skipped."""
    rows = json.loads(Path(path).read_text())
    labels: dict[str, dict[str, int]] = {}
    for r in rows:
        scored = {d: int(r[d]) for d in SCORE_DIMENSIONS if str(r.get(d, "")).strip() != ""}
        if len(scored) == len(SCORE_DIMENSIONS):
            labels[r["qid"]] = scored
    return labels
