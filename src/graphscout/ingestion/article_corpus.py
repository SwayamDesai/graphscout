"""Build a full-article corpus from MuSiQue, with gold-paragraph -> chunk mapping.

Pipeline: collect the article titles MuSiQue references -> fetch full articles -> chunk them
-> map each question's gold paragraphs to the chunk(s) that cover them. Gold articles are
fetched first (guaranteed retrievable); distractor articles are added until a chunk target.

Recall becomes coverage-based: a gold paragraph is "retrieved" iff any chunk that covers it
is in the top-k. The gold map (qid -> list of covering-chunk-id sets, one per gold paragraph)
is written to a manifest and consumed by the eval harness.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from graphscout.ingestion.chunking import TokenCounter, chunk_document, word_token_counter
from graphscout.ingestion.models import Chunk, MuSiQueQuestion, Paragraph
from graphscout.ingestion.wikipedia import WikipediaClient

_WORD = re.compile(r"\w+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


@dataclass
class CorpusBuildStats:
    n_gold_titles: int
    n_gold_fetched: int
    n_distractor_fetched: int
    n_chunks: int
    n_gold_paragraphs: int
    n_gold_unmapped: int  # gold paragraphs with no covering chunk (should be ~0)

    @property
    def n_articles(self) -> int:
        return self.n_gold_fetched + self.n_distractor_fetched


def collect_titles(
    gold_questions: Iterable[MuSiQueQuestion], pool_questions: Iterable[MuSiQueQuestion]
) -> tuple[list[str], list[str], dict[str, list[tuple[str, str]]]]:
    """Return (gold_titles, distractor_titles, gold_paragraphs_by_qid).

    gold_paragraphs_by_qid maps each eval qid to its gold (title, text) pairs, used later to
    compute covering chunks. Distractor titles are every other title in the pool.
    """
    gold_titles: list[str] = []
    gold_seen: set[str] = set()
    gold_paras: dict[str, list[tuple[str, str]]] = {}
    for q in gold_questions:
        by_pid = {p.pid: p for p in q.paragraphs}
        paras: list[tuple[str, str]] = []
        for pid in q.support_pids:
            p = by_pid.get(pid)
            if p is None:
                continue
            paras.append((p.title, p.text))
            if p.title not in gold_seen:
                gold_seen.add(p.title)
                gold_titles.append(p.title)
        gold_paras[q.qid] = paras

    distractor_titles: list[str] = []
    seen = set(gold_seen)
    for q in pool_questions:
        for p in q.paragraphs:
            if p.title not in seen:
                seen.add(p.title)
                distractor_titles.append(p.title)
    return gold_titles, distractor_titles, gold_paras


def _covering_chunks(gold_text: str, chunks: list[Chunk], threshold: float = 0.6) -> list[str]:
    """Chunk ids whose body covers the gold paragraph (token overlap >= threshold); falls back
    to the single best chunk if none clears the bar (cleaned text / boundary straddle)."""
    g = _tokens(gold_text)
    if not g or not chunks:
        return []
    scored: list[tuple[float, str]] = []
    for c in chunks:
        cset = set(_tokens(c.parent_text))
        overlap = sum(1 for w in g if w in cset) / len(g)
        scored.append((overlap, c.chunk_id))
    scored.sort(reverse=True)
    covering = [cid for ov, cid in scored if ov >= threshold]
    if not covering and scored[0][0] > 0:
        covering = [scored[0][1]]
    return covering


def build_article_corpus(
    client: WikipediaClient,
    gold_titles: list[str],
    distractor_titles: list[str],
    gold_paras: dict[str, list[tuple[str, str]]],
    *,
    max_tokens: int,
    target_chunks: int,
    count: TokenCounter = word_token_counter,
    progress: bool = False,
) -> tuple[list[Chunk], dict[str, list[list[str]]], CorpusBuildStats]:
    """Fetch + chunk gold articles (always) then distractors (until target_chunks), and compute
    the gold map. Returns (chunks, gold_map, stats)."""
    article_chunks: dict[str, list[Chunk]] = {}
    chunks: list[Chunk] = []
    n_gold_fetched = 0
    n_distractor_fetched = 0

    def add(title: str) -> bool:
        text = client.fetch(title)
        if not text:
            return False
        doc = Paragraph.create(title, text)
        ch = chunk_document(doc, max_tokens, count)
        article_chunks[title] = ch
        chunks.extend(ch)
        return True

    titles_iter: Iterable[str] = gold_titles
    if progress:
        from tqdm import tqdm

        titles_iter = tqdm(gold_titles, desc="gold articles")
    for title in titles_iter:
        if add(title):
            n_gold_fetched += 1

    dist_iter: Iterable[str] = distractor_titles
    if progress:
        from tqdm import tqdm

        dist_iter = tqdm(distractor_titles, desc="distractor articles")
    for title in dist_iter:
        if len(chunks) >= target_chunks:
            break
        if add(title):
            n_distractor_fetched += 1

    gold_map: dict[str, list[list[str]]] = {}
    n_gold_paras = 0
    n_unmapped = 0
    for qid, paras in gold_paras.items():
        sets: list[list[str]] = []
        for title, text in paras:
            n_gold_paras += 1
            covering = _covering_chunks(text, article_chunks.get(title, []))
            if not covering:
                n_unmapped += 1
            sets.append(covering)
        gold_map[qid] = sets

    stats = CorpusBuildStats(
        n_gold_titles=len(gold_titles),
        n_gold_fetched=n_gold_fetched,
        n_distractor_fetched=n_distractor_fetched,
        n_chunks=len(chunks),
        n_gold_paragraphs=n_gold_paras,
        n_gold_unmapped=n_unmapped,
    )
    return chunks, gold_map, stats
