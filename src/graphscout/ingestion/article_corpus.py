"""Build a full-article corpus from MuSiQue, with gold-paragraph -> chunk mapping.

Pipeline: collect the article titles MuSiQue references -> fetch full articles -> chunk them
-> map each question's gold paragraphs to the chunk(s) that cover them. Gold articles are
fetched first; distractor articles are added until a chunk target.

Recall becomes coverage-based: a gold paragraph is "retrieved" iff any chunk that covers it
is in the top-k. Two eval-integrity guarantees mirror the old protected-gold corpus:
- The recall ceiling stays 1.0: a gold paragraph whose live article didn't resolve (or drifted
  since MuSiQue's 2019 snapshot so no chunk covers it) has its raw MuSiQue text injected as a
  fallback chunk, so gold is always retrievable.
- Mapping is content-word based with a floor, so a drifted gold paragraph is marked unmapped
  (-> fallback) rather than silently bound to a topically-similar but wrong chunk.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from graphscout.ingestion.chunking import TokenCounter, chunk_document, word_token_counter
from graphscout.ingestion.models import Chunk, MuSiQueQuestion, Paragraph
from graphscout.ingestion.wikipedia import WikipediaClient

_WORD = re.compile(r"\w+")
# Overlap is measured on content words so shared stopwords/topic-words can't inflate it.
_STOPWORDS = frozenset(
    [
        "the",
        "a",
        "an",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "and",
        "or",
        "but",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "he",
        "she",
        "they",
        "them",
        "his",
        "her",
        "their",
        "as",
        "by",
        "with",
        "from",
        "into",
        "out",
        "up",
        "down",
        "over",
        "under",
        "which",
        "who",
        "whom",
        "whose",
        "what",
        "when",
        "where",
        "why",
        "how",
        "not",
        "no",
        "nor",
        "so",
        "than",
        "then",
        "there",
        "here",
        "also",
    ]
)
_INCLUSION = 0.4  # a chunk covers a gold paragraph iff content-word overlap >= this


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _content_tokens(text: str) -> set[str]:
    return {t for t in _tokens(text) if t not in _STOPWORDS}


@dataclass
class CorpusBuildStats:
    n_gold_titles: int
    n_gold_fetched: int
    n_gold_missing: int
    n_distractor_fetched: int
    n_articles: int
    n_chunks: int
    n_gold_paragraphs: int
    n_fallback_injected: int  # gold paras with no covering chunk -> raw text injected


def collect_titles(
    gold_questions: Iterable[MuSiQueQuestion], pool_questions: Iterable[MuSiQueQuestion]
) -> tuple[list[str], list[str], dict[str, list[tuple[str, str]]]]:
    """Return (gold_titles, distractor_titles, gold_paragraphs_by_qid)."""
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


def _covering_chunks(gold_text: str, chunks: list[Chunk]) -> list[str]:
    """Chunk ids whose body covers the gold paragraph (content-word overlap >= _INCLUSION).
    Returns [] (=> caller injects a fallback) when even the best chunk is below the floor, so a
    drifted/removed gold paragraph is never silently bound to a wrong chunk. Multiple chunks can
    be returned (a gold paragraph straddling a chunk boundary is covered by retrieving either)."""
    g = _content_tokens(gold_text)
    if not g or not chunks:
        return []
    scored = [(len(g & _content_tokens(c.parent_text)) / len(g), c.chunk_id) for c in chunks]
    if max(ov for ov, _ in scored) < _INCLUSION:
        return []
    return [cid for ov, cid in scored if ov >= _INCLUSION]


def _fallback_chunk(title: str, text: str) -> Chunk:
    doc = Paragraph.create(title, text)
    return Chunk(
        chunk_id=f"goldfb:{doc.pid}",
        pid=doc.pid,
        title=doc.title,
        section=None,
        embed_text=f"{doc.title}: {doc.text}",
        parent_text=doc.text,
        ordinal=0,
    )


def _bar(titles: list[str], desc: str, progress: bool) -> Iterable[str]:
    if not progress:
        return titles
    from tqdm import tqdm

    bar: Iterable[str] = tqdm(titles, desc=desc)
    return bar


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
    """Fetch + chunk gold articles (always) then distractors (until target_chunks), dedup
    redirects by resolved title, compute the gold map, and inject fallback chunks so every gold
    paragraph is retrievable. Returns (chunks, gold_map, stats)."""
    resolved_chunks: dict[str, list[Chunk]] = {}  # resolved title -> its chunks
    requested_to_resolved: dict[str, str] = {}
    chunks: list[Chunk] = []
    n_gold_fetched = n_gold_missing = n_distractor_fetched = 0

    def add(title: str) -> str:
        res = client.fetch(title)
        if res.status != "ok" or not res.resolved_title or not res.extract:
            return res.status
        rt = res.resolved_title
        requested_to_resolved[title] = rt
        if rt not in resolved_chunks:  # dedup redirects/normalization to the same page
            ch = chunk_document(Paragraph.create(rt, res.extract), max_tokens, count)
            resolved_chunks[rt] = ch
            chunks.extend(ch)
        return "ok"

    for title in _bar(gold_titles, "gold articles", progress):
        if add(title) == "ok":
            n_gold_fetched += 1
        else:
            n_gold_missing += 1

    for title in _bar(distractor_titles, "distractor articles", progress):
        if len(chunks) >= target_chunks:
            break
        if add(title) == "ok":
            n_distractor_fetched += 1

    gold_map: dict[str, list[list[str]]] = {}
    injected: dict[str, Chunk] = {}
    n_gold_paras = 0
    for qid, paras in gold_paras.items():
        sets: list[list[str]] = []
        for title, text in paras:
            n_gold_paras += 1
            rt = requested_to_resolved.get(title)
            covering = _covering_chunks(text, resolved_chunks.get(rt, []) if rt else [])
            if not covering:
                fb = _fallback_chunk(title, text)
                if fb.chunk_id not in injected:
                    injected[fb.chunk_id] = fb
                    chunks.append(fb)
                covering = [fb.chunk_id]
            sets.append(covering)
        gold_map[qid] = sets

    stats = CorpusBuildStats(
        n_gold_titles=len(gold_titles),
        n_gold_fetched=n_gold_fetched,
        n_gold_missing=n_gold_missing,
        n_distractor_fetched=n_distractor_fetched,
        n_articles=len(resolved_chunks),
        n_chunks=len(chunks),
        n_gold_paragraphs=n_gold_paras,
        n_fallback_injected=len(injected),
    )
    return chunks, gold_map, stats
