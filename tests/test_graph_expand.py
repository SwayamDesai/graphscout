"""GraphExpandRetriever: fuse -> graph-walk -> rerank, with fake driver/conn (no live DB)."""

from graphscout.retrieval.base import ScoredChunk
from graphscout.retrieval.graph_expand import GraphExpandRetriever


class _StaticRetriever:
    def __init__(self, chunks: list[ScoredChunk]) -> None:
        self._chunks = chunks

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        return self._chunks[:k]


class _FakeSession:
    def __init__(self, neighbor_ids: list[str]) -> None:
        self._neighbor_ids = neighbor_ids
        self.seen: dict = {}

    def run(self, cypher: str, **params: object) -> list[dict]:
        self.seen = params
        return [{"cid": cid} for cid in self._neighbor_ids]

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *a: object) -> None:
        return None


class _FakeDriver:
    def __init__(self, neighbor_ids: list[str]) -> None:
        self.session_obj = _FakeSession(neighbor_ids)
        self.closed = False

    def session(self) -> _FakeSession:
        return self.session_obj

    def close(self) -> None:
        self.closed = True


class _FakeCursor:
    def __init__(self, rows: list[tuple]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple]:
        return self._rows


class _FakeConn:
    def __init__(self, rows_by_ids: dict[str, tuple]) -> None:
        self._rows_by_ids = rows_by_ids
        self.fetched: list[str] = []

    def execute(self, sql: str, params: tuple) -> _FakeCursor:
        (ids,) = params
        self.fetched = list(ids)
        return _FakeCursor([self._rows_by_ids[i] for i in ids if i in self._rows_by_ids])


class _IdentityReranker:
    """Returns candidates in the given order (top_k truncation only) — lets us assert placement
    without depending on a real cross-encoder's scores."""

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        return candidates[:top_k]


def _chunk(cid: str, source: str = "dense") -> ScoredChunk:
    return ScoredChunk(cid, f"p_{cid}", f"T_{cid}", f"text {cid}", 1.0, source)


def _row(cid: str) -> tuple:
    return (cid, f"p_{cid}", f"T_{cid}", f"expanded text {cid}")


def test_graph_expand_pulls_in_neighbor_chunks() -> None:
    dense = _StaticRetriever([_chunk("c1"), _chunk("c2")])
    lexical = _StaticRetriever([_chunk("c1"), _chunk("c3")])
    driver = _FakeDriver(neighbor_ids=["cX", "c1"])  # cX is new; c1 already in pool
    conn = _FakeConn({"cX": _row("cX")})

    r = GraphExpandRetriever(dense, lexical, None, driver, conn, first_stage_k=10, seed_chunks=8)
    out = r.retrieve("q", k=10)

    ids = {c.chunk_id for c in out}
    assert "cX" in ids  # neighbor chunk pulled in
    assert {"c1", "c2", "c3"} <= ids  # original fused hits kept
    # only the genuinely-new neighbor was fetched from Postgres (c1 was already present)
    assert conn.fetched == ["cX"]
    expanded = next(c for c in out if c.chunk_id == "cX")
    assert expanded.source == "graph_expand"


def test_no_seeds_means_no_expansion() -> None:
    empty = _StaticRetriever([])
    driver = _FakeDriver(neighbor_ids=["cX"])
    conn = _FakeConn({"cX": _row("cX")})
    r = GraphExpandRetriever(empty, empty, None, driver, conn)
    assert r.retrieve("q", k=10) == []
    assert conn.fetched == []  # never queried Postgres


def test_reserved_graph_slots_land_inside_top_final_k() -> None:
    # 10 vector hits, 3 graph-expanded neighbors; reserve 2 graph slots inside a final_k of 8.
    dense = _StaticRetriever([_chunk(f"v{i}") for i in range(10)])
    lexical = _StaticRetriever([])
    driver = _FakeDriver(neighbor_ids=["g1", "g2", "g3"])
    conn = _FakeConn({cid: _row(cid) for cid in ("g1", "g2", "g3")})
    r = GraphExpandRetriever(
        dense,
        lexical,
        _IdentityReranker(),  # type: ignore[arg-type]
        driver,
        conn,
        first_stage_k=10,
        seed_chunks=8,
        graph_reserve=2,
        final_k=8,
    )
    out = r.retrieve("q", k=50)
    top8 = [c.chunk_id for c in out[:8]]
    # 6 vector hits, then the 2 reserved graph chunks — all within the scored top-8
    assert top8 == ["v0", "v1", "v2", "v3", "v4", "v5", "g1", "g2"]
    assert out[6].source == "graph_expand" and out[7].source == "graph_expand"


def test_close_closes_driver() -> None:
    driver = _FakeDriver([])
    empty = _StaticRetriever([])
    r = GraphExpandRetriever(empty, empty, None, driver, _FakeConn({}))
    r.close()
    assert driver.closed is True
