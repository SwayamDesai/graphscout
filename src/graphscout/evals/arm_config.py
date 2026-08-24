"""Load an arm's config as base.yaml overlaid with configs/arms/<arm>.yaml, and build the
arm's retriever *from that config*.

This is what makes "the diff between arm configs IS the experiment" literally true: each arm's
retrieval pipeline, first_stage_k, and k come from its YAML, not from a hardcoded branch.
Editing configs/arms/graph.yaml changes what the graph arm does — with nothing else touched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import psycopg
import yaml

from graphscout.config import settings
from graphscout.graph import neo4j_loader
from graphscout.ingestion.embedder import Embedder
from graphscout.retrieval import (
    DenseRetriever,
    GraphExpandRetriever,
    HybridRetriever,
    LexicalRetriever,
    Reranker,
    Retriever,
)

CONFIGS = Path(__file__).resolve().parents[3] / "configs"


def load_arm_config(arm: str) -> dict[str, Any]:
    """base.yaml with configs/arms/<arm>.yaml overlaid (arm wins; dict sections deep-merged)."""
    base: dict[str, Any] = yaml.safe_load((CONFIGS / "base.yaml").read_text())
    arm_cfg: dict[str, Any] = yaml.safe_load((CONFIGS / "arms" / f"{arm}.yaml").read_text())
    merged = dict(base)
    for key, val in arm_cfg.items():
        if key == "extends":
            continue
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **val}
        else:
            merged[key] = val
    return merged


def retrieval_params(cfg: dict[str, Any]) -> tuple[list[str], int, int]:
    """Return (pipeline, first_stage_k, k) from an arm config."""
    r = cfg.get("retrieval", {})
    pipeline = list(r.get("pipeline", ["dense"]))
    first_stage_k = int(r.get("first_stage_k", settings.first_stage_k))
    k = int(r.get("k", settings.final_k))
    return pipeline, first_stage_k, k


def build_retriever(cfg: dict[str, Any], conn: psycopg.Connection, embedder: Embedder) -> Retriever:
    """Construct the arm's retriever from its config.retrieval.pipeline."""
    pipeline, first_stage_k, k = retrieval_params(cfg)
    stages = set(pipeline)
    dense = DenseRetriever(conn, embedder)
    if stages <= {"dense"}:
        return dense
    lexical = LexicalRetriever(conn)
    reranker = Reranker(settings.rerank_model) if "rerank" in stages else None
    if "graph_expand" in stages:
        # Arm 2's real graph step: fuse -> walk one hop in Neo4j -> reserve graph slots in the
        # scored top-k. Opens its own Neo4j driver; the harness closes it after retrieval.
        driver = neo4j_loader.connect(
            settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
        )
        return GraphExpandRetriever(
            dense, lexical, reranker, driver, conn, first_stage_k=first_stage_k, final_k=k
        )
    return HybridRetriever(dense, lexical, reranker, first_stage_k=first_stage_k)
