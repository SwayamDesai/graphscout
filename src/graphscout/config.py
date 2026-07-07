"""Central typed configuration (12-factor: everything overridable via env vars).

Model tiering is a budget-critical, deliberate decision — see docs/decisions/006.
"""

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env into the process environment so the Anthropic SDK sees ANTHROPIC_API_KEY
# (it reads os.environ, not our GRAPHSCOUT_-prefixed settings). Never fails if .env is absent.
load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GRAPHSCOUT_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Infrastructure (non-default host ports; see docker-compose.yml) ---
    postgres_dsn: str = "postgresql://graphscout:graphscout-local@localhost:5433/graphscout"
    neo4j_uri: str = "bolt://localhost:7688"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "graphscout-local"

    # --- Model tiering (task criticality -> model tier; ADR-006) ---
    model_extraction: str = "claude-haiku-4-5"  # bulk entity/relation extraction, batched
    model_generation: str = "claude-sonnet-5"  # dev-time answer generation + judging, batched
    model_headline: str = "claude-opus-4-8"  # one final headline eval run + judge pass

    # --- Dataset ---
    dataset_id: str = "dgslibisey/MuSiQue"  # MuSiQue-Answerable (ADR-007)
    eval_source_split: str = "validation"

    # --- Embeddings (local, free; pinned to avoid silent drift) ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # --- Retrieval defaults (ablated in Phase 2; these are the starting points) ---
    chunk_max_tokens: int = 400
    first_stage_k: int = 50  # hybrid candidates fed to the reranker
    rerank_model: str = "BAAI/bge-reranker-base"
    final_k: int = 8  # context chunks given to the answer model

    # --- Budget guardrails ---
    max_batch_cost_usd: float = 5.0  # any batch projected above this requires confirmation
    llm_cache_dir: str = ".llm_cache"


settings = Settings()
