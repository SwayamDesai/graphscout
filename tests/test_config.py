"""Phase 0 smoke tests: settings load with sane defaults and the tiering is intact."""

from graphscout.config import Settings


def test_settings_load_with_defaults() -> None:
    s = Settings(_env_file=None)
    assert s.embedding_dim == 384
    assert s.final_k <= s.first_stage_k


def test_model_tiering_is_configured() -> None:
    s = Settings(_env_file=None)
    # Budget-critical invariant (ADR-006): three distinct tiers by task criticality.
    assert s.model_extraction.startswith("claude-haiku")
    assert s.model_generation.startswith("claude-sonnet")
    assert s.model_headline.startswith("claude-opus")
