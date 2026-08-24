.PHONY: help up down install lint typecheck test fmt check ingest retrieval-eval eval demo serve graph-estimate graph-extract graph-build graph-summarize

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

up: ## Start local infrastructure (Postgres+pgvector, Neo4j)
	docker compose up -d --wait

down: ## Stop local infrastructure
	docker compose down

install: ## Install dependencies (incl. dev) with uv
	uv sync

lint: ## Ruff lint + format check
	uv run ruff check .
	uv run ruff format --check .

typecheck: ## mypy strict
	uv run mypy

test: ## Unit tests (fast, no LLM calls)
	uv run pytest

fmt: ## Auto-format
	uv run ruff format .
	uv run ruff check --fix .

check: lint typecheck test ## Everything CI runs

prompt-check: ## Fail if a prompt changed without refreshing its baseline manifest (free)
	uv run python -m graphscout.evals.regression --check-prompts

ingest: ## Build corpus + indexes (Phase 1)
	uv run python -m graphscout.ingestion.run

retrieval-eval: ## Free retrieval-only records for both arms (dense vs hybrid+rerank), no LLM cost
	uv run python -m graphscout.evals.harness --arm baseline --split dev_eval --retrieval-only
	uv run python -m graphscout.evals.harness --arm graph --split dev_eval --retrieval-only

eval: ## Eval harness — estimate only (add ARGS="--yes" to spend). e.g. make eval ARGS="--arm baseline --split dev_slice --yes"
	uv run python -m graphscout.evals.harness $(ARGS)

demo: up ## 30-second demo — free retrieval-only run on the tiny dev slice
	uv run python -m graphscout.evals.harness --arm baseline --split dev_slice --retrieval-only

graph-estimate: ## Phase 4: project extraction cost and stop (FREE — the paid boundary)
	uv run python -m graphscout.graph.build estimate

graph-extract: ## Phase 4: run Haiku entity/relation extraction (PAID — add ARGS="--yes")
	uv run python -m graphscout.graph.build extract $(ARGS)

graph-build: ## Phase 4: resolve + load to Neo4j + Leiden communities (FREE, after extraction)
	uv run python -m graphscout.graph.build graph

graph-summarize: ## Phase 4: community summaries (PAID — add ARGS="--yes")
	uv run python -m graphscout.graph.build summarize $(ARGS)
