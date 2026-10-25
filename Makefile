.PHONY: install db db-down migrate revision embed eval-chunks eval-retrieval eval dev lint format test check

install:
	cd backend && uv sync
	uv --directory backend run pre-commit install

db:
	docker compose up -d --wait db

db-down:
	docker compose down

# Applies to whatever DATABASE_URL points at (backend/.env or the environment).
migrate:
	cd backend && uv run alembic upgrade head

# Usage: make revision m="add fit_analyses"
revision:
	cd backend && uv run alembic revision --autogenerate -m "$(m)"

# Embeds chunks stored without embeddings (no VOYAGE_API_KEY at upload time, or Voyage failed).
embed:
	cd backend && uv run python -m app.ingestion.embed

# Evals (manual, non-deterministic; never in CI). They use a throwaway <db>_eval database.
# Export chunks with stable keys to label gold evidence from (see evals/README.md).
eval-chunks:
	cd backend && PYTHONPATH=.. uv run python -m evals.export_chunks

# Needs VOYAGE_API_KEY; writes evals/results/retrieval_v0.json. Extra flags: make eval-retrieval a="--k 10"
eval-retrieval:
	cd backend && PYTHONPATH=.. uv run python -m evals.retrieval $(a)

eval: eval-retrieval

dev:
	cd backend && uv run uvicorn app.main:app --reload --port 8000

lint:
	cd backend && uv run ruff check . ../evals && uv run ruff format --check . ../evals

format:
	cd backend && uv run ruff check --fix . ../evals && uv run ruff format . ../evals

test:
	cd backend && uv run pytest

check: lint test
