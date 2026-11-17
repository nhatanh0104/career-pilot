.PHONY: install db db-down migrate revision embed seed-demo smoke eval-chunks eval-label-fit eval-label-claims eval-retrieval eval-extraction eval-fit eval-generation eval-grounding eval-interview eval-coach eval eval-all dev web api-types web-check lint format test check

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

# Wipes and reseeds the demo user (persona_sam + 2 jobs + 1 analysis) in DATABASE_URL.
# Dry run without a="--yes". Needs VOYAGE_API_KEY + Bedrock. Usage: make seed-demo u=<uuid> a=--yes
seed-demo:
	cd backend && PYTHONPATH=.. uv run python -m scripts.seed_demo $(u) $(a)

# Post-deploy check of the live API (real LLM calls; never in CI). Env vars: backend/scripts/smoke.py
smoke:
	cd backend && uv run python -m scripts.smoke

# Evals (manual, non-deterministic; never in CI). They use a throwaway <db>_eval database.
# Export chunks with stable keys to label gold evidence from (see evals/README.md).
eval-chunks:
	cd backend && PYTHONPATH=.. uv run python -m evals.export_chunks

# Labeling sheets + blank rows (no DB, no network; see evals/README.md). Sheets go to the
# gitignored evals/data/labeling/. Usage: make eval-label-claims a="--from ../evals/results/data_v1/generation_v1.json"
eval-label-fit:
	cd backend && PYTHONPATH=.. uv run python -m evals.labeling fit $(a)

eval-label-claims:
	cd backend && PYTHONPATH=.. uv run python -m evals.labeling claims $(a)

# Results go to evals/results/data_v1/ (the top-level results/*.json files are the v0 record).
# Needs VOYAGE_API_KEY; writes evals/results/data_v1/retrieval.json. Extra flags: make eval-retrieval a="--k 10"
eval-retrieval:
	cd backend && PYTHONPATH=.. uv run python -m evals.retrieval $(a)

# Needs AWS credentials (Bedrock) + VOYAGE_API_KEY; writes evals/results/data_v1/extraction_v1.json.
# Without m=, runs MODEL_MAIN from backend/.env.
# Usage: make eval-extraction m="us.amazon.nova-lite-v1:0 global.amazon.nova-2-lite-v1:0" a="--runs 2"
eval-extraction:
	cd backend && PYTHONPATH=.. uv run python -m evals.extraction $(if $(m),--models $(m)) $(a)

# Needs AWS credentials (Bedrock) + VOYAGE_API_KEY; writes evals/results/data_v1/fit_v3.json.
# Usage: make eval-fit m="us.amazon.nova-lite-v1:0 global.amazon.nova-2-lite-v1:0" a="--runs 2"
eval-fit:
	cd backend && PYTHONPATH=.. uv run python -m evals.fit $(if $(m),--models $(m)) $(a)

# Needs AWS credentials (Bedrock) + VOYAGE_API_KEY; writes evals/results/data_v1/generation_v1.json.
# Usage: make eval-generation m="us.amazon.nova-lite-v1:0" a="--kinds cover_letter --jds jd01"
eval-generation:
	cd backend && PYTHONPATH=.. uv run python -m evals.generation $(if $(m),--models $(m)) $(a)

# Needs AWS credentials (Bedrock) + VOYAGE_API_KEY; writes evals/results/data_v1/interview_questions_<prompt version>.json.
# Usage: make eval-interview m="us.amazon.nova-lite-v1:0" a="--jds jd01 --questions 6"
eval-interview:
	cd backend && PYTHONPATH=.. uv run python -m evals.interview $(if $(m),--models $(m)) $(a)

# Needs AWS credentials (Bedrock) + VOYAGE_API_KEY; writes evals/results/data_v1/coach_<prompt version>.json.
# Usage: make eval-coach m="moonshotai.kimi-k2.5 us.amazon.nova-lite-v1:0" a="--runs 3"
eval-coach:
	cd backend && PYTHONPATH=.. uv run python -m evals.coach $(if $(m),--models $(m)) $(a)

# Needs AWS credentials (Bedrock); no Voyage calls. Judge calibration on the 30 labeled claims;
# writes evals/results/data_v1/grounding_v1.json. Without m=, runs MODEL_JUDGE (else MODEL_MAIN).
eval-grounding:
	cd backend && PYTHONPATH=.. uv run python -m evals.grounding $(if $(m),--models $(m)) $(a)

# Every eval with the production model routes → evals/results/data_v1/ + summary.json.
# Usage: make eval a="--runs 3", make eval a="--only fit grounding", make eval a="--fake" (offline)
eval eval-all:
	cd backend && PYTHONPATH=.. uv run python -m evals.run_all $(a)

dev:
	cd backend && uv run uvicorn app.main:app --reload --port 8000

# Frontend (Next.js) on :3000; needs frontend/.env.local (copy frontend/.env.example).
web:
	cd frontend && pnpm dev

# Regenerates the frontend's API types from the backend's OpenAPI spec (no server needed).
# Run after changing a route or schema; CI fails if frontend/openapi.json is stale.
api-types:
	cd backend && uv run python -m app.openapi > ../frontend/openapi.json
	cd frontend && pnpm gen:api

web-check:
	cd frontend && pnpm lint && pnpm typecheck && pnpm build

lint:
	cd backend && uv run ruff check . ../evals && uv run ruff format --check . ../evals

format:
	cd backend && uv run ruff check --fix . ../evals && uv run ruff format . ../evals

test:
	cd backend && uv run pytest

check: lint test
