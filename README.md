# CareerPilot

An AI job-search workspace. Upload your résumé and notes, paste a job description, and get a fit analysis in which every requirement is matched to cited evidence from your own documents, with gaps listed explicitly. Planned features include a grounded cover-letter generator, an interview coach that calls tools, and a job tracker.

**Stack:** FastAPI · Postgres + pgvector (hybrid vector and full-text search) · an LLM on Amazon Bedrock (model being chosen) · Voyage embeddings · Next.js.

> **Status:** early development. So far: a FastAPI app with `GET /health`, and the database schema (documents, chunks with pgvector + full-text indexes, jobs, requirements, LLM call log) managed by Alembic.

## Prerequisites

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Docker (for local Postgres)
- `make`

## Run locally

```bash
make install                        # install dependencies and pre-commit hooks
cp .env.example backend/.env        # optional: the app starts without any keys
make db                             # start Postgres 17 + pgvector on :5432
make migrate                        # create the schema (alembic upgrade head)
make dev                            # start the API on :8000 with auto-reload
curl localhost:8000/health
```

Configuration comes from environment variables or `backend/.env`. See `backend/app/config.py`. Run `make db-down` to stop the database.

## Test and lint

```bash
make test       # pytest
make lint       # ruff check + format check
make format     # auto-fix lint issues and format
make check      # lint + test (same as CI)
```

Integration tests (`tests/integration/`) need `make db` running. They create and drop a separate `careerpilot_test` database, so your dev data is untouched; without a database they're skipped locally (but fail in CI).

## Database migrations

```bash
make migrate                         # apply all migrations to DATABASE_URL
make revision m="add fit_analyses"   # autogenerate a migration from model changes; review it before committing
```

To migrate the hosted Supabase database, point `DATABASE_URL` at its **session pooler** connection string for one command:

```bash
cd backend && DATABASE_URL='postgresql+psycopg://postgres.<ref>:<password>@<host>.pooler.supabase.com:5432/postgres?sslmode=require' uv run alembic upgrade head
```

To run a single test, from `backend/`:

```bash
uv run pytest tests/unit/test_health.py::test_health_returns_ok
```

CI (`.github/workflows/ci.yml`) runs lint and tests (against a pgvector Postgres service container) on pushes to `main` and on pull requests, plus a separate gitleaks secret scan.
