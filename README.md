# CareerPilot

An AI job-search workspace. Upload your résumé and notes, paste a job description, and get a fit analysis in which every requirement is matched to cited evidence from your own documents, with gaps listed explicitly. Planned features include a grounded cover-letter generator, an interview coach that calls tools, and a job tracker.

**Stack:** FastAPI · Postgres + pgvector (hybrid vector and full-text search) · Amazon Nova Lite on Bedrock · Voyage embeddings · Next.js.

> **Status:** early development. The API ingests documents (parse → chunk → embed), runs hybrid search, extracts requirements from a job description and produces a cited fit analysis. The web app has login (Supabase Auth), document upload, and job creation; the fit-analysis page and deployment come next.

## Prerequisites

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Node 24 and [pnpm](https://pnpm.io/) (for the web app)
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

### Web app

```bash
cd frontend && pnpm install && cp .env.example .env.local   # fill in the Supabase URL + publishable key
make web                                                    # Next.js on :3000 (needs `make dev` running)
```

Sign-in uses Supabase Auth (email + password). There is no sign-up page: create users in the Supabase dashboard (Authentication → Users) and turn off "Allow new users to sign up". Until JWT verification lands in the API, the backend ignores the token and serves the local dev user (`DEV_USER_ID`), and only under `ENV=local`.

After changing an API route or schema, run `make api-types` to regenerate `frontend/openapi.json` and the TypeScript types (CI fails if they're stale). `make web-check` runs the frontend's lint, typecheck and build.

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

CI (`.github/workflows/ci.yml`) runs lint and tests (against a pgvector Postgres service container) on pushes to `main` and on pull requests, a frontend job (generated types current, lint, typecheck, build), plus a separate gitleaks secret scan.
