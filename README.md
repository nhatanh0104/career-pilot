# CareerPilot

An AI job-search workspace. Upload your résumé and notes, paste a job description, and get a fit analysis in which every requirement is matched to cited evidence from your own documents, with gaps listed explicitly. Planned features include a grounded cover-letter generator, an interview coach that calls tools, and a job tracker.

**Stack:** FastAPI · Postgres + pgvector (hybrid vector and full-text search) · Amazon Nova Lite on Bedrock · Voyage embeddings · Next.js.

**Live demo:** https://career-pilot-indol-omega.vercel.app (accounts are created by invitation; the API runs on Render's free plan, so the first request after a quiet period can take up to a minute).

> **Status:** early development, deployed. The API ingests documents (parse → chunk → embed), runs hybrid search, extracts requirements from a job description and produces a cited fit analysis. The web app has login (Supabase Auth), document upload, jobs with a status dropdown, and the fit-analysis page. The tracker, cover-letter generator and interview coach come next.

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

Sign-in uses Supabase Auth (email + password or Google, with self-serve sign-up). With `SUPABASE_URL` set, the API checks every token, also locally; with it empty, the API serves the local dev user (`DEV_USER_ID`), and only under `ENV=local`.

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

## Deploy

Vercel (frontend) → Render (FastAPI Docker image, free plan, Singapore) → Supabase (Postgres + pgvector, Auth; Mumbai). Bedrock (Nova Lite; Kimi K2.5 for interview questions) and Voyage are called only from the backend.

- **Backend (Render):** Dashboard → New → Blueprint → this repo; `render.yaml` defines the service. Fill in the secrets it marks `sync: false`: `DATABASE_URL` (Supabase session pooler string above), `SUPABASE_URL`, `ALLOWED_ORIGINS` (the Vercel URL), `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` (see the IAM policy below), `VOYAGE_API_KEY`. The container runs `alembic upgrade head` before starting uvicorn (`backend/docker/start.sh`). Deploys follow `main` once CI passes. The free plan sleeps after 15 idle minutes, so the first request after that takes up to a minute.
- **AWS IAM:** give Render its own IAM user, allowed only `bedrock:InvokeModel` on the models `render.yaml` names (`MODEL_MAIN`/`MODEL_JUDGE`, `MODEL_INTERVIEW`). Nova Lite goes through the `us.` cross-region inference profile, which needs the profile and the model in every US region it routes to; Kimi K2.5 is a plain model ID in us-east-1. A model missing from the policy fails with "The server can't access the AI model" (`LLMAccessError`, `AccessDeniedException` in the Render logs), so update the policy whenever a `MODEL_*` value changes:

  ```json
  {
    "Version": "2012-10-17",
    "Statement": [{
      "Effect": "Allow",
      "Action": "bedrock:InvokeModel",
      "Resource": [
        "arn:aws:bedrock:us-east-1:<account id>:inference-profile/us.amazon.nova-lite-v1:0",
        "arn:aws:bedrock:*::foundation-model/amazon.nova-lite-v1:0",
        "arn:aws:bedrock:us-east-1::foundation-model/moonshotai.kimi-k2.5"
      ]
    }]
  }
  ```
- **Frontend (Vercel):** import the repo with Root Directory `frontend`; set `NEXT_PUBLIC_API_URL` (the Render URL), `NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY`. In Supabase → Auth → URL Configuration, set the Site URL to the Vercel URL.
- **Auth:** the API verifies Supabase access tokens against the project's JWKS (`backend/app/auth.py`); with `SUPABASE_URL` empty it uses a fixed dev user, and only with `ENV=local`.
- **Self-serve sign-up** (email + password, Google): configure Supabase as in [`docs/auth-email-templates.md`](docs/auth-email-templates.md):
  - a custom SMTP provider (the built-in one only emails project members),
  - the email templates pointing at `/auth/confirm`,
  - confirm email on and anonymous sign-ins off,
  - the redirect allowlist,
  - Google OAuth,
  - Turnstile CAPTCHA (site key → `NEXT_PUBLIC_TURNSTILE_SITE_KEY` on Vercel).

  On Render, set `SUPABASE_SECRET_KEY` (for account deletion) and `TRUSTED_USER_IDS` (your and the demo user's UUIDs, exempt from the new-account limits).
- **Demo user:** create it in Supabase → Auth → Users, then load the made-up persona, two jobs and one analysis into it (wipes that user's data first): `make seed-demo u=<user uuid> a=--yes`, with the production `DATABASE_URL`, `VOYAGE_API_KEY`, `MODEL_MAIN` and AWS credentials in the environment.
- **Smoke test** after each deploy (real LLM calls, < $0.001): `make smoke`, with `SMOKE_API_URL`, `SMOKE_ORIGIN`, `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY`, `SMOKE_EMAIL`, `SMOKE_PASSWORD` set (see `backend/scripts/smoke.py`). On a free Voyage key (~3 requests/min), wait a minute after seeding.

To build and run the image locally: `docker build -t careerpilot-api backend`, then `docker run --rm --network host --env-file backend/.env -e PORT=8000 careerpilot-api`.

## Single tests and CI

To run a single test, from `backend/`:

```bash
uv run pytest tests/unit/test_health.py::test_health_returns_ok
```

CI (`.github/workflows/ci.yml`) runs lint and tests (against a pgvector Postgres service container) on pushes to `main` and on pull requests, a frontend job (generated types current, lint, typecheck, build), a build of the backend Docker image, plus a separate gitleaks secret scan.
