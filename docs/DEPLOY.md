# Deploy and operations

How the production setup is built: Vercel (frontend) → Render (API) → Supabase (Postgres, Auth). For how the pieces fit together, see [`ARCHITECTURE.md`](ARCHITECTURE.md).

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

Vercel (frontend) → Render (FastAPI Docker image, free plan, Singapore) → Supabase (Postgres + pgvector, Auth; Mumbai). Bedrock (Nova Lite; GLM 4.7 as the claim verifier; Kimi K2.5 for interview questions and the coach) and Voyage are called only from the backend.

- **Backend (Render):** Dashboard → New → Blueprint → this repo; `render.yaml` defines the service. Fill in the secrets it marks `sync: false`: `DATABASE_URL` (Supabase session pooler string above), `SUPABASE_URL`, `ALLOWED_ORIGINS` (the Vercel URL), `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` (see the IAM policy below), `VOYAGE_API_KEY`. The container runs `alembic upgrade head` before starting uvicorn (`backend/docker/start.sh`). Deploys follow `main` once CI passes. The free plan sleeps after 15 idle minutes, so the first request after that takes up to a minute.
- **AWS IAM:** give Render its own IAM user, allowed only `bedrock:InvokeModel` on the models `render.yaml` names (`MODEL_MAIN`, `MODEL_JUDGE`, `MODEL_INTERVIEW`, `MODEL_COACH`). Nova Lite goes through the `us.` cross-region inference profile, which needs the profile and the model in every US region it routes to; Kimi K2.5 and GLM 4.7 are plain model IDs in us-east-1. A model missing from the policy fails with "The server can't access the AI model" (`LLMAccessError`, `AccessDeniedException` in the Render logs), so update the policy whenever a `MODEL_*` value changes:

  ```json
  {
    "Version": "2012-10-17",
    "Statement": [{
      "Effect": "Allow",
      "Action": "bedrock:InvokeModel",
      "Resource": [
        "arn:aws:bedrock:us-east-1:<account id>:inference-profile/us.amazon.nova-lite-v1:0",
        "arn:aws:bedrock:*::foundation-model/amazon.nova-lite-v1:0",
        "arn:aws:bedrock:us-east-1::foundation-model/moonshotai.kimi-k2.5",
        "arn:aws:bedrock:us-east-1::foundation-model/zai.glm-4.7"
      ]
    }]
  }
  ```
- **Frontend (Vercel):** import the repo with Root Directory `frontend`; set `NEXT_PUBLIC_API_URL` (the Render URL), `NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY`. In Supabase → Auth → URL Configuration, set the Site URL to the Vercel URL.
- **Auth:** the API verifies Supabase access tokens against the project's JWKS (`backend/app/auth.py`); with `SUPABASE_URL` empty it uses a fixed dev user, and only with `ENV=local`.
- **Self-serve sign-up** (email + password, Google): configure Supabase as in [`auth-email-templates.md`](auth-email-templates.md):
  - a custom SMTP provider (the built-in one only emails project members),
  - the email templates pointing at `/auth/confirm`,
  - confirm email on and anonymous sign-ins off,
  - the redirect allowlist,
  - Google OAuth,
  - Turnstile CAPTCHA (site key → `NEXT_PUBLIC_TURNSTILE_SITE_KEY` on Vercel).

  On Render, set `SUPABASE_SECRET_KEY` (for account deletion) and `TRUSTED_USER_IDS` (your and the demo user's UUIDs, exempt from the new-account limits).
- **Demo user:** create it in Supabase → Auth → Users, then load the made-up persona, two jobs, one analysis and two evaluated interview sessions into it (wipes that user's data first; about $0.02 and a minute): `make seed-demo u=<user uuid> a=--yes`, with the production `DATABASE_URL`, `VOYAGE_API_KEY`, the `MODEL_*` settings and AWS credentials in the environment. Without `a=--yes` it's a dry run.
- **Smoke test** after each deploy (real LLM calls, about $0.01): `make smoke`, with `SMOKE_API_URL`, `SMOKE_ORIGIN`, `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY`, `SMOKE_EMAIL`, `SMOKE_PASSWORD` set (see `backend/scripts/smoke.py`). It runs health → CORS → auth → upload → job → analysis → cover letter → interview answer + evaluation → `/weaknesses` → `/me`, then cleans up. With Turnstile on, password sign-in needs a CAPTCHA token, so set `SUPABASE_SECRET_KEY` instead of `SMOKE_PASSWORD`: the script then signs in by an admin magic link.

To build and run the image locally: `docker build -t careerpilot-api backend`, then `docker run --rm --network host --env-file backend/.env -e PORT=8000 careerpilot-api`.


## Keep-alive and monitoring

- `.github/workflows/keepalive.yml` pings `GET /health/db` daily so the free Supabase project doesn't pause (GitHub disables scheduled workflows after 60 days without repository activity).
- Sentry is on only with `SENTRY_DSN`, and gets 5xx errors without request bodies, query strings or SQL parameters. Every response carries `X-Request-ID`, and error messages in the UI quote it.
- Spend: every model call is a row in `llm_calls`. The caps in `render.yaml` are checked against it before each call.
