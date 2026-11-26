# Architecture

How CareerPilot is put together: the deployed system, the layers of the backend, the data
model, and the guardrails around the LLM calls. The reasons behind the main choices are in
[`DECISIONS.md`](DECISIONS.md) (five short ADRs at the top), and the measured results are in
[`EVALUATION.md`](EVALUATION.md).

## System

```mermaid
flowchart LR
  user([Browser]) --> web["Next.js on Vercel<br/>UI only, no LLM keys"]
  web -- "sign-in, sign-up<br/>(Turnstile CAPTCHA)" --> auth["Supabase Auth"]
  web -- "HTTPS + Supabase JWT" --> api["FastAPI on Render<br/>Docker, Singapore"]
  api -- "verify JWT (JWKS)" --> auth
  api --> pg[("Supabase Postgres, Mumbai<br/>pgvector HNSW + full-text GIN")]
  api -- "embeddings" --> voyage["Voyage AI"]
  api -- "Converse API" --> bedrock["Amazon Bedrock, us-east-1"]
  api -- "5xx only, no user text" --> sentry["Sentry"]

  subgraph bedrock_models ["Model per route"]
    nova["Nova Lite: extraction, fit match, cover letter / résumé writer"]
    glm["GLM 4.7: claim verifier"]
    kimi["Kimi K2.5: interview questions, answer coach"]
  end
  bedrock --- bedrock_models
```

- The browser only talks to the API and to Supabase Auth. All keys (AWS, Voyage, the
  Supabase secret key) live on Render.
- Every request carries a Supabase access token. `app/auth.py` checks it against the
  project's JWKS (ES256/RS256, `aud`, `iss`, `exp`). Every query is filtered by the user id
  from the token.
- Render's free plan sleeps after 15 idle minutes. The frontend retries transient errors for
  about 50 s, so a cold start shows a delay rather than an error. A daily GitHub Actions
  ping to `/health/db` keeps the free Supabase project from pausing.
- There's no queue. Every route, the slowest being a cover letter at about 9 s at p50, is a
  synchronous request with client-side progress stages.

## One fit analysis

```mermaid
sequenceDiagram
  participant UI as Job page
  participant API as POST /jobs/{id}/analyze
  participant R as retrieval.search_many
  participant DB as Postgres
  participant V as Voyage
  participant L as LLM.parse (Nova Lite)

  UI->>API: analyze
  API->>DB: requirements of the job (extracted when it was created)
  API->>R: one query per requirement
  R->>V: embed all requirement queries in one batch
  R->>DB: top 20 vector + top 20 full-text per query
  R-->>API: RRF (k = 60) → top 5 chunks each
  API->>L: evidence block [C12]… (cached prefix) + requirements R1…Rn with search hints
  L-->>API: FitMatchOutput (level, rationale, evidence_chunk_ids)
  API->>API: validate_matches (citations ⊆ shown chunks, uncited strong → none, flags)
  opt requirements skipped
    API->>L: one retry listing only the skipped ones
  end
  API->>API: score = round(100 × Σ w·p / Σ w)
  API->>DB: fit_analyses + requirement_matches (one transaction)
  API-->>UI: 201 analysis
```

If the query embedding fails, search falls back to keyword-only and the analysis is marked
`degraded`. If the LLM call fails, nothing is stored.

## Backend layers (`backend/app/`)

| Layer | What it does |
|---|---|
| `api/` | FastAPI routes: documents, search, jobs, fit, generation, interviews, weaknesses, account, health. Maps typed LLM errors to HTTP codes (`llm_errors.py`). |
| `ingestion/` | Parse (PDF, DOCX, Markdown) → normalize → chunk (one chunk per résumé bullet with its role header; notes split by heading, 200–500 tokens, max 600) → content-hash dedup → embed. |
| `embeddings/` | Voyage client over `httpx`: batches of 64, retries on 429/5xx. |
| `retrieval/` | Vector, keyword and hybrid (RRF) search, always scoped to one user. |
| `pipelines/` | `extraction` (JD → requirements), `fit_analysis`, `generation` (writer + verifier), `interview` (question selection and generation), `citations` (shared validator). |
| `coach/` | The interview coach: weakness taxonomy (10 fixed tags), the 3 read-only tools, answer evaluation, dashboard aggregates. |
| `llm/` | The only way to reach a model. `LLM.parse(schema, …)` for structured output and `LLM.run_tools(schema, tools=…)` for the coach's bounded loop. Both check the cost caps, retry, handle refusals and truncation, validate with Pydantic (one retry with the error messages) and write one `llm_calls` row per attempt. Versioned prompts in `llm/prompts/`, prices in `pricing.py`, Converse in `bedrock_converse.py`. |
| `models/`, `schemas/` | SQLAlchemy 2 tables, and Pydantic v2 models used for both the API and the LLM output schemas. |

Cross-cutting pieces: `ratelimit.py` (per-user moving windows), `bodylimit.py` (body size
limits in ASGI), `observability.py` (request ids, JSON logs, scrubbed Sentry),
`accounts.py` (registration and account deletion).

## Data model

Migrations `0001`–`0006` in `backend/migrations/versions/`. Every table except
`llm_calls` belongs to one user.

| Table | Holds |
|---|---|
| `documents` → `chunks` | Uploaded files (content hash) and their chunks: section, text, token count, `embedding vector(1024)`, generated `tsv tsvector`. |
| `jobs` → `requirements` | Pasted JDs with a tracker status, and the extracted requirements (`must`/`nice`, category, order). |
| `fit_analyses` → `requirement_matches` | Each run: score, model, prompt version, cost, `degraded`. Per requirement: level, rationale, `evidence_chunk_ids`, validator flags. |
| `generated_docs` | Cover letters and résumé suggestions: claims with evidence ids and verdicts (JSONB), writer and verifier models and their cost. |
| `interview_sessions` → `interview_turns` | Questions tied to requirements, answers, and the coach's evaluation (4 rubric scores, weakness tags, feedback, the tool steps it took). |
| `app_users` | Only the user id and when the account first used the API, for the new-account limits. |
| `llm_calls` | One row per model call attempt: route, model, tokens, cache reads, cost, latency, status, prompt version. No prompt or résumé text. |

Chunk ids in `evidence_chunk_ids` deliberately have no foreign key. When a document is
deleted, old analyses keep their levels and scores, and readers flag the missing evidence
as `source_removed`.

## Guardrails

- **Citations:** a cited id counts only if that chunk was shown to the model. Invalid ids
  are dropped and flagged, and `strong`/`partial` without a valid citation becomes `none`.
- **Claims:** a second model checks every generated claim against its own cited excerpts.
  Unsupported claims are shown flagged, never removed silently.
- **Scores:** computed in code from the levels, never by the model.
- **Prompt injection:** JD, résumé and answer text goes into tagged data blocks, and every
  reserved tag inside it is escaped (`prompts/common.escape_data`). Tools are read-only and
  never reach the web.
- **Spend:** caps are checked against `llm_calls` before every call: global ($1/day) → the
  public pool for untrusted accounts ($0.50) → per user ($0.25, or $0.10 in an account's
  first week).
- **Abuse:** per-user rate limits (LLM routes 10/min and 60/h, uploads 20/h, search 60/min),
  size limits (1 MB JSON, 100k characters and 300 chunks per document, 20 documents, 200
  jobs), sign-up behind Turnstile and email confirmation, and at most 25 new accounts per day.
- **Privacy:** Sentry gets no request bodies, query strings or SQL parameters. Deleting an
  account removes every user-owned row and the Supabase auth user, keeping only anonymized
  cost rows.

## Deliberately left out

LangChain/LlamaIndex, multi-agent orchestration, a separate vector database, fine-tuning,
background workers and microservices. At this size (one Postgres, about 1k chunks per user,
synchronous requests under ~10 s at p50) each would add a moving part without a measured gain.
