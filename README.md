# CareerPilot

An AI job-search workspace that matches every requirement in a job description to cited
evidence from your own résumé and notes, flags what it can't support, and coaches you for the
interview.

![CareerPilot: a fit analysis with cited evidence, a cover letter with a flagged claim, and the weakness dashboard](docs/img/demo.gif)

**Live:** https://career-pilot-indol-omega.vercel.app. Sign-up is free, and usage is capped
per day. The API runs on Render's free plan, so the first request after a quiet period can
take up to a minute.

**Stack:** FastAPI · Postgres + pgvector + full-text search (Supabase) · Amazon Bedrock
(Nova Lite, GLM 4.7, Kimi K2.5) · Voyage embeddings · Next.js 16 · Vercel / Render.

## Features

**Cited fit analysis.** Upload a résumé and notes (PDF, DOCX, Markdown) and paste a job
description. The app extracts the requirements (must-have or nice-to-have) and rates each
one strong, partial or none. Every rating cites the excerpts it rests on, and gaps get their
own list. The score is a formula over the ratings, not a model's guess.

![Fit analysis: score, level counts and a requirement expanded to show its cited excerpts](docs/img/fit-analysis.png)

**Grounded cover letter and résumé suggestions.** Each sentence is a claim with evidence
ids. A second model checks every claim against its cited excerpts, and claims it can't
support are flagged in the letter, not dropped silently.

![Cover letter with a claim the verifier couldn't support selected](docs/img/cover-letter.png)

**Mock interview with a tool-calling coach.** Questions target the job's requirements,
gaps first. The coach scores each answer on structure, relevance, specificity and evidence
(1–5), tags weaknesses from a fixed list of 10, and looks up your experience, the
requirement and your weakness history with tools before it does.

![Coach feedback: four score bars, weakness tags and an improved answer outline](docs/img/interview-feedback.png)

**Progress and tracker.** Weakness counts and score trends across sessions, and a job board
with statuses (saved → applied → interviewing → offer/rejected) and the latest fit score.

| Weakness dashboard | Job tracker |
|---|---|
| ![Weakness tag counts and rubric averages](docs/img/weaknesses.png) | ![Jobs on a status board](docs/img/tracker-board.png) |

There's also an account page with today's usage against your cap, password change, and
account deletion that removes all your data.

## Architecture

```mermaid
flowchart LR
  web["Next.js on Vercel"] -- "Supabase JWT" --> api["FastAPI on Render"]
  web -- "sign-in (CAPTCHA)" --> auth["Supabase Auth"]
  api --> pg[("Supabase Postgres<br/>pgvector + full-text")]
  api --> voyage["Voyage embeddings"]
  api --> bedrock["Amazon Bedrock<br/>one model per route"]
  api --> calls[("llm_calls<br/>cost, latency, caps")]
```

The browser talks only to the API and Supabase Auth; all keys stay on the server. The API
checks the token against Supabase's JWKS and filters every query by user. Documents are
parsed, chunked and embedded on upload. A fit analysis is a fixed pipeline (requirements →
hybrid retrieval → one batched match call → citation validator → score). Only the interview
coach calls tools, in a loop capped at 6 turns. Every model call goes through one wrapper
(`backend/app/llm/`) that checks spend caps, validates the output with Pydantic and logs a
row to `llm_calls`. More in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## How RAG works here

1. **Chunking:** one chunk per résumé bullet, with its role and company prepended; notes are
   split by heading into 200–500-token chunks (50-token overlap, at most 600). Re-uploading
   the same file is deduplicated by content hash.
2. **Retrieval, per requirement:** top 20 by pgvector (HNSW, Voyage 1024-dim) and top 20 by
   Postgres full-text search, merged with reciprocal rank fusion (k = 60) → top 5. If the
   query can't be embedded, the search falls back to keyword-only and the result says so.
3. **Matching:** the retrieved excerpts go into one prompt as `[C<id>]` blocks (cached as a
   prefix), and the model returns a level, a rationale and `evidence_chunk_ids` per
   requirement.
4. **Validation in code:** a citation counts only if that chunk was shown to the model.
   Invalid ones are dropped and flagged, `strong`/`partial` without a valid citation becomes
   `none`, and a skipped requirement is retried once, then marked `not_assessed`.
5. **Score:** `round(100 × Σ weight × points / Σ weight)` with must = 2, nice = 1 and strong
   1, partial 0.5, none 0.

## Evaluation

Measured on frozen eval data v1: 1 made-up profile, 15 job descriptions (10 real anonymized
postings), 121 hand-labeled requirement pairs, 30 blind claim labels, 10 labeled interview
answers. Targets were set before the runs, and **most were missed**:

| Area | Metric | Measured | Target | Met? |
|---|---|---|---|---|
| Retrieval | hybrid recall@5 | 0.70 (vector 0.75, keyword 0.56) | ≥ 0.80 and ≥ both single modes | no |
| Extraction | F1 (P / R) | 0.85 (0.77 / 0.95) | ≥ 0.90 | no |
| Fit | macro-F1 / gap recall | 0.76 / 0.79 | ≥ 0.80 / ≥ 0.85 | no |
| Fit | same level in every run (9 runs) / mean score range | 0.86 / 6.3 points | ≥ 0.95 / ≤ 5 | no |
| Claim verifier (GLM 4.7, production) | binary agreement / κ / false pass | 0.81 / 0.63 / 0.19 | ≥ 0.85 / ≥ 0.6 / ≤ 0.10 | κ only |
| Grounding | unsupported claims shown as supported, after the verifier | 0.40 (0.64 before) | ≤ 0.05 | no |
| Coach | strong answer scored above weak (pairwise) | 1.00 | ≥ 0.9 | yes |

**RAG vs no RAG:** hybrid retrieval was kept over a full-context baseline (the whole
profile in the prompt) by a rule set beforehand: macro-F1 0.76 vs 0.73 with 41% fewer prompt
tokens. The baseline does better on gap recall (0.85 vs 0.79) and citation precision (0.57 vs
0.38). Full results, ablations, failure modes and caveats are in
[`docs/EVALUATION.md`](docs/EVALUATION.md).

## Design decisions and trade-offs

1. **A fixed pipeline for fit analysis, tool calling only in the coach:** testable, cheap
   and reproducible where the steps never change; tools only where choosing what to look up
   is the task.
2. **Citations are schema fields checked in code**, not a provider feature, so they work with
   any model and can't point at excerpts the model never saw.
3. **Hybrid retrieval in one Postgres:** exact terms ("Kubernetes") from full-text search,
   paraphrases from vectors, and no separate vector database for about 1k chunks.
4. **Scores computed in code:** a weighted formula is explainable, and LLM numbers drift.
5. **Claim-level grounding:** generated text is split into claims, a separate model checks
   each, and unsupported ones are flagged rather than shown as fact.
6. **An honest baseline:** the full-context run is part of every fit eval, and the results
   above say where it wins.

The short decision records, with the data behind them, are at the top of
[`docs/DECISIONS.md`](docs/DECISIONS.md).

## Run locally

Needs Python 3.12 + [uv](https://docs.astral.sh/uv/), Node 24 + [pnpm](https://pnpm.io/),
Docker and `make`.

```bash
make install                        # backend dependencies + pre-commit hooks
cp .env.example backend/.env        # optional: the API starts without any keys
make db && make migrate             # Postgres 17 + pgvector on :5432, then the schema
make dev                            # API on :8000 (curl localhost:8000/health)
cd frontend && pnpm install && cp .env.example .env.local && cd .. && make web   # web app on :3000
```

Without keys, uploads and keyword search work. Embeddings need `VOYAGE_API_KEY`, and the LLM
features need AWS credentials with Bedrock access plus the `MODEL_*` settings (see
`backend/app/config.py` and `.env.example`). With `SUPABASE_URL` empty the API serves a fixed
local user (only under `ENV=local`); with it set, the frontend signs in with real Supabase
users.

### Tests and evals

```bash
make check        # ruff + pytest, same as CI (integration tests need `make db`)
make web-check    # frontend lint, typecheck and build
make eval a="--fake"   # every eval, offline with fake models; drop --fake for real runs (needs keys)
```

CI tests replay recorded model and embedding responses, so they're deterministic. The evals
call real models and are run by hand; see [`evals/README.md`](evals/README.md). After changing
an API route or schema, run `make api-types` (CI checks the generated types are current).
Deploying your own copy is described in [`docs/DEPLOY.md`](docs/DEPLOY.md).

## Cost and limitations

- **Cost per action** (Bedrock list prices, from `llm_calls`): a job's extraction and fit
  analysis ≈ $0.0004; a cover letter with its check ≈ $0.002; five interview questions ≈
  $0.003; one answer evaluation ≈ $0.005. Production caps: $1/day overall, $0.50/day for all
  public accounts together, $0.25/day per user ($0.10 in an account's first week), plus
  per-user rate limits.
- **The verifier is a help, not a guarantee:** it passes about 1 in 5 claims a human would
  flag, and the UI says so under every generated document.
- **Fit scores move by a few points on re-run** (mean range 6 points across 9 runs);
  re-analyzing keeps every run side by side.
- **The evals are small:** one made-up profile, 15 job descriptions, labels by one person, and
  the fixes were tuned on the same data. Treat differences under ~0.05 as noise.
- **PDF parsing** handles plain single-column résumés. Columns and tables can come out out of
  order, so DOCX or Markdown work best.
- **Free hosting:** cold starts of up to a minute, one API instance, and in-memory rate limits
  that reset on deploy.
- English job descriptions and documents only. Built and evaluated by one developer.
