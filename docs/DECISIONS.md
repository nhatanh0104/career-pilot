# Decisions

Five short architecture decision records first, then the dated log they summarize: every
choice that shaped the system, with the data behind it, newest first.

## Architecture decisions (summary)

### ADR 1 · Fit analysis is a fixed pipeline; tool calling only in the interview coach

- **Context:** a fit analysis always needs the same steps, and it has to be testable,
  cheap and reproducible. Answer evaluation is different: what to look up depends on the
  answer.
- **Decision:** fit analysis runs extract → per-requirement hybrid retrieval → one batched
  match call → citation validator → score formula → persist, as one synchronous request.
  Only the coach gets tools (`search_experience`, `get_requirement`, `get_weakness_history`),
  in a loop capped at 6 turns whose last turn can only submit the result.
- **Consequences:** an analysis is one match call (plus one retry if it skipped
  requirements). Together with extraction, a job costs about $0.0004 and 5.5 s at p50, and
  every step has unit tests with recorded responses. The
  coach costs 2.4× its no-tools baseline and buys better tags (precision 0.91 vs 0.80).
- **Evidence:** [synchronous request](#2026-10-30--fit-analysis-stays-a-synchronous-request-no-sse-no-status-column),
  [the coach loop](#2026-11-04--answer-evaluation-a-bounded-tool-loop-the-coach-on-kimi-k25-model_coach).

### ADR 2 · Citations are schema fields checked in code; scores are computed in code

- **Context:** providers' citation features don't combine with structured output, most
  models don't have one, and LLM-generated numbers drift.
- **Decision:** retrieved chunks are labeled `[C<id>]` and output schemas carry
  `evidence_chunk_ids`. Code keeps a citation only if the chunk was shown to the model,
  downgrades `strong`/`partial` without a valid citation to `none`, and flags every change.
  The overall score is `round(100 × Σ w·p / Σ w)` (must = 2, nice = 1; strong 1, partial
  0.5, none 0), never an LLM number.
- **Consequences:** 100% of cited ids are valid by construction. Whether the excerpt really
  supports the match is a separate, weaker property (citation precision vs gold 0.38).
  Deleted documents leave `source_removed` flags instead of broken links.
- **Evidence:** [match call](#2026-10-28--match-call-keep-nova-lite-re-test-vs-nova-2-lite),
  [`docs/EVALUATION.md`](EVALUATION.md).

### ADR 3 · Hybrid retrieval in one Postgres, kept over full context by a rule set beforehand

- **Context:** résumés are full of exact terms that keyword search catches, and vector
  search catches paraphrases. A 24-chunk profile also fits in the prompt whole, so RAG had to
  earn its place against a no-RAG baseline.
- **Decision:** top 20 pgvector (HNSW) + top 20 Postgres full-text (GIN) → RRF (k = 60) →
  top 5, all in Supabase Postgres, with no separate vector DB. Before the D17 runs the rule
  was: keep RAG if its macro-F1 is within 0.05 of full context. It was 0.76 vs 0.73, with
  41% fewer prompt tokens, so RAG stays. The reranker was cut.
- **Consequences:** the full-context baseline wins on gap recall (0.85 vs 0.79) and citation
  precision (0.57 vs 0.38), and vector-only retrieves better than hybrid (recall@5 0.75 vs
  0.70). RAG's cost advantage only shows on bigger profiles than the eval data has.
- **Evidence:** [D17 evals](#2026-11-17--d17-evals-keep-hybrid-rag-and-the-current-promptsmodels-no-vote-no-reranker).

### ADR 4 · Claim-level generation with a separate verifier; one model per route, picked by evals

- **Context:** a cover letter that states made-up experience as fact is worse than none.
  Promotional AWS credits meant the model couldn't be decided up front.
- **Decision:** cover letters and résumé suggestions are `claims[]` with evidence ids, and a
  second call on a different model checks each claim against only its own cited excerpts.
  Unsupported claims are kept and flagged in the UI, never dropped silently. Each route has
  its own model setting, chosen from eval data by rules written before the runs: Nova Lite
  for extraction, fit and writing, GLM 4.7 as the verifier (from 21 judges), and Kimi K2.5
  for interview questions and the coach.
- **Consequences:** the verifier still passes about 1 in 5 claims a human would flag (false
  pass 0.19, target 0.10), so a line under every generated document says the check isn't a
  guarantee. All model access goes through `app/llm/`, so a model change is a settings
  change plus a pricing entry.
- **Evidence:** [application assistant](#2026-11-02--application-assistant-claims--a-separate-verifier-fresh-retrieval-fail-together),
  [GLM 4.7](#2026-11-25--claim-verifier-moves-to-glm-47-model_judgezaiglm-47),
  [Kimi K2.5](#2026-11-03--interview-questions-run-on-kimi-k25-model_interview),
  [Nova Lite](#2026-10-27--llm-amazon-nova-lite-on-bedrock-converse-api).

### ADR 5 · Spend and abuse control live in the app

- **Context:** AWS has no hard spend stop, the backend runs on one free instance, and since
  D19 anyone can sign up.
- **Decision:** every LLM call writes an `llm_calls` row, and before each call the app checks
  caps against that table: global → the public pool (everyone outside `TRUSTED_USER_IDS`) →
  per user, with a lower cap in an account's first week. There are also per-user rate limits
  on LLM, upload and search routes, size limits on bodies, documents and job counts, and
  sign-up behind Turnstile CAPTCHA, email confirmation and a daily new-account limit. JD and
  résumé text always goes into escaped data tags.
- **Consequences:** a stranger can use up the public pool but never the owner's or the demo
  account's budget. The rate limiter is in memory, so it resets on restart and doesn't
  scale past one instance, which is fine on one free instance.
- **Evidence:** [hardening](#2026-11-25--hardening-per-user-limits-in-the-app-untrusted-text-escaped-everywhere-sentry-without-user-text),
  [self-serve accounts](#2026-11-26--self-serve-accounts-open-sign-up-behind-a-captcha-account-age-caps-and-a-public-budget-pool).

---

# Dated log

## 2026-11-27 · Voyage: API requests give up after ~30 s and degrade

On 2026-11-26 from 14:43 to 14:52 UTC, Voyage calls from production connected but got no
response (`ReadTimeout` on every try; no 429s or 5xx), then recovered without any change.
With 30 s per try and 4 retries, an analysis waited 2.5 min before falling back to
keyword-only, and an upload ran long enough for the client to drop the connection.

- **Decision:** requests through the API (`get_embedder`) use `VOYAGE_REQUEST_TIMEOUT_S` = 10
  and `VOYAGE_REQUEST_MAX_RETRIES` = 2, about 32 s worst case; a 1-token query normally takes
  ~0.2 s and a 64-chunk batch a second or two. Scripts, evals and `make embed` keep 30 s × 4.
- **Unchanged:** a failed query embedding still degrades to keyword-only with the warning in
  the UI, and unembedded upload chunks still get a Retry button.

## 2026-11-26 · Self-serve accounts: open sign-up behind a CAPTCHA, account-age caps and a public budget pool

Until now accounts were created in the Supabase dashboard. D19 opens sign-up (email +
password with confirmation, and Google) for real users. The API already verified real
Supabase tokens, so the work is the sign-up flows, account deletion, and the limits that
keep an open sign-up from becoming an open bill.

- **Gate: CAPTCHA + caps, not a waitlist or invite codes.** Cloudflare Turnstile through
  Supabase's own CAPTCHA protection (sign-in, sign-up, password reset, resend). Email
  confirmation is required. Supabase's built-in auth rate limits stay on.
- **`app_users` (migration 0006):** one row per account, written on its first authenticated
  request (`app/accounts.ensure_registered`, cached per process). It holds only the user id
  and `created_at`: no email, since identity stays in Supabase. Existing users are
  backfilled from their first row, so the owner and the demo account don't start as new.
- **Limits, all read from tables (they survive restarts):**
  - `MAX_NEW_USERS_PER_DAY` (25): accounts registered per rolling 24 h. Over it → 403
    "paused", and no row is written, so the account works on a later day. Concurrent first
    requests can overshoot slightly; the count isn't locked.
  - New accounts (younger than `NEW_USER_DAYS`, 7) get `NEW_USER_DAILY_COST_CAP_USD`
    ($0.10) instead of $0.25.
  - `PUBLIC_DAILY_COST_CAP_USD` ($0.50 in production, under the $1 global cap): the
    combined spend of every user outside `TRUSTED_USER_IDS`. Strangers can use up this pool
    but never the owner's or the demo account's budget.
  - Users without an `app_users` row (scripts, tests) are never "new".
- **Account deletion (`DELETE /me`):** deletes every table with a `user_id` (found through
  `Base.metadata`, so new tables are covered; a test checks that nothing is left) and sets
  `llm_calls.user_id` to NULL to keep the cost history. It then deletes the auth user through
  the Supabase Admin API with `SUPABASE_SECRET_KEY`, before the commit, so a failure rolls
  everything back (502). The user's access token keeps verifying until it expires (≤ 1 h);
  the frontend signs out at once, and anything sent with the old token registers a fresh,
  empty account.
- **Frontend:** `/signup`, `/forgot-password`, `/reset-password`, `/account`, `/privacy`.
  Email links go to the `/auth/confirm` route (token hash, `docs/auth-email-templates.md`) and
  Google to `/auth/callback` (PKCE), both with a same-site `next`. Errors are mapped from
  Supabase's error codes. The sign-up page answers the same whether or not the address
  exists.
- **Not done:** leaked-password checks (Supabase Pro only), MFA, and email change in the UI.
- **Smoke test under CAPTCHA:** password sign-in then needs a Turnstile token, so with
  `SUPABASE_SECRET_KEY` set, `scripts/smoke.py` mints a magic link (admin `generate_link`)
  and verifies its token hash (`/auth/v1/verify`), which isn't CAPTCHA-protected. Confirmed
  on production on 2026-11-26.
- **Email:** Gmail SMTP with an app password from a dedicated account, since there's no
  domain for Amazon SES. Switching to SES later is a settings change only.

## 2026-11-25 · Claim verifier moves to GLM 4.7 (`MODEL_JUDGE=zai.glm-4.7`)

Closes the open D17 decision. 21 judges compared on the 30 frozen claims, with
`verify_claims.v1` and 3 runs each, by a rule written before the runs (`evals/README.md`,
"D18 judge model comparison"). The field includes Chinese-vendor models (DeepSeek, Qwen3,
MiniMax, GLM, Kimi), which now accept a forced toolChoice on Bedrock. DeepSeek R1 and
Magistral run through a new `json_text` output mode (`app/llm/models.py`).

- **Result:** GLM 4.7 has false pass 0.19 (Nova Lite 0.38), binary κ 0.63 (0.50) and binary
  agreement 0.81 (0.74), with no failures. Each letter costs $0.0022 (writer + verifier;
  was $0.0004), and the verifier adds about 2.5 s at p50 (letter p95 12.3 s vs 8.3 s).
- **Targets still missed:** false pass ≤ 0.10 and agreement ≥ 0.85. So the UI line stays:
  the checker misses some unsupported claims.
- **Not picked, and why:**
  - MiniMax M2.1 and GLM 5 had a lower false pass (0.15 / 0.17), but on real letters their
    verifier p95 is 13.7 s / 10.4–13.9 s, over the 10 s limit. Only the grounding eval's
    short calls met it. Using the real-letter latency is a reading of the rule made after
    seeing the numbers; read literally, the rule picks M2.1.
  - gpt-oss-120b has the best average (false pass 0.10, κ 0.75, agreement 0.88), but its
    run-to-run spread (κ 0.60–0.87) is larger than its gain over Nova Lite.
  - Haiku 4.5 is only mid-table (false pass 0.25), at the highest price among eligible
    judges.
- **Worth re-testing:** gpt-oss-120b with a vote or more runs. It is the cheapest strong
  judge if its variance can be tamed.

## 2026-11-25 · Hardening: per-user limits in the app, untrusted text escaped everywhere, Sentry without user text

**Rate limits are a FastAPI dependency keyed on the user id** (`app/ratelimit.py`, the
`limits` library with in-memory moving windows): LLM routes 10/min and 60/h, uploads and
re-embedding 20/h, search 60/min; 429 with `Retry-After`. slowapi's decorator was not used:
it keys on the client IP (every user behind one NAT shares it) and needs a `request`
argument on every route. In-memory counters reset on a Render restart, which is fine for
burst protection; **the spend limit that must survive restarts is the per-user daily cost
cap** (`USER_DAILY_COST_CAP_USD`, $0.25, about 50 analyses), read from `llm_calls` like the
global cap. Calls without a user (evals, seed) count only against the global cap.

**Size limits:** JSON bodies 1 MB and uploads 5 MB in an ASGI middleware (`app/bodylimit.py`;
`Content-Length` first, then counted bytes, so a chunked body can't bypass it), extracted
text 100k chars and 300 chunks per document (422), 20 documents and 200 jobs per user
(409). It sends the 413 itself instead of raising: FastAPI turns an error while it reads the
body into a 400.

**Prompt injection.** JD, résumé, answer and generated-claim text are untrusted data.
1. Every data block is wrapped in a tag, and `prompts/common.escape_data` escapes **every
   reserved tag** (`RESERVED_TAGS`), not only the block's own. Escaping only the own tag
   let a JD close `<job>` and open a forged `<candidate_evidence>`.
2. The coach's `get_requirement` result (requirement text and fit rationale, both derived
   from the JD) is wrapped the same way.
3. The prompts tell the model to treat tagged blocks as data.
4. Most importantly, nothing the model returns is trusted:
   - citations must be chunks it was shown;
   - `R`/`K` labels must exist;
   - scores are computed in code;
   - tools are read-only.

   A successful injection can make one answer wrong, but it can't reach other users' data,
   forge evidence or change a score formula.

`tests/unit/test_prompt_injection.py` builds every prompt with an attack string in every
user-controlled field and checks that no reserved tag is added.

**Sentry, backend only**, off without `SENTRY_DSN`. sentry-sdk 3 collects request bodies,
query strings, stack-frame locals, SQL parameters and gen-AI inputs/outputs by default, and
all of those can hold résumé or JD text. So `data_collection` turns each one off, and
`before_send` drops what's left. Only 5xx are reported (429 and the other 4xx are expected).
Every response carries `X-Request-ID`, which also appears in the JSON logs (non-local envs),
in the Sentry tags and in the 500 message the UI shows. The request id middleware sits
inside CORS and answers unhandled errors itself, so the browser can read a 500 instead of
reporting a network error.

**Frontend errors:** a shared `ErrorAlert` (heading per status, Retry, countdown on 429,
reference id on 5xx). Queries retry only transient failures (unreachable or 5xx), for about
50 s, to cover a Render cold start; 4xx never retry. Route-level `error.tsx`,
`global-error.tsx`, `not-found.tsx`. A line under generated documents says the checker
misses some unsupported claims.

**eval-smoke** (`.github/workflows/eval-smoke.yml`, manual): 3 cases through extraction, fit
and the cover letter on the production models read from `render.yaml`. Pass = every call
valid, fit accuracy ≥ 0.5, jd05 scores below jd01. It needs a separate least-privilege IAM
user (`EVAL_AWS_*` secrets).

**Fit retries skipped requirements once.** If the match call leaves requirements out, one
follow-up call lists only those, under their original `R` labels and with the same evidence
prefix. The two answers are merged; cost and usage are summed. A failed retry keeps the
first answer, with the rest `not_assessed`.
jd10 × 9 runs (`fit_v3_jd10_retry.json`): one run skipped requirements again and the retry
filled them (score 67 = gold, 2 calls, 9.9 s, $0.0004). The score range is now 56–67 (11
points); D17's 9 runs spread 33–67 (34), because the skipping run scored 33. The rest of the
spread is level flips on r07/r09 (strong ↔ partial), which a retry doesn't address.

**Uncited `no_claim` tied to a requirement is flagged, not downgraded.** The stricter rule
(→ `unsupported`) would catch c11 in the 30 gold claims but wrongly flag c07, an honest
opener the writer linked to r01: net zero on the gold data. So it stays `no_claim` with the
flag `uncited_no_claim` ("not checked" in the UI).

## 2026-11-17 · D17 evals: keep hybrid RAG and the current prompts/models; no vote, no reranker

Data: `docs/EVALUATION.md`, `evals/README.md` (D17 entries). Rules were written down before
the runs ("D17 ablation targets" in `evals/README.md`) and applied as written.

**Kept: hybrid RAG** over the full-context baseline. Fit macro-F1 0.76 vs 0.73 with 41% fewer
prompt tokens. The baseline wins on gap recall (0.85 vs 0.79) and citation precision (0.57 vs
0.38), and on a 24-chunk profile costs the same thanks to caching. Revisit with a real,
larger profile; a cheap experiment is hybrid evidence *without* the "search first" lists,
which drive the over-citation.

**Not adopted: 3-call majority vote** for fit. Same F1, score range 6.3 → 2.5 points, but
agreement 0.94 < 0.95 target and 3× cost. The biggest swing (34 points) came from one run
that skipped 6 of 9 requirements; retrying such runs (D18) is the cheaper fix.

**Rejected: `match_requirements.v4`** (targeted gaps rated `partial`). Macro-F1 +0.02, MAE
7.0 → 5.8, but gap recall fell 0.79 → 0.75; the rule required the targeted metric to improve.
Production stays on v3.

**Judge: stays `verify_claims.v1` on Nova Lite.** v2 was worse on every judge; v3 improved
Haiku 4.5 (false pass 0.19, binary κ 0.67) but lowered Nova Lite's κ (0.52 → 0.42). No
judge meets the targets, so the pricier ones aren't adopted. **(Closed 2026-11-25: GLM 4.7, see above.)** v3 + Haiku 4.5 was the best measured judge (shown-as-fact unsupported claims 0.40 →
0.23) at ~$0.002 more per letter and ~2.3 s more latency; it needs `MODEL_JUDGE` set and
the v3 prompt restored (its changes are listed in `evals/README.md`).

**Extraction stays on Nova Lite.** Nova Micro is within the F1 margin (0.81 vs 0.84) and
half the price, so the D6 rule alone would switch, but its recall drops 0.95 → 0.79 (missed
requirements are invisible to the user), the saving is $0.0001 per job, and extraction
shares `MODEL_MAIN`.

**Cut: reranker (ablation E)**, first on the PLAN §7 cut list; not built or run.

**Found, for D18:** uncited claims the judge calls `no_claim` reach the user unflagged
(`apply_verdicts` only downgrades `supported`/`partial`); fit runs that skip requirements
are scored as gaps instead of retried.

## 2026-11-17 · Eval data v1: real anonymized postings, blind claim labels, a hash freeze

**Decision.** The eval set is frozen as v1 (`evals/common.DATA_VERSION`, `FROZEN_DATA_HASH`;
`evals/tests/test_data.py` fails on any edit until both are bumped). 15 JDs: the 5 synthetic
v0 JDs plus 10 **real postings, anonymized** (public Greenhouse boards, invented company and
product names, URLs/emails/salaries removed, the rest word for word; source URLs only in the
gitignored `evals/data/private/jd_sources.json`), 8 well / 4 stretch / 3 mismatch for
persona_sam. 121 requirement pairs with fit levels and evidence keys. 30 cover-letter claims
sampled from one production-route run (10 per bucket, seed 16, without looking at verdicts)
and labeled blind by a human with two labels: `label` (against the cited excerpts only, the
verifier's own task and definitions) and `in_profile` (against the whole profile). v1 results
go to `evals/results/data_v1/`; top-level results stay as the v0 record.

**Why.**
- Every v0 result carried the caveat that the persona, JDs and labels were written together.
  Real postings bring real phrasing, boilerplate and requirement mixes. Postings with more than
  10 requirements were skipped rather than trimmed, so gold always lists every stated one.
- Two claim labels separate a judge error from a writer error: `label` measures the verifier;
  `in_profile` splits flagged claims into fabricated (not in the profile) and miscited (true,
  wrong or no citation).
- Labels follow the v1 prompt's definitions literally (a stated gap is a claim), so
  disagreement measures the judge, not a definition change; changing the definition is a new
  prompt version.
- Provenance: the jd06–jd15 requirements and fit labels were drafted by Claude from the posting
  text and the whole chunk export, then reviewed and corrected by a human; the claim labels are
  human-only, since they calibrate an LLM judge.
- First result on v1 (`grounding_v1`): the Nova Lite judge misses every target (binary κ 0.47,
  false pass 0.38): it passes partially supported claims as supported. The fix is D17's judge
  ablation, measured on these same 30 claims.

## 2026-11-04 · Weakness dashboard: live SQL aggregates, CSS bars, a daily DB keep-alive

**Decision.** `GET /weaknesses?sessions=N` (N 1–20, default 5) computes everything on read
from `interview_turns` (`app.coach.stats.weakness_dashboard`): counts per tag (all time and
within the last N sessions), sessions with each tag, mean rubric scores, and a trend over the
last N sessions **with at least one evaluated answer**, oldest first. Nothing is stored or
cached. The `/weaknesses` page ("Progress") draws the tag counts as plain CSS bars, without a
chart library. `GET /health/db` runs `SELECT 1`, and a daily GitHub Actions job
(`keepalive.yml`) calls it.

**Why.**
- Aggregating on read keeps the numbers right without extra work: re-answering a question
  clears its evaluation, and deleting a job or session cascades. A materialized table would
  need updating at each of those points. One user has tens of turns, so the queries are
  trivial (`user_id` is indexed).
- Sessions without an evaluated answer are left out of the trend. Otherwise a session that was
  started and abandoned would push real ones out of the window.
- The chart is one ranked bar per tag, split into "recent" and "earlier". Divs can draw that, and
  a library (Recharts etc.) would add bundle size and SSR quirks for one chart. The two blue
  steps were checked for contrast and CVD in both themes with the dataviz palette validator.
  The per-session table doubles as the chart's table view.
- Keep-alive: the free Supabase project pauses after about a week without database activity,
  and `/health` (which Render polls) never touches the database. Once a day is enough, and it
  barely uses the free Render instance's hours. GitHub disables scheduled workflows after
  60 days without repository activity.

**Demo data.** `seed_demo` now adds two jd01 sessions built from the coach eval's labeled
answers (weak, two days ago; then strong), each evaluated by the real coach. The fixed
questions aren't generated, so the canned answers fit them. Requirements are linked by word
overlap with the gold text. The first local run: weak session 2.5/5 with 8 tags, strong 4.9/5
with 1.

## 2026-11-04 · Answer evaluation: a bounded tool loop, the coach on Kimi K2.5 (`MODEL_COACH`)

**Decision.** `POST /interviews/{id}/turns/{turn_id}/evaluate` runs the project's only
tool-calling component: `app.coach.evaluate.evaluate_turn` → `LLM.run_tools` (≤ 6 model
turns, `toolChoice: auto`) with three read-only tools (`search_experience`,
`get_requirement`, `get_weakness_history`) and a reserved `submit_result` tool whose schema
is `AnswerEvaluation` (four 1–5 scores, 0–4 tags from a fixed 10-tag taxonomy, feedback, an
improved-answer outline, `evidence_chunk_ids`). Code validates the result and computes the
overall score (mean of the four, one decimal). The route model is `MODEL_COACH` (empty →
`MODEL_INTERVIEW` → `MODEL_MAIN`), `moonshotai.kimi-k2.5` on Render.

**Loop design.**
- The generic loop lives in `app/llm` and knows nothing about the coach: tools are
  `(name, description, Pydantic args)`, and the pipeline passes an executor. Every attempt is
  one `llm_calls` row, and the cost cap is checked before each one.
- Tool failures go back to the model as `toolResult` `status: "error"`: an unknown tool,
  invalid arguments (the validation summary, never the values), a `ToolError` (e.g. "Unknown
  requirement 'R99': this job has R1-R8.") or an internal error. They never crash the
  request. Each tool runs in a SAVEPOINT under `SET LOCAL statement_timeout = '5s'`.
- An invalid `submit_result` gets an error result and costs an iteration (this replaces
  `parse`'s one schema retry). A text-only turn gets a reminder. On the **last turn only
  `submit_result` is listed, and it is forced**: the probe showed Kimi ignores a forced tool
  choice while other tools are still listed. No valid result after 6 turns →
  `LLMLoopExhausted` → 502, nothing stored.
- No toolSpec `strict`: the Nova models reject the field, and Haiku rejects it with integer
  bounds. Arguments are `extra="forbid"` models validated in code.
- Citations may only name chunks the coach saw: the question's own excerpts plus every tool
  result (the shared `validate_citations`). Tags are deduplicated and kept in taxonomy order,
  and a CHECK constraint on `interview_turns.weakness_tags` allows only the taxonomy.
- Saving a changed answer clears the evaluation, so a stale score never sits next to a new
  answer. Steps are stored (`coach_steps`: tool, args, ok, returned chunk ids, no excerpt
  text) and shown as "How the coach checked".

**Model choice** (`evals/README.md`, coach_v1: 10 labeled answers × 3 runs, 4 models, tools
vs a no-tools baseline). Rule set before the run: best score direction and tag recall within
noise → the cheapest, with p95 ≤ ~20 s.
- Kimi K2.5 and Haiku 4.5 both rank every strong answer above every weak one. Haiku has
  higher tag recall (0.86 vs 0.67), but both models' misses are systematic. Kimi never tags
  `vague_role`/`rambling` on the two answers built for them. Haiku leaves the weakest answer
  with no tags in 3/3 runs.
- Kimi costs $0.0047 per evaluation with p95 6.7 s. Haiku costs $0.0134 with p95 15 s and was
  throttled (22 retries in 30 evaluations).
- Nova 2 Lite never submits on its own (29/30 forced at turn 6). Nova Lite is forced half the
  time and tags strong answers 40% of the time.
- → Kimi. The recall misses are a prompt problem (v2: sharper `vague_role`/`rambling`
  definitions); Haiku is the fallback.

**Baseline, reported honestly.** Kimi with no tools (fit evidence in the prompt) has the same
score direction and recall at 40% of the cost. It also caught the made-up Kubernetes claim,
because the question cited the Docker-only excerpts. What the tools buy is **precision on
`unsupported_claim`**: the baseline raised it falsely 4 times (true Fernway claims it hadn't
been shown), and the loop 0 times, because it searched. Telling a candidate they invented
something is the costliest mistake this feature can make, so the loop stays.

**Revisit if** v2 doesn't close the tag misses (→ Haiku), p95 on Render passes 20 s, or
weakness-history use turns out to matter (the eval always starts with an empty history, so
it's untested beyond unit tests).

## 2026-11-03 · Interview questions run on Kimi K2.5 (`MODEL_INTERVIEW`)

**Decision.** The interview-question route uses its own model setting, `MODEL_INTERVIEW`
(empty → `MODEL_MAIN`), set to `moonshotai.kimi-k2.5` on Render. Every other route stays on
Nova Lite. Prompt v4 targets Kimi's weaknesses.

**Why** (`evals/README.md`, interview_questions_v3 and the ×3 repeats, persona_sam × 5 JDs):
- Nova Lite (v1–v3) wrote generic "can you describe a project…" questions and asked about
  gaps as if they were experience; prompt changes moved the regex rates a little and the
  questions not at all.
- Nova 2 Lite is grounded but silently skips gap requirements and returned an empty set for
  the all-gap jd05 (→ 502).
- Kimi K2 Thinking used the whole output budget reasoning (truncated, 25 s).
- Claude Haiku 4.5 and Kimi K2.5 both write real interviewer questions about the candidate's
  own work. Over 15 sessions each, Kimi grounded every question (Haiku 0.76), presupposed a
  gap 3/27 times (Haiku 6/27), and costs $0.0032 per session (Haiku $0.0073, billed through
  AWS Marketplace). Haiku has the better kind mix (30/75 behavioral vs 13/75) and shorter
  questions (30 vs 42 words), which v4 asks Kimi for.

**Costs.** Kimi on Bedrock has no prompt caching, so the evidence prefix is sent uncached
(Converse rejects a `cachePoint` for it; `pricing.supports_caching` drops it). p50 7.3 s, but
p95 18 s in the repeats, close to the ~20 s synchronous budget.

**Kinds from code (v5).** v4's "at least 2 behavioral" rule fixed length (42 → 23 words, p95
18 → 9 s) but held only when five requirements had evidence (jd03/jd04 got 0–1; jd05's
mentoring gap was asked as a past situation every run). So code assigns the kind per
requirement (`pipelines.interview.assign_kinds`): a gap is always technical (an approach
question), and of the rest 2 are behavioral from 4 questions (1 from 3), preferring
`soft`/`practice`/`experience_years`/`domain`/`education` categories. Each line in the prompt
carries its kind; a different kind back is kept and flagged `kind_mismatch` (the text is
what the model wrote, so relabeling it would mislead).

Measured on v5 (Kimi, 3 runs): kind mismatch 0, 2 behavioral questions in every session with
evidence, no gap question presupposing experience, p95 6.6 s, $0.0027 per session.

**Revisit if** `kind_mismatch` flags show up in production, p95 on Render passes 20 s, or a
Claude 5 model becomes available on the account.

## 2026-11-03 · Interview questions: code picks the requirements, grounded questions, no scoring yet

**Decision.** `POST /jobs/{id}/interviews` (tables `interview_sessions`, `interview_turns`) is a
fixed pipeline: code picks the `question_count` (3–8, default 5) requirements to practise →
hybrid retrieval for those → one `generate_interview_questions` call returning one question
per requirement (`kind` behavioral/technical, 2–4 `rubric_hints`, optional
`evidence_chunk_ids`) → validator → a session with one turn per question. Answers are saved
per turn (`PATCH /interviews/{id}/turns/{turn_id}`); scoring them is the coach's job (D14),
so `scores`/`weakness_tags`/`feedback` exist but stay null.

**Why.**
- Selection in code, not by the model: must-haves before nice-to-haves, and within each, the
  requirements the job's **latest** fit analysis rated `none`/`partial` first (practise the
  gaps), ties in JD order. Deterministic and unit-tested; a nice-to-have gap never outranks a
  must-have. The validator puts questions back in that order, drops ones for requirements that
  weren't asked for (and repeats), and fails the request (502, nothing stored) only if none
  survive.
- Grounded questions: retrieved excerpts let a question name the candidate's own project
  ("In the churn model, how did you…"), which is what real interviewers do. Citations follow
  the shared rules (`validate_citations`), the UI shows them under "Based on your experience",
  and readers flag `source_removed`. It costs one Voyage batch per session. A gap gets a
  question about how they'd approach it or about adjacent experience (see v2 below).
- `R<n>` labels index the job's full requirement list (only the picked ones are listed), so a
  label means the same requirement on every route.
- Rubric hints are stored per turn: the UI hides them until asked (answer first), and the
  coach will get them as the evaluation rubric.
- Session progress is derived from the turns (answered/total), so there's no status column.
- Answers use `PATCH` (CORS already allows it) and can be replaced until scoring exists;
  whether an evaluated answer can be edited is decided with the coach.

**Measured (v1, 2026-11-03; `evals/README.md`).** Mechanically sound: coverage 1.00, citation
validity 1.00, no failures, p50 3.0 s, $0.00016 per session. The questions were weak: 7/25
generic "what experience do you have with X", 13/17 "behavioral" labels on non-situation
questions, and 8 of the 9 questions on gold-`none` requirements presupposed the missing
experience (jd05: "Tell me about a time you managed the release of an app to the App Store").
The model doesn't judge gaps reliably from the excerpts, so **v2 gets them from code**: a
picked requirement the latest fit analysis rated `none` is marked `[gap]` in the prompt and
gets an approach question ("How would you…"); `partial` stays unmarked, since there's related
work to ask about. Without an analysis nothing is marked (the v1 behaviour). v2 also bans the
generic openers, defines both kinds by their opening, and requires a cited question to name
the cited work. The eval gained `--levels gold` (a stand-in analysis with the gold levels)
and two regex checks, the generic-opener and gap-presupposes rates (v1: 0.28 and 8/9).

**v2 measured (same day).** Generic openers 0.28 → 0.16 and gap questions that presuppose
experience 8/9 → 6/9 with the gold levels (7/9 without), grounded 0.48 → 0.56. Kind labels and
hints didn't improve, and the only question naming the cited work copies the prompt's example
(which matches the test persona; to be replaced). v2 stays because it is better on every
measured rate, but Nova Lite mostly ignores the content rules: the next step is a model
comparison on this route.

**Revisit if** v2 still asks generic or presupposing questions (then examples in the prompt
or a stronger model for this route), or users want to choose the requirements themselves
(then a picker on top of the same ordering).

## 2026-11-02 · Application assistant: claims + a separate verifier, fresh retrieval, fail together

**Decision.** Cover letters and résumé suggestions (`POST /jobs/{id}/generated`, table
`generated_docs`) are a fixed pipeline like fit analysis: hybrid retrieval for the job's
requirements → one writer call (`generate_cover_letter` / `suggest_resume_bullets`) returning
`claims[]`, each with `evidence_chunk_ids` → the shared citation validator
(`app/pipelines/citations.py`, also used by `validate_matches`) → one `verify_claims` call
(`MODEL_JUDGE`) that sees each claim with **only the excerpts it cites** → verdict
validator → one row with the claims, verdicts and flags as JSONB. Verdicts are `supported`,
`partial`, `unsupported` and `no_claim`. Unsupported claims are kept and marked in the UI
(wavy red underline, a warning above the letter, a confirm before copying), never removed
silently.

**Why.**
- Separate verifier: the writer can't grade its own work, and restricting the verifier to a
  claim's own citations is what makes a wrong citation fail instead of being rescued by
  other evidence. In generation_v1 (`evals/README.md`) it flagged every invented claim on the
  mismatched iOS job.
- `no_claim` (a fourth verdict beyond PLAN's three): greetings, interest in the role and
  closing lines have nothing to cite; with three verdicts every letter would show 2–3 false
  flags. Code still forbids `supported`/`partial` without a valid citation (→ `unsupported`
  + `uncited`), so only `no_claim` can be uncited. Whether the verifier abuses `no_claim` is
  part of the D16 judge calibration.
- Fresh retrieval instead of reusing the latest fit analysis's citations: generation works
  before any analysis exists, sees the same top-5-per-requirement evidence as the match call,
  and doesn't inherit a stale run after documents change. It costs one extra Voyage batch.
- No "search first" lists in the writer prompts (unlike `match_requirements.v3`): in a trial
  run Nova Lite cited each list wholesale and wrote one sentence per requirement.
- Writer or verifier failure stores nothing (502/503, like analyze). An unverified letter
  can't be shown as checked, and a "verify later" state would need a status column and a
  retry path for a ~$0.0004, ~6 s request. Both calls are still in `llm_calls`.
- Claims as JSONB rather than a `claims` table: a document is read and written whole, and
  there is nothing to query per claim yet. Chunk ids have no FK (like `requirement_matches`),
  so readers add `source_removed`.
- Synchronous: p95 7.0 s (cover letter) in the eval, under the ~20 s line in the fit-analysis
  decision below.

**Revisit if** D16's judge calibration shows the verifier disagrees with human labels by more
than noise (then try Nova 2 Lite as `MODEL_JUDGE`, or a stricter prompt), users want to edit
claims in place (then a claims table), or the writer's invented-claim rate stays high after a
v2 prompt (then drop unsupported claims from the copy text by default).

## 2026-11-02 · Tracker: client-side status filter, state in the URL, dnd-kit board

**Decision.** `/jobs` is the tracker. `GET /jobs` returns every job of the user with
`analysis_count`, `latest_analysis` (`id`, `overall_score`, `degraded`, `created_at`; Postgres
`DISTINCT ON (job_id)`) and `updated_at`, in one query; `PATCH /jobs/{id}` returns the same
row. The status filter is applied in the browser over that one cached list, not via a
`?status=` API parameter. The view and the filter live in the page URL
(`/jobs?view=board&status=applied,interviewing`). The board uses `@dnd-kit/core` (pointer and
keyboard sensors) and every card keeps the status dropdown.

**Why.**
- Client-side filter: a user tracks tens of jobs, not thousands. One `["jobs"]` cache entry
  keeps the optimistic status change (dropdown or drag) a single write with a single rollback;
  per-filter cache entries would each need patching on every move.
- Latest analysis in the summary: the tracker shows each job's fit without an N+1 of
  `/jobs/{id}/analyses` calls. The score links to the job page, which already opens the
  newest run, so no deep-link parameter was added. `useAnalyzeJob` now also invalidates the
  list.
- URL state: reloads, Back/Forward and shared links keep the view; it also sidesteps the
  hidden-page state Next keeps across navigations (`<Activity>`).
- `updated_at` stands for "last status change", since `status` is the only editable field.
  A status-history table is future work (PLAN §1).
- dnd-kit: small, headless, works with React 19, and has keyboard dragging and screen-reader
  announcements built in. Keyboard drags start from a grip button and Left/Right jump a whole
  column, so Enter on a card's links or dropdown keeps its normal meaning. The dropdown
  covers anyone who doesn't drag.

**Revisit if** a user's list gets long enough to need pagination (then filter on the server),
or more fields become editable (then add a `status_changed_at` or a history table).

## 2026-10-31 · Deploy: Render free plan in Singapore, migrations at container start, JWT via JWKS

**Decision.** The API runs as one Docker web service on Render's **free** plan in
**Singapore**; the Supabase project is in Mumbai (`ap-south-1`), and Render has no India
region, so Singapore is the closest.
Bedrock stays in **us-east-1** (`us.amazon.nova-lite-v1:0`). The container's start script runs
`alembic upgrade head` before uvicorn. The API verifies Supabase access tokens with the
project's **JWKS** (ES256), checking signature, `exp`, `aud = authenticated`, `iss` and
`role = authenticated`, and uses `sub` as the user id.

**Why.**
- Free plan: it's a portfolio demo. The cost is a cold start of up to a minute after 15 idle
  minutes and no pre-deploy command. One instance means migrating at start can't race another
  container. Moving to the Starter plan needs only `plan:` in `render.yaml` and, optionally,
  the migration moved to a pre-deploy command.
- Bedrock region: an analysis makes two LLM calls, so us-east-1 adds roughly 2 × 150 ms to a
  ~6.5 s request. Asia-Pacific inference profiles would need new pricing entries and IAM
  changes (and cost more in Tokyo, about 20%), and every eval number so far was measured in
  us-east-1.
- JWKS: Supabase signs with asymmetric keys, so there's no shared secret to keep, and the
  key cache (`PyJWKClient`, refetched on an unknown `kid`) handles rotation.
  `SUPABASE_JWT_SECRET` and `SUPABASE_SERVICE_ROLE_KEY` were dropped from the settings.

**Measured on Render** (`make smoke`, 2026-10-31, one run, server already awake): extraction
request 2.7 s; analysis request 11.9 s (8 requirements, score 36), against ~6.5 s locally;
upload of a 4-chunk note 6.2 s, mostly the Voyage call. The extra time comes from
Singapore → Mumbai database round trips and Singapore → us-east-1 model calls; the analysis
stays under the ~20 s threshold above, so it stays synchronous. A cold start wasn't measured
in this run.

**Revisit if** cold starts hurt the demo (move to Starter), prod analyze latency on Render
approaches the ~20 s threshold above (measure with `make smoke`), or Bedrock in us-east-1
turns out to be the bulk of the latency.

## 2026-10-30 · Fit analysis stays a synchronous request (no SSE, no status column)

**Decision.** `POST /jobs/{id}/analyze` stays synchronous. While it runs, the job page shows
client-side stages driven by elapsed time ("Retrieving evidence…", "Matching requirements…",
"Validating citations and scoring…"). The stages follow the pipeline's order but aren't
reported by the server.

**Why.** PLAN §2 assumed 20–40 s per analysis and planned SSE or a polled `status` column for
that. Measured: the match call is p50 3.5 s / p95 4.9 s on Nova Lite (`fit_v3.json`), and a
whole request (one Voyage batch for the requirement queries + the match call + validation +
insert) took 6.5–6.6 s locally on two jobs (7 and 9 requirements). Streaming progress for a
request that short would add a job table, a background worker or SSE plumbing, and failure
states for each, for no visible gain.

**Revisit if** p95 on Render goes above ~20 s (cold starts, larger JDs, a slower model) or a
proxy in front of Render starts timing requests out.

## 2026-10-28 · Match call: keep Nova Lite (re-test vs Nova 2 Lite)

**Decision.** The fit-analysis match call (`match_requirements.v1`) stays on
`MODEL_MAIN = us.amazon.nova-lite-v1:0`. This was the re-test the 2026-10-27 entry asked
for, on a harder task than extraction.

**Test.** `make eval-fit` (`evals/results/fit_v1.json`): `persona_sam` × 5 labeled JDs with
gold requirements, 38 (requirement, level) pairs × 2 runs per model, through the same
`analyze_job` the API runs. The decision rule (schema gate → macro-F1 → within 0.05 the
cheapest) was written into `evals/README.md` before the run.

| Model | macro-F1 | accuracy | gap recall | score MAE | p50 ms | $/call |
|---|---|---|---|---|---|---|
| **Nova Lite** | **0.86** | **0.89** | **0.90** | **4.8** | 3366 | **0.00017** |
| Nova 2 Lite | 0.78 | 0.82 | 0.67 | 8.6 | 2826 | 0.00155 |

Nova Lite is better on every quality metric and about 9× cheaper. Nova 2 Lite is only faster
(0.5 s at p50). Its errors are the costly kind for this product: it rates related work as a
match ("Core ML" → strong from a churn model), so a third of the real gaps disappear.

**Caveats.** One synthetic persona, 38 pairs: differences under about 0.1 aren't reliable.
Nova Lite pads its citations to the maximum of 5 (citation precision vs gold 0.39 vs 0.58);
that's a prompt issue, not a reason to switch models.

**Update (same day, prompt `match_requirements.v3`).** The padding fix was re-tested on both
models (`evals/results/fit_v3.json`): Nova Lite macro-F1 0.86, gap recall 0.93, citation
precision 0.59; Nova 2 Lite 0.83 / 0.80 / 0.68 at 9× the cost. The decision stands. The
intermediate v2 prompt (no per-requirement hints) would have flipped it (Nova Lite 0.79 vs
Nova 2 Lite 0.90), so this choice is sensitive to the prompt: re-run `make eval-fit` with
both models on every match-prompt change. Details in `evals/README.md` (fit_v3). A
real fit analysis costs about $0.0003 (extraction + match), with p95 latency around 5 s.

## 2026-10-27 · LLM: Amazon Nova Lite on Bedrock (Converse API)

**Decision.** `MODEL_MAIN = MODEL_JUDGE = us.amazon.nova-lite-v1:0` (cross-region inference
profile, us-east-1), called through the Bedrock **Converse API** (`boto3`), with structured
output as one forced tool call validated by Pydantic. Per-route changes wait for eval data.

**Candidates.** These are the models the project's IAM user can invoke in us-east-1, checked
with a `converse` call on 2026-10-27. Claude 5 models are not enabled on this account.

| Model (ID) | $/1M in · out | Sold by | Notes |
|---|---|---|---|
| Nova Lite (`us.amazon.nova-lite-v1:0`) | 0.06 · 0.24 | AWS | prompt caching, cache writes free |
| Nova Pro (`us.amazon.nova-pro-v1:0`) | 0.80 · 3.20 | AWS | |
| Nova 2 Lite (`global.amazon.nova-2-lite-v1:0`) | 0.30 · 2.50 | AWS | `us.` profile is 10% more |
| Claude Haiku 4.5 (`global.anthropic.claude-haiku-4-5-20251001-v1:0`) | 1.00 · 5.00 | AWS Marketplace | credits may not cover it |

Prices come from the AWS Price List API (us-east-1) and are kept in `app/llm/pricing.py`.

**Test.** `make eval-extraction` (prompt `extract_requirements.v1`): 5 labeled JDs × 2 runs ×
4 models, scored against the gold requirements (`evals/results/extraction_v1.json`). The
decision rule was written into `evals/README.md` before the run.

| Model | schema-valid (1st try) | P | R | F1 | priority acc | category acc | p50 / p95 ms | $/call |
|---|---|---|---|---|---|---|---|---|
| **Nova Lite** | 1.00 (1.00) | 0.97 | 0.97 | 0.97 | 1.00 | 0.91 | 1912 / 3090 | **0.00012** |
| Nova Pro | 1.00 (1.00) | 0.93 | 0.97 | 0.95 | 1.00 | 0.89 | 2043 / 2655 | 0.00162 |
| Nova 2 Lite | 1.00 (1.00) | 1.00 | 0.97 | **0.99** | 1.00 | 0.84 | 1314 / 1983 | 0.00102 |
| Claude Haiku 4.5 | 1.00 (1.00) | 0.95 | 1.00 | 0.97 | 1.00 | 0.87 | 2338 / 2452 | 0.00315 |

All four pass the schema gate and are within 0.05 F1 of the best (Nova 2 Lite, 0.99), so the
rule picks the cheapest: **Nova Lite**, about 8× cheaper than Nova 2 Lite and 26× cheaper than
Haiku. The whole comparison cost $0.059.

**Why not the others.**
- Nova 2 Lite: the best F1 and the lowest latency, but the gain is within noise (38 gold requirements, scored
  twice) and it costs 8× more. It's the first challenger to re-test (see below).
- Nova Pro: no better than Lite here, at 13× the cost. Once it listed jd05's responsibilities
  as requirements.
- Claude Haiku 4.5: no quality gain on this task at 26× the cost. It's sold through AWS
  Marketplace, so promotional credits may not cover it.

**Caveats (read before trusting this).**
- Extraction on these synthetic JDs is easy: every model scores ≥ 0.95 F1, so this test mostly
  separates models on cost and latency, not on quality. The hard calls (D7 batched match with
  citations, the cover-letter verifier, the coach's tool loop) haven't been tested yet.
  **Re-run the comparison on D7's match call with Nova 2 Lite as challenger**, and switch if
  match quality differs by more than noise. D17 ablation F covers per-route models.
- Credit coverage wasn't confirmed from the console: the project's IAM user has no Billing
  access. Nova models are first-party AWS services. Check the credit's "applicable products"
  before relying on it.
- Nova Lite's category accuracy (0.91) means its `category` label will sometimes be wrong. It's
  a display/grouping field and doesn't feed the score.

**Cost estimate** (PLAN §5). Extraction is about 1.1k input and 220 output tokens, $0.00012.
A fit analysis (extraction plus one batched match call of about 6k input and 1.5k output
tokens) comes to under **$0.001** on Nova Lite. A full eval run of about 90 calls is under $0.10. The
$5 `DAILY_COST_CAP_USD` is far above expected use. Even on Haiku, an analysis would be about
$0.015.

**Implementation notes.**
- All four models accept a named `toolChoice`, so there's a single structured-output path.
- Converse reports `inputTokens` without cache reads/writes (`cacheRead/WriteInputTokens` are
  separate); `cost_usd` prices each one.
- botocore's own retries are off; `LLM.parse` retries throttling/5xx/timeouts so each attempt
  gets an `llm_calls` row.
- If a Claude model is chosen later, add an `AnthropicBedrockMantle` backend behind
  `LLMBackend` (see CLAUDE.md). The IAM policy then needs the Mantle actions as well.
