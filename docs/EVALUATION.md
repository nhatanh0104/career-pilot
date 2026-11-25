# Evaluation

What CareerPilot's evals measure, how, and what they found. All numbers below were measured
on 2026-11-17 on frozen eval data v1. Per-run detail, prompt history and older results (v0
data) are in [`evals/README.md`](../evals/README.md). The raw JSON for every number is under
`evals/results/data_v1/`.

## Data (v1, frozen)

| Item | Size | Notes |
|---|---|---|
| Candidate profile | 1: `persona_sam` (made up, 24 chunks) | The real profile isn't in `evals/data/private/profiles/` yet, so **every result is one profile**. |
| Job descriptions | 15: 5 synthetic (jd01–05), 10 real anonymized postings (jd06–15) | Buckets: well matched, stretch, mismatch |
| Gold requirements + fit levels | 121 (requirement, profile) pairs: 47 strong, 30 partial, 44 none | Labeled by hand |
| Gold evidence | Chunk keys per pair (77 pairs have ≥ 1) | For retrieval recall and citation precision |
| Claim labels | 30 cover-letter sentences, labeled blind | Calibrate the claim verifier ("judge") |
| Interview answers | 10 (5 strong, 5 weak) with expected weakness tags | Coach eval |

The data is hash-frozen (`evals/common.FROZEN_DATA_HASH`; CI fails if it changes without a
version bump). Results record `git_sha`, `data_hash`, model and prompt versions.

## How it's run

`make eval` runs every eval with the production model routes (`MODEL_MAIN` = Nova Lite for
extraction, fit, generation and the judge; Kimi K2.5 for interview questions and the coach)
in a throwaway `<db>_eval` Postgres. The same code paths as the API run (`analyze_job`,
`generate_document`, `start_interview`, the coach loop). Ablations and model comparisons use
the per-eval scripts' flags (`evals/fit.py --retrieval …`, `--runs`, `--vote`, `--models`).
LLM evals ran 3 times per case unless noted. Targets were written down before each run
(`evals/README.md`, "v1 targets" and "D17 ablation targets").

## Results against targets

| Area | Metric | Measured | Target | Met? |
|---|---|---|---|---|
| Retrieval | hybrid recall@5 | 0.70 (vector 0.75, keyword 0.56) | ≥ 0.80 and ≥ both single modes | **no** |
| Extraction | F1 (P / R) | 0.85 (0.77 / 0.95) | ≥ 0.90 | **no** |
| Fit | macro-F1 / gap recall | 0.76 / 0.79 | ≥ 0.80 / ≥ 0.85 | **no** |
| Fit | same level in every run (9 runs) / mean score range | 0.86 / 6.3 points | ≥ 0.95 / ≤ 5 | **no** |
| Judge (D17, Nova Lite) | binary agreement / κ / false pass | 0.76 / 0.52 / 0.35 | ≥ 0.85 / ≥ 0.6 / ≤ 0.10 | **no** |
| Judge (D18, GLM 4.7, production) | binary agreement / κ / false pass | 0.81 / 0.63 / 0.19 | ≥ 0.85 / ≥ 0.6 / ≤ 0.10 | κ only |
| Grounding | unsupported claims shown as supported, after the verifier | 0.40 (0.64 before) | ≤ 0.05 | **no** |
| Coach | strong answer scored above weak (pairwise) | 1.00 | ≥ 0.9 | yes |

Most targets were missed. They were set on the earlier 5-JD synthetic data, where the same
pipeline met most of them (fit macro-F1 0.86, gap recall 0.93, extraction F1 0.97; see the
v0 results in `evals/README.md`). The 10 real postings are what lowered the numbers: longer
requirement lists, combined asks ("SQL, Python and data modeling"), work-style requirements
and duties mixed in with requirements.

## Baselines and ablations (fit eval, Nova Lite, 3 runs)

| Config | macro-F1 | gap recall | citation precision vs gold | prompt tokens / call | $ / call |
|---|---|---|---|---|---|
| A. Full context, no RAG (whole profile, no search hints) | 0.73 | **0.85** | **0.57** | 3,036 | 0.00019 |
| B. Vector-only retrieval | 0.74 | 0.75 | 0.37 | 1,635 | 0.00019 |
| C. Keyword-only (Postgres FTS) | 0.68 | 0.77 | 0.37 | 1,559 | 0.00019 |
| **D. Hybrid RRF (production)** | **0.76** | 0.79 | 0.38 | 1,791 | 0.00020 |
| E. Hybrid + reranker | – | – | – | – | – |
| D + 3-call majority vote (9 runs) | 0.77 | 0.78 | 0.39 | 3 × | 0.00060 |

- **RAG vs no RAG.** The rule set beforehand keeps RAG: hybrid's macro-F1 is within 0.05 of
  full context (0.03 higher) and it sends 41% fewer prompt tokens. But **the no-RAG baseline
  wins on gap recall and citation precision.** Without the per-requirement "search first"
  lists, Nova Lite cites fewer, better excerpts; the lists are what make it over-cite (147
  matches hit the 3-citation cap with hybrid, 41 without lists). On a 24-chunk profile the
  whole profile is ~2.6k tokens and mostly cached (79% cache reads), so full context costs
  the same. RAG's cost advantage needs a bigger profile than this data has.
- **Hybrid vs single lists.** Vector-only retrieves better (recall@5 0.75 vs 0.70), but
  hybrid gives the best fit result end to end. Differences under ~0.05 are inside the
  run-to-run spread.
- **E (reranker)** was cut, as planned (first on the cut list); not run.
- **Majority vote.** Three calls per analysis cut the mean score range from 6.3 to 2.5
  points at the same F1, but agreement (0.94) missed the 0.95 target and cost triples:
  not adopted.

### Other models per route (ablation F)

| Route | Candidate | Result | Decision |
|---|---|---|---|
| Extraction | Nova Micro vs Nova Lite | F1 0.81 vs 0.84, recall 0.79 vs 0.95, half the cost | Keep Nova Lite (recall loss; saves $0.0001 per job) |
| Judge (`verify_claims.v1`) | Nova Micro / Nova Lite / Haiku 4.5 / Kimi K2.5 | false pass 0.19 / 0.35 / 0.25 / 0.33; binary κ 0.26 / 0.52 / 0.61 / 0.46 | No judge meets the targets: keep Nova Lite |
| Judge (`verify_claims.v3`) | Nova Lite / Haiku 4.5 / Kimi K2.5 | false pass 0.31 / **0.19** / 0.25; binary κ 0.42 / **0.67** / 0.55 | Best option (v3 + Haiku) still misses; not adopted, open decision |
| Judge (`verify_claims.v1`, D18) | 21 models incl. DeepSeek, Qwen3, MiniMax, GLM, Kimi, gpt-oss, Mistral | best: gpt-oss-120b 0.10 / κ 0.75 (unstable), MiniMax M2.1 0.15 / 0.71 (too slow on real letters), **GLM 4.7 0.19 / 0.63** | **GLM 4.7 adopted** (`evals/README.md`, D18 judge comparison) |

## Failure modes and fixes

| # | Failure | Evidence | Fix attempted | Outcome |
|---|---|---|---|---|
| 1 | Fit rates gaps as `partial` ("…but it is not explicitly stated") | 74 of 396 gold-`none` ratings (9 runs) | `match_requirements.v4`: hedged ratings → `none`; work-style needs described behavior; alternatives and combined asks spelled out | macro-F1 0.76 → 0.78, score MAE 7.0 → 5.8, but gap recall 0.79 → 0.75 (none→partial 74 → 95). **Rejected**, back to v3. |
| 2 | Judge passes partly supported claims | 14 of 18 human-`partial` verdicts → `supported` | `verify_claims.v2` (detail-by-detail rules), then `v3` (v1 + 3 narrow rules) | v2 worse on all judges; v3 better on Haiku only. **No change** in production. |
| 3 | Fit skips requirements in rare runs | jd10: 3 of 9 assessed in 1 of 9 runs; score 33 vs 67 | D18: one retry listing only the skipped requirements | jd10 × 9: the skip recurred once and was filled (67 = gold); score range 34 → 11 points |
| 4 | Judge calls uncited claims `no_claim` | Haiku/Kimi on c11, c27; the app doesn't flag uncited `no_claim` | D18: flag `uncited_no_claim` when the claim is tied to a requirement | Soft flag ("not checked"), not a downgrade: downgrading catches c11 but wrongly flags c07 |
| 5 | Extraction lists duties as requirements | jd08, jd12, jd15 | – | Not fixed |
| 6 | Hybrid ranks below vector-only | recall@5 0.70 vs 0.75 (v0 too) | – | Not fixed; end-to-end fit is still best with hybrid |

Both fixes were written after reading these same errors, with no held-out data, so even the
gains they did show are an upper bound. The results files of the rejected prompts are kept
(`fit_v4.json`, `grounding_v2.json`, `grounding_v3.json`).

## What this means for the product

- **Citations are always valid**: 100% of cited ids name a chunk the model was shown,
  because code checks them. Whether the cited excerpt actually supports the claim is the
  weak part (citation precision vs gold 0.38).
- **Unsupported claims are flagged, not removed**, and the judge misses some of the claims
  a human would flag: about a third with Nova Lite (D17), about a fifth with GLM 4.7
  (D18). The UI's verdict styling is a help, not a guarantee, and a line under every
  generated document says so.
- **A single fit score can move by several points on re-run** (mean 6, worst 34 from one
  skipped-requirements run). Re-analyze shows the new run next to the old ones.
- **The coach separates strong from weak answers reliably** (pairwise 1.00 with and
  without tools); the tool loop's gain is in tags: recall 0.71 vs 0.62, precision 0.91
  vs 0.80 for the no-tools baseline, at 2.4× the cost.

## Latency and cost (eval runs, Bedrock us-east-1, from `llm_calls`)

| Route | Model | p50 / p95 latency | $ per call |
|---|---|---|---|
| Requirement extraction | Nova Lite | 2.2 s / 3.0 s | 0.00019 |
| Fit match call | Nova Lite | 3.3 s / 4.2 s | 0.00020 |
| Cover letter (writer + verifier) | Nova Lite + GLM 4.7 (D18) | 8.7 s / 12.3 s | 0.0022 |
| Résumé suggestions (writer + verifier) | Nova Lite + GLM 4.7 (D18) | 7.3 s / 11.0 s | 0.0021 |
| Claim verifier alone (full letter) | GLM 4.7 (D18) | 4.4 s / 5.7 s | 0.0019 |
| Cover letter, D17 (Nova Lite verifier) | Nova Lite | 5.8 s / 10.4 s | 0.00043 |
| Interview questions (5) | Kimi K2.5 | 5.5 s / 7.4 s | 0.0031 |
| Answer evaluation (tool loop) | Kimi K2.5 | 4.8 s / 7.3 s | 0.0047 |

A full fit analysis (extraction + match) is about $0.0004 and 5.5 s at p50. Prompt caching
of the evidence block: 49% of the match call's prompt tokens were cache reads in the eval
(79% with the full profile); Kimi has no caching on Bedrock. All of the D17 eval work (the
baseline run, ablations, model comparisons and fix re-runs: about 1,300 evaluated calls)
cost $0.95. Latency here is from a local machine; production (Render Singapore → Bedrock
us-east-1) adds network time.

## Caveats

- One profile, 15 JDs, 121 pairs, 30 claims: treat differences under ~0.05 as noise.
- The persona and the 5 synthetic JDs were written together with their labels; the 10 real
  postings are harder and closer to real use.
- Fit labels and claim labels were made by one person.
- Fixes were tuned on the evaluation data itself (no held-out split).
- Bedrock models aren't deterministic: the fit run-to-run spread above is part of the
  result, not an error in it.
