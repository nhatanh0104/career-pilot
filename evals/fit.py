"""Fit eval and model comparison on the batched match call: level accuracy / macro-F1 / gap
recall against gold, citation quality, schema-valid rate, latency and cost per model.

    cd backend && PYTHONPATH=.. uv run python -m evals.fit --models <id> [<id> ...]

Each (profile, labeled JD) gets a job holding the **gold** requirements, so the match step is
measured without extraction errors. The job then goes through
`app.pipelines.fit_analysis.analyze_job` (the code `POST /jobs/{id}/analyze` runs). Query
embeddings are cached, so every model and run sees the same retrieved chunks. `llm_calls`
rows go to a throwaway `<db>_eval` database, and the per-attempt statuses come from there.

Ablations (PLAN §4): `--retrieval vector|keyword` swaps the retrieval mode; `--retrieval full`
is the no-RAG baseline (every profile chunk shown for every requirement, no "search first"
lists). With `--runs N` > 1 each model's results add run-to-run agreement; `--vote K` also
scores a K-call majority vote per job (runs grouped in order, K at a time).
"""

import argparse
import json
import logging
import re
import statistics
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.embeddings.voyage import Embedder, EmbeddingNotConfigured, build_embedder
from app.llm import LLM, LLMError
from app.llm.bedrock_converse import ConverseBackend, converse_client
from app.llm.pricing import is_priced
from app.llm.prompts import match_requirements as match_prompt
from app.models import Chunk, Document, Job, LlmCall
from app.models import Requirement as RequirementRow
from app.pipelines.fit_analysis import LEVEL_POINTS, PRIORITY_WEIGHTS, Retriever, analyze_job
from app.retrieval.search import search_many
from app.schemas.search import SearchHit
from evals.common import (
    DATA_VERSION,
    LEVELS,
    CachingEmbedder,
    EvalDataError,
    GoldRow,
    IngestedProfile,
    RecordingClient,
    Requirement,
    data_hash,
    eval_database,
    eval_settings,
    find_profiles,
    git_sha,
    ingest_profile,
    load_gold,
    load_jds,
    load_requirements,
    results_path,
)
from evals.metrics import (
    accuracy,
    confusion,
    macro_f1,
    majority_level,
    per_class_prf,
    percentile,
    run_agreement,
)

# Decision rule, set before the first run (D7); see evals/README.md.
F1_TIE_MARGIN = 0.05
_LABEL = re.compile(r"^C(\d+)$")
RETRIEVAL_MODES = ("hybrid", "vector", "keyword", "full")
# D17 targets (evals/README.md): below either, test a majority vote.
AGREEMENT_TARGET = 0.95
SCORE_RANGE_TARGET = 5.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--models", nargs="+", help="Bedrock model/profile IDs (default: MODEL_MAIN from settings)"
    )
    parser.add_argument("--jds", nargs="*", help="JD ids (default: every JD with gold levels)")
    parser.add_argument("--profiles", nargs="*", help="profile names (default: all present)")
    parser.add_argument("--runs", type=int, default=1, help="calls per (model, profile, JD)")
    parser.add_argument("--out", type=Path, help="default: fit_<prompt version>[_<mode>].json")
    parser.add_argument(
        "--retrieval",
        choices=RETRIEVAL_MODES,
        default="hybrid",
        help="ablation: retrieval mode, or 'full' = whole profile, no RAG (default: hybrid)",
    )
    parser.add_argument(
        "--vote", type=int, help="also score a majority vote over this many runs (needs --runs)"
    )
    parser.add_argument(
        "--record",
        type=Path,
        help="save each raw Converse response here (test fixtures; synthetic data only)",
    )
    parser.add_argument(
        "--fake-llm",
        action="store_true",
        help="offline dry run: the 'model' answers the gold labels, embeddings are fake; "
        "prints, never writes",
    )
    parser.add_argument(
        "--voyage-rpm",
        type=float,
        help="space Voyage requests to this many per minute (e.g. 3 on the free tier)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    models = args.models or [m for m in [get_settings().model_main] if m]
    if not models:
        parser.error("pass --models, or set MODEL_MAIN in backend/.env")
    if args.vote is not None and not 2 <= args.vote <= args.runs:
        parser.error("--vote K needs 2 <= K <= --runs")
    out = args.out or results_path(
        default_out_name() if args.retrieval == "hybrid" else default_out_name(args.retrieval)
    )

    try:
        report = run(
            models,
            args.jds,
            args.profiles,
            args.runs,
            args.fake_llm,
            args.record,
            args.voyage_rpm,
            retrieval=args.retrieval,
            vote=args.vote,
        )
    except EvalDataError as exc:
        raise SystemExit(f"eval data error: {exc}") from exc

    print_report(report)
    if args.fake_llm:
        print("\n--fake-llm: dry run, nothing written.")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"\nWrote {out}")


def run(
    models: list[str],
    jd_ids: list[str] | None,
    profile_names: list[str] | None,
    runs: int,
    fake: bool,
    record_dir: Path | None = None,
    voyage_rpm: float | None = None,
    retrieval: str = "hybrid",
    vote: int | None = None,
) -> dict:
    retrieve = _retriever(retrieval)
    jds = load_jds()
    requirements = load_requirements(jds)
    gold = load_gold(requirements)
    profiles = find_profiles(profile_names)
    present = {p.name for p in profiles}
    skipped = sorted({row.profile for row in gold} - present)
    gold = [row for row in gold if row.profile in present]
    if jd_ids:
        gold = [row for row in gold if row.jd_id in jd_ids]
    if not gold:
        raise EvalDataError("no gold rows for the profiles/JDs selected")
    # (profile, jd) → gold rows in requirement order.
    cases: dict[tuple[str, str], list[GoldRow]] = {}
    for row in sorted(gold, key=lambda r: (r.profile, r.jd_id, r.req_id)):
        cases.setdefault((row.profile, row.jd_id), []).append(row)
    profiles = [p for p in profiles if any(p.name == name for name, _ in cases)]

    if not fake and (unpriced := [m for m in models if not is_priced(m)]):
        raise SystemExit(f"no price in app/llm/pricing.py for {unpriced}; add it first")
    settings = eval_settings()
    inner = _make_embedder(fake)
    embedder = CachingEmbedder(inner, min_interval_s=60 / voyage_rpm if voyage_rpm else 0.0)
    calls: list[dict] = []
    try:
        with eval_database() as engine, Session(engine) as session:
            ingested = {p.name: ingest_profile(session, p, embedder) for p in profiles}
            for item in ingested.values():
                if not item.all_embedded:
                    raise EvalDataError(f"{item.profile.name}: not every chunk was embedded")
            _check_gold_keys(gold, ingested)
            jobs = {
                case: _make_job(session, ingested[case[0]], rows, requirements)
                for case, rows in cases.items()
            }
            session.commit()
            embedder.prefetch_queries([requirements[(r.jd_id, r.req_id)].text for r in gold])

            make_session = sessionmaker(engine, expire_on_commit=False)
            for model in models:
                fake_client = _GoldClient() if fake else None
                client: Any = fake_client or converse_client(
                    settings.aws_region, settings.llm_timeout_s
                )
                if record_dir:
                    client = RecordingClient(client, record_dir, model)
                llm = LLM(ConverseBackend(client), settings, make_session)
                for (profile, jd_id), rows in cases.items():
                    item = ingested[profile]
                    job = jobs[(profile, jd_id)]
                    if fake_client:
                        fake_client.expect(job, rows, item)
                    for run_index in range(runs):
                        if record_dir:
                            client.start(f"match-{profile}-{jd_id}", run_index)
                        call = _run_one(
                            session,
                            llm,
                            embedder,
                            make_session,
                            model,
                            item,
                            job,
                            rows,
                            retrieve,
                            hints=retrieval != "full",
                        )
                        calls.append(call | {"profile": profile, "jd_id": jd_id, "run": run_index})
                        print(f"  {model} {profile} {jd_id} run {run_index}: {call['status']}")
    finally:
        close = getattr(inner, "close", None)
        if close:
            close()

    per_model = {model: _summarize([c for c in calls if c["model"] == model]) for model in models}
    voted = {}
    if vote:
        for model in models:
            voted[f"{model} vote{vote}"] = _summarize(
                _vote([c for c in calls if c["model"] == model], vote)
            )
    return {
        "eval": "fit",
        "version": "v1",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "data_hash": data_hash(),
        "data_version": DATA_VERSION,
        "prompt_version": match_prompt.VERSION
        + (match_prompt.FULL_CONTEXT_SUFFIX if retrieval == "full" else ""),
        "profiles": {
            name: {"chunks": len(item.chunks), "private": item.profile.private}
            for name, item in ingested.items()
        },
        "profiles_skipped": skipped,
        "config": {
            "models": models,
            "cases": [f"{p}/{j}" for p, j in cases],
            "runs": runs,
            "retrieval": retrieval,
            "vote": vote,
            "requirements": "gold (extraction not measured here)",
            "embedding_model": "fake-bag-of-words" if fake else settings.voyage_model,
            "region": settings.aws_region,
            "fake_llm": fake,
        },
        "n_pairs": len(gold),
        "gold_levels": dict(Counter(r.level for r in gold)),
        "decision": _decide(per_model),
        "results": per_model,
        # Majority-vote rows: same metrics, each "call" = `vote` runs (cost summed, latency =
        # the slowest, as if the calls ran in parallel).
        "voted": voted,
        "per_call": calls,
    }


def _make_job(
    session: Session,
    item: IngestedProfile,
    rows: list[GoldRow],
    requirements: dict[tuple[str, str], Requirement],
) -> Job:
    job = Job(
        user_id=item.user_id,
        company="eval",
        title=rows[0].jd_id,
        jd_text="(gold requirements)",
        requirements=[
            RequirementRow(
                text=requirements[(r.jd_id, r.req_id)].text,
                priority=requirements[(r.jd_id, r.req_id)].priority,
                category=requirements[(r.jd_id, r.req_id)].category,
                ordinal=i,
            )
            for i, r in enumerate(rows)
        ],
    )
    session.add(job)
    session.flush()
    return job


def _run_one(
    session: Session,
    llm: LLM,
    embedder: Embedder,
    make_session,
    model: str,
    item: IngestedProfile,
    job: Job,
    rows: list[GoldRow],
    retrieve: Retriever | None = None,
    hints: bool = True,
) -> dict[str, Any]:
    with make_session() as log_session:
        last_id = log_session.scalar(select(LlmCall.id).order_by(LlmCall.id.desc()).limit(1)) or 0
    call: dict[str, Any] = {"model": model}
    try:
        fit_run = analyze_job(
            session, llm, embedder, item.user_id, job, model=model, retrieve=retrieve, hints=hints
        )
    except LLMError as exc:
        call |= {"status": exc.kind, "error": str(exc), "pairs": []}
    else:
        analysis = fit_run.analysis
        raw = {m.requirement: m for m in fit_run.parsed.value.matches}
        by_req = {m.requirement_id: m for m in analysis.matches}
        pairs = []
        for i, (row, req) in enumerate(zip(rows, job.requirements, strict=True)):
            match = by_req[req.id]
            raw_match = raw.get(f"R{i + 1}")
            raw_ids = raw_match.evidence_chunk_ids if raw_match else []
            pairs.append(
                {
                    "req_id": row.req_id,
                    "priority": req.priority,
                    "gold": row.level,
                    "predicted": match.level,
                    "raw_level": raw_match.level if raw_match else None,
                    "flags": list(match.flags),
                    "n_raw_citations": len(raw_ids),
                    "n_raw_valid": sum(_shown(label, fit_run.shown_chunk_ids) for label in raw_ids),
                    "cited": [item.id_to_key[cid] for cid in match.evidence_chunk_ids],
                    # Valid raw citations in the model's order, before the validator's cut.
                    "raw_cited": [
                        item.id_to_key[cid]
                        for cid in _chunk_ids(raw_ids)
                        if cid in fit_run.shown_chunk_ids
                    ],
                    # This requirement's own retrieval top-k, best first.
                    "candidates": [item.id_to_key[cid] for cid in fit_run.candidates[req.id]],
                    "gold_keys": list(row.gold_keys),
                    "rationale": match.rationale,
                }
            )
        call |= {
            "status": "ok",
            "score": analysis.overall_score,
            "gold_score": _gold_score(pairs),
            "pairs": pairs,
        }
    # The analysis itself isn't needed; the job stays for the next model/run.
    session.rollback()
    with make_session() as log_session:
        llm_rows = log_session.scalars(
            select(LlmCall).where(LlmCall.id > last_id).order_by(LlmCall.id)
        ).all()
    call["attempt_statuses"] = [r.status for r in llm_rows]
    call["latency_ms"] = sum(r.latency_ms for r in llm_rows)
    call["input_tokens"] = sum(r.input_tokens for r in llm_rows)
    call["output_tokens"] = sum(r.output_tokens for r in llm_rows)
    call["cache_read_tokens"] = sum(r.cache_read_tokens for r in llm_rows)
    call["cost_usd"] = float(sum(r.cost_usd for r in llm_rows))
    return call


def _chunk_ids(labels: list[str]) -> list[int]:
    ids = []
    for label in labels:
        m = _LABEL.match(label.strip().strip("[]"))
        if m and int(m.group(1)) not in ids:
            ids.append(int(m.group(1)))
    return ids


def _shown(label: str, shown: frozenset[int]) -> bool:
    m = _LABEL.match(label.strip().strip("[]"))
    return bool(m) and int(m.group(1)) in shown


def _gold_score(pairs: list[dict], key: str = "gold") -> int:
    """The app's score formula applied to the gold levels (or another level field)."""
    total = sum(PRIORITY_WEIGHTS[p["priority"]] for p in pairs)
    earned = sum(PRIORITY_WEIGHTS[p["priority"]] * LEVEL_POINTS[p[key]] for p in pairs)
    return round(100 * earned / total) if total else 0


def default_out_name(retrieval: str | None = None) -> str:
    """`fit_v4.json` for `match_requirements.v4`; ablations add `_<mode>`."""
    version = match_prompt.VERSION.rsplit(".", 1)[1]
    return f"fit_{version}{f'_{retrieval}' if retrieval else ''}.json"


def _retriever(mode: str) -> Retriever:
    if mode == "full":
        return _full_context
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"unknown retrieval mode {mode!r}")

    def retrieve(session, embedder, user_id, queries):
        return search_many(session, embedder, user_id, queries, mode=mode)

    return retrieve


def _full_context(session: Session, embedder, user_id, queries: list[str]):
    """The no-RAG baseline: every chunk of the profile, in document order, for every query."""
    rows = session.execute(
        select(Chunk, Document.filename, Document.kind)
        .join(Document)
        .where(Chunk.user_id == user_id)
        .order_by(Chunk.document_id, Chunk.id)
    ).all()
    hits = [
        SearchHit(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            filename=filename,
            kind=kind,
            section=chunk.section,
            text=chunk.text,
            score=0.0,
            vector_rank=None,
            keyword_rank=None,
        )
        for chunk, filename, kind in rows
    ]
    return [hits for _ in queries], False


def _agreement(calls: list[dict]) -> dict[str, Any] | None:
    """Run-to-run agreement over the ok calls of one model: same level per pair across runs,
    and the spread of the job score. None when no job ran more than once."""
    by_case: dict[tuple[str, str], list[dict]] = {}
    for c in calls:
        if c["status"] == "ok":
            by_case.setdefault((c["profile"], c["jd_id"]), []).append(c)
    if not any(len(runs) >= 2 for runs in by_case.values()):
        return None
    levels: dict[tuple[str, str, str], list[str]] = {}
    ranges = []
    for (profile, jd_id), runs in by_case.items():
        for c in runs:
            for p in c["pairs"]:
                levels.setdefault((profile, jd_id, p["req_id"]), []).append(p["predicted"])
        if len(runs) >= 2:
            scores = [c["score"] for c in runs]
            ranges.append({"case": f"{profile}/{jd_id}", "min": min(scores), "max": max(scores)})
    agreement = run_agreement(list(levels.values()))
    spreads = [r["max"] - r["min"] for r in ranges]
    flips = [
        {"pair": "/".join(key), "levels": dict(Counter(seen))}
        for key, seen in levels.items()
        if len(set(seen)) > 1
    ]
    return {
        "n_pairs": agreement.n_items,
        "unanimous_rate": _round(agreement.unanimous),
        "modal_agreement": _round(agreement.modal),
        "mean_score_range": _round(statistics.mean(spreads), 2),
        "max_score_range": max(spreads),
        "target_met": agreement.unanimous is not None
        and agreement.unanimous >= AGREEMENT_TARGET
        and statistics.mean(spreads) <= SCORE_RANGE_TARGET,
        "score_ranges": ranges,
        "flips": flips,
    }


def _vote(calls: list[dict], k: int) -> list[dict]:
    """Majority-vote "calls": per job, ok runs in order, grouped k at a time (a short last
    group is dropped). Each pair takes the majority level (ties → partial) and the citations
    of the first run that gave that level (else the union, cut to 3); the score is recomputed
    with the app's formula."""
    by_case: dict[tuple[str, str], list[dict]] = {}
    for c in sorted(calls, key=lambda c: c["run"]):
        if c["status"] == "ok":
            by_case.setdefault((c["profile"], c["jd_id"]), []).append(c)
    voted = []
    for (profile, jd_id), runs in by_case.items():
        for g in range(len(runs) // k):
            group = runs[g * k : (g + 1) * k]
            pairs = []
            for i, base in enumerate(group[0]["pairs"]):
                members = [c["pairs"][i] for c in group]
                level = majority_level([m["predicted"] for m in members])
                source = next((m for m in members if m["predicted"] == level), None)
                cited = (
                    source["cited"]
                    if source
                    else list(dict.fromkeys(k_ for m in members for k_ in m["cited"]))[:3]
                )
                raw = [m["raw_level"] or "none" for m in members]
                pairs.append(
                    (source or base)
                    | {
                        "predicted": level,
                        "raw_level": majority_level(raw),
                        "cited": cited if level != "none" else [],
                        "flags": [] if source else ["vote_tie"],
                    }
                )
            voted.append(
                {
                    "model": group[0]["model"],
                    "status": "ok",
                    "profile": profile,
                    "jd_id": jd_id,
                    "run": g,
                    "score": _gold_score(pairs, key="predicted"),
                    "gold_score": group[0]["gold_score"],
                    "pairs": pairs,
                    "attempt_statuses": [s for c in group for s in c["attempt_statuses"]],
                    "latency_ms": max(c["latency_ms"] for c in group),
                    **{
                        key: sum(c[key] for c in group)
                        for key in ("input_tokens", "output_tokens", "cache_read_tokens")
                    },
                    "cost_usd": sum(c["cost_usd"] for c in group),
                }
            )
    return voted


def _summarize(calls: list[dict]) -> dict[str, Any]:
    n = len(calls)
    ok = [c for c in calls if c["status"] == "ok"]
    first_try = [c for c in ok if "schema_error" not in c["attempt_statuses"]]
    pairs = [p for c in calls for p in c["pairs"]]
    levels = [(p["gold"], p["predicted"]) for p in pairs]
    raw_levels = [(p["gold"], p["raw_level"] or "none") for p in pairs]
    per_class = per_class_prf(levels, LEVELS)
    n_raw = sum(p["n_raw_citations"] for p in pairs)
    # Of the chunks cited for a non-gap, how many are gold evidence for that requirement.
    # Gold lists every relevant chunk, so a miss here is usually a real mis-citation.
    cited = [(k, p["gold_keys"]) for p in pairs if p["predicted"] != "none" for k in p["cited"]]
    matched = [p for p in pairs if p["predicted"] != "none"]
    # Gold chunks the model found, over non-gaps whose gold evidence was retrieved at all.
    findable = [(p, set(p["gold_keys"]) & set(p["candidates"])) for p in matched]
    findable = [(p, gold) for p, gold in findable if gold]
    # A non-gap whose citations are exactly its retrieval list's first n (n >= 2): the model
    # copied the order instead of choosing (what match_requirements.v1 always did).
    copied = [
        p
        for p in matched
        if len(p.get("raw_cited", [])) >= 2
        and p["raw_cited"] == p["candidates"][: len(p["raw_cited"])]
    ]
    # The same in any order: v3 shows the retrieval list sorted by id.
    cited_all = [
        p
        for p in matched
        if len(p.get("raw_cited", [])) >= 2 and set(p["raw_cited"]) == set(p["candidates"])
    ]
    latencies = [c["latency_ms"] for c in calls]
    return {
        "n_calls": n,
        "n_pairs": len(pairs),
        "schema_valid": len(ok) / n if n else None,
        "schema_valid_first_try": len(first_try) / n if n else None,
        "errors": dict(Counter(c["status"] for c in calls if c["status"] != "ok")),
        "accuracy": _round(accuracy(levels)),
        "macro_f1": _round(macro_f1(levels, LEVELS)),
        # Gold "none" predicted as "none".
        "gap_recall": _round(per_class["none"].recall),
        "gap_precision": _round(per_class["none"].precision),
        "per_level": {
            level: {"precision": _round(prf.precision), "recall": _round(prf.recall)}
            for level, prf in per_class.items()
        },
        "confusion": confusion(levels, LEVELS),
        # The model's own levels, before the validator downgrades uncited ones.
        "raw_accuracy": _round(accuracy(raw_levels)),
        "raw_citation_validity": _round(
            sum(p["n_raw_valid"] for p in pairs) / n_raw if n_raw else None
        ),
        "citation_precision_vs_gold": _round(
            sum(k in gold for k, gold in cited) / len(cited) if cited else None
        ),
        "citation_recall_vs_gold": _round(
            statistics.mean(len(set(p["cited"]) & gold) / len(gold) for p, gold in findable)
            if findable
            else None
        ),
        "mean_citations_per_match": _round(
            statistics.mean(len(p["cited"]) for p in matched) if matched else None, 2
        ),
        "candidate_copy_rate": _round(len(copied) / len(matched) if matched else None),
        "cites_all_candidates_rate": _round(len(cited_all) / len(matched) if matched else None),
        "flags": dict(Counter(f.split(":", 1)[0] for p in pairs for f in p["flags"])),
        "score_mae": _round(
            statistics.mean(abs(c["score"] - c["gold_score"]) for c in ok) if ok else None, 2
        ),
        "latency_ms_p50": percentile(latencies, 50),
        "latency_ms_p95": percentile(latencies, 95),
        "mean_input_tokens": _round(statistics.mean(c["input_tokens"] for c in calls)),
        "mean_output_tokens": _round(statistics.mean(c["output_tokens"] for c in calls)),
        "mean_cost_usd": _round(statistics.mean(c["cost_usd"] for c in calls), 6),
        "total_cost_usd": _round(sum(c["cost_usd"] for c in calls), 6),
        "cache_hit_rate": _round(
            sum(c["cache_read_tokens"] for c in calls)
            / (sum(c["input_tokens"] + c["cache_read_tokens"] for c in calls) or 1)
        ),
        "agreement": _agreement(calls),
    }


def _decide(per_model: dict[str, dict]) -> dict[str, Any]:
    """The rule from evals/README.md: gate on schema validity, rank by macro-F1, and within
    F1_TIE_MARGIN of the best prefer lower cost, then lower p50 latency."""
    passed = {m: r for m, r in per_model.items() if r["schema_valid"] == 1.0 and r["macro_f1"]}
    if not passed:
        return {"passed_gate": [], "choice": None}
    best = max(r["macro_f1"] for r in passed.values())
    contenders = [m for m, r in passed.items() if r["macro_f1"] >= best - F1_TIE_MARGIN]
    contenders.sort(key=lambda m: (passed[m]["mean_cost_usd"], passed[m]["latency_ms_p50"]))
    return {
        "passed_gate": sorted(passed),
        "best_macro_f1": best,
        "within_margin": contenders,
        "choice": contenders[0],
    }


def _check_gold_keys(gold: list[GoldRow], ingested: dict[str, IngestedProfile]) -> None:
    missing = sorted(
        f"{row.profile}/{row.jd_id}/{row.req_id}: {key}"
        for row in gold
        for key in row.gold_keys
        if key not in ingested[row.profile].key_to_id
    )
    if missing:
        raise EvalDataError(
            "gold chunk keys not found (profile or chunker changed? re-run `make eval-chunks` "
            "and relabel):\n  " + "\n  ".join(missing)
        )


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


def _make_embedder(fake: bool) -> Embedder:
    if fake:
        from tests.integration.helpers import FakeEmbedder

        return FakeEmbedder()
    try:
        return build_embedder(get_settings())
    except EmbeddingNotConfigured as exc:
        raise SystemExit(f"{exc} Set it in backend/.env, or pass --fake-llm.") from exc


class _GoldClient:
    """Stands in for boto3 in --fake-llm runs: answers each requirement with its gold level,
    citing the gold chunks that were shown (so uncited gold matches exercise the validator)."""

    def __init__(self) -> None:
        self._answers: list[dict[str, Any]] = []

    def expect(self, job: Job, rows: list[GoldRow], item: IngestedProfile) -> None:
        self._answers = [
            {
                "requirement": f"R{i + 1}",
                "level": row.level,
                "rationale": "Gold label.",
                "chunk_ids": [item.key_to_id[k] for k in row.gold_keys],
            }
            for i, row in enumerate(rows)
        ]

    def converse(self, **request: Any) -> dict[str, Any]:
        shown = {int(c) for c in re.findall(r"\[C(\d+)\]", request["system"][0]["text"])}
        matches = [
            {
                "requirement": a["requirement"],
                "level": a["level"],
                "rationale": a["rationale"],
                "evidence_chunk_ids": [f"C{c}" for c in a["chunk_ids"] if c in shown][:5],
            }
            for a in self._answers
        ]
        tool = request["toolConfig"]["toolChoice"]["tool"]["name"]
        return {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "toolUse": {
                                "toolUseId": "fake",
                                "name": tool,
                                "input": {"matches": matches},
                            }
                        }
                    ],
                }
            },
            "stopReason": "tool_use",
            "usage": {"inputTokens": 4000, "outputTokens": 800},
        }


def print_report(report: dict) -> None:
    cfg = report["config"]
    print(
        f"\nprompt {report['prompt_version']} · retrieval {cfg.get('retrieval', 'hybrid')} · "
        f"{len(cfg['cases'])} cases · {report['n_pairs']} pairs {report['gold_levels']} · "
        f"runs {cfg['runs']}\n"
    )
    header = (
        f"{'model':<48} {'valid':>5} {'acc':>5} {'mF1':>5} {'gapR':>5} {'raw':>5} "
        f"{'citV':>5} {'citP':>5} {'citR':>5} {'n/m':>4} {'copy':>5} {'all':>5} {'sMAE':>5} "
        f"{'p50ms':>6} {'in':>6} {'out':>5} {'$/call':>9}"
    )
    print(header)
    for model, r in (report["results"] | report.get("voted", {})).items():
        print(
            f"{model:<48} {_fmt(r['schema_valid'])} {_fmt(r['accuracy'])} "
            f"{_fmt(r['macro_f1'])} {_fmt(r['gap_recall'])} {_fmt(r['raw_accuracy'])} "
            f"{_fmt(r['raw_citation_validity'])} {_fmt(r['citation_precision_vs_gold'])} "
            f"{_fmt(r['citation_recall_vs_gold'])} {r['mean_citations_per_match'] or 0:>4.1f} "
            f"{_fmt(r['candidate_copy_rate'])} {_fmt(r['cites_all_candidates_rate'])} "
            f"{r['score_mae'] if r['score_mae'] is not None else '-':>5} "
            f"{r['latency_ms_p50'] or 0:>6} {r['mean_input_tokens'] or 0:>6.0f} "
            f"{r['mean_output_tokens'] or 0:>5.0f} {r['mean_cost_usd'] or 0:>9.6f}"
        )
        if r["errors"]:
            print(f"{'':<48} errors: {r['errors']}")
        if r["flags"]:
            print(f"{'':<48} validator flags: {r['flags']}")
        if a := r.get("agreement"):
            print(
                f"{'':<48} agreement: unanimous {a['unanimous_rate']} over {a['n_pairs']} pairs, "
                f"modal {a['modal_agreement']}, score range mean {a['mean_score_range']} / "
                f"max {a['max_score_range']} → target {'met' if a['target_met'] else 'NOT met'}"
            )
    decision = report["decision"]
    print(
        f"\ndecision rule → {decision.get('choice')} (within margin: "
        f"{decision.get('within_margin')}, passed gate: {decision.get('passed_gate')})"
    )


def _fmt(value: float | None) -> str:
    return f"{value:>5.2f}" if value is not None else f"{'-':>5}"


if __name__ == "__main__":
    main()
