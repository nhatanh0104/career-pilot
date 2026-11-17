"""Interview-question eval: question yield and coverage, kind mix, grounding (questions that
cite evidence) and citation validity, latency and cost per model.

    cd backend && PYTHONPATH=.. uv run python -m evals.interview --models <id> [<id> ...]

Each (profile, labeled JD) gets a job with the JD text and its **gold** requirements, then goes
through `app.pipelines.interview.start_interview` (the code `POST /jobs/{id}/interviews` runs).
With `--levels gold` (default) the job also gets a fit analysis holding the gold levels, so
requirements are picked gaps first and `none` ones are marked `[gap]` in the prompt, as after
a real analysis; `--levels none` leaves the job unanalyzed (must-haves first in JD order, no
gap marks; what the v1 run measured). There are no human labels for question quality: read
`per_call[].questions` by hand. Answer scoring (weak vs strong answers) is a separate eval.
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
from app.embeddings.voyage import EmbeddingError
from app.llm import LLM, LLMError
from app.llm.bedrock_converse import ConverseBackend, converse_client
from app.llm.pricing import is_priced
from app.llm.prompts import generate_interview_questions
from app.models import FitAnalysis, Job, LlmCall, RequirementMatch
from app.models import Requirement as RequirementRow
from app.pipelines.interview import ROUTE, NoQuestionsError, latest_levels, start_interview
from app.schemas.interviews import DEFAULT_QUESTIONS, MAX_QUESTIONS, MIN_QUESTIONS
from evals.common import (
    DATA,
    DATA_VERSION,
    CachingEmbedder,
    EvalDataError,
    RecordingClient,
    data_hash,
    eval_database,
    find_profiles,
    git_sha,
    ingest_profile,
    load_gold,
    load_jds,
    load_requirements,
    results_path,
)
from evals.fit import _make_embedder
from evals.metrics import percentile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--models",
        nargs="+",
        help="Bedrock model/profile IDs (default: MODEL_INTERVIEW, else MODEL_MAIN)",
    )
    parser.add_argument("--jds", nargs="*", help="JD ids (default: every JD with gold labels)")
    parser.add_argument("--profiles", nargs="*", help="profile names (default: all present)")
    parser.add_argument(
        "--questions",
        type=int,
        default=DEFAULT_QUESTIONS,
        choices=range(MIN_QUESTIONS, MAX_QUESTIONS + 1),
        metavar=f"{{{MIN_QUESTIONS}..{MAX_QUESTIONS}}}",
        help=f"questions per session (default {DEFAULT_QUESTIONS})",
    )
    parser.add_argument("--runs", type=int, default=1, help="runs per (model, profile, JD)")
    parser.add_argument(
        "--levels",
        choices=("gold", "none"),
        default="gold",
        help="give each job a fit analysis with the gold levels (default) or none",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="default: results/interview_questions_<prompt version>[_nolevels].json",
    )
    parser.add_argument(
        "--record",
        type=Path,
        help="save each raw Converse response here (test fixtures; synthetic data only)",
    )
    parser.add_argument(
        "--fake-llm",
        action="store_true",
        help="offline dry run with canned questions and fake embeddings; prints, never writes",
    )
    parser.add_argument(
        "--voyage-rpm",
        type=float,
        help="space Voyage requests to this many per minute (e.g. 3 on the free tier)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    settings = get_settings()
    models = args.models or [m for m in [settings.model_interview or settings.model_main] if m]
    if not models:
        parser.error("pass --models, or set MODEL_INTERVIEW / MODEL_MAIN in backend/.env")

    try:
        report = run(
            models,
            args.jds,
            args.profiles,
            args.questions,
            args.runs,
            args.fake_llm,
            args.record,
            args.voyage_rpm,
            args.levels,
        )
    except EvalDataError as exc:
        raise SystemExit(f"eval data error: {exc}") from exc

    print_report(report)
    if args.fake_llm:
        print("\n--fake-llm: dry run, nothing written.")
        return
    if args.out is None:
        version = generate_interview_questions.VERSION.rsplit(".", 1)[-1]
        suffix = "_nolevels" if args.levels == "none" else ""
        args.out = results_path(f"interview_questions_{version}{suffix}.json")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"\nWrote {args.out}")


def run(
    models: list[str],
    jd_ids: list[str] | None,
    profile_names: list[str] | None,
    question_count: int,
    runs: int,
    fake: bool,
    record_dir: Path | None = None,
    voyage_rpm: float | None = None,
    levels_mode: str = "gold",
) -> dict:
    jds = load_jds()
    requirements = load_requirements(jds)
    gold = load_gold(requirements)
    profiles = find_profiles(profile_names)
    present = {p.name for p in profiles}
    gold = [row for row in gold if row.profile in present]
    if jd_ids:
        gold = [row for row in gold if row.jd_id in jd_ids]
    gold_level = {(row.profile, row.jd_id, row.req_id): row.level for row in gold}
    cases = sorted({(row.profile, row.jd_id) for row in gold})
    if not cases:
        raise EvalDataError("no labeled (profile, JD) pairs for the selection")
    profiles = [p for p in profiles if any(p.name == name for name, _ in cases)]

    if not fake and (unpriced := [m for m in models if not is_priced(m)]):
        raise SystemExit(f"no price in app/llm/pricing.py for {unpriced}; add it first")
    settings = get_settings()
    inner = _make_embedder(fake)
    embedder = CachingEmbedder(inner, min_interval_s=60 / voyage_rpm if voyage_rpm else 0.0)
    calls: list[dict] = []
    try:
        with eval_database() as engine, Session(engine) as session:
            ingested = {p.name: ingest_profile(session, p, embedder) for p in profiles}
            for item in ingested.values():
                if not item.all_embedded:
                    raise EvalDataError(
                        f"{item.profile.name}: not every chunk was embedded (Voyage rate "
                        'limit? retry with a="--voyage-rpm 3")'
                    )
            jobs: dict[tuple[str, str], Job] = {}
            for profile, jd_id in cases:
                jd = jds[jd_id]
                reqs = sorted(
                    (r for (j, _), r in requirements.items() if j == jd_id), key=lambda r: r.req_id
                )
                rows = [
                    RequirementRow(text=r.text, priority=r.priority, category=r.category, ordinal=i)
                    for i, r in enumerate(reqs)
                ]
                job = Job(
                    user_id=ingested[profile].user_id,
                    company=jd.company,
                    title=jd.title,
                    jd_text=(DATA / "jds" / jd.file).read_text(),
                    requirements=rows,
                )
                session.add(job)
                jobs[(profile, jd_id)] = job
                if levels_mode == "gold":
                    session.flush()
                    levels = {
                        row.id: gold_level.get((profile, jd_id, r.req_id))
                        for row, r in zip(rows, reqs, strict=True)
                    }
                    session.add(_gold_analysis(job, levels))
            session.commit()
            # Embed every requirement query once, up front (a superset of what each session
            # picks), so a Voyage failure stops the run instead of degrading it.
            queries = [r.text for job in jobs.values() for r in job.requirements]
            try:
                embedder.prefetch_queries(queries)
            except EmbeddingError as exc:
                raise EvalDataError(
                    f'query embedding failed: {exc} (rate limit? retry with a="--voyage-rpm 3")'
                ) from exc

            make_session = sessionmaker(engine, expire_on_commit=False)
            for model in models:
                client: Any = (
                    _FakeClient()
                    if fake
                    else converse_client(settings.aws_region, settings.llm_timeout_s)
                )
                if record_dir:
                    client = RecordingClient(client, record_dir, model)
                llm = LLM(ConverseBackend(client), settings, make_session)
                for (profile, jd_id), job in jobs.items():
                    for run_index in range(runs):
                        if record_dir:
                            client.start(f"interview_questions-{profile}-{jd_id}", run_index)
                        call = _run_one(
                            session, llm, embedder, make_session, model, job, question_count
                        )
                        calls.append(call | {"profile": profile, "jd_id": jd_id, "run": run_index})
                        print(f"  {model} {profile} {jd_id} run {run_index}: {call['status']}")
    finally:
        close = getattr(inner, "close", None)
        if close:
            close()

    return {
        "eval": "interview_questions",
        "version": generate_interview_questions.VERSION.rsplit(".", 1)[-1],
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "data_hash": data_hash(),
        "data_version": DATA_VERSION,
        "prompt_version": generate_interview_questions.VERSION,
        "config": {
            "models": models,
            "cases": [f"{p}/{j}" for p, j in cases],
            "questions": question_count,
            "runs": runs,
            "requirements": "gold",
            "fit_analysis": (
                "gold levels (gaps first, `none` marked [gap])"
                if levels_mode == "gold"
                else "none (must-haves first, JD order)"
            ),
            "embedding_model": "fake-bag-of-words" if fake else settings.voyage_model,
            "fake_llm": fake,
        },
        "results": {m: _summarize([c for c in calls if c["model"] == m]) for m in models},
        "per_call": calls,
    }


def _gold_analysis(job: Job, levels: dict[int, str | None]) -> FitAnalysis:
    """A stand-in fit analysis holding the gold levels (unlabeled requirements are left out,
    which `select_requirements` treats like an unanalyzed one)."""
    return FitAnalysis(
        job_id=job.id,
        user_id=job.user_id,
        overall_score=0,
        model="gold",
        prompt_version="gold",
        matches=[
            RequirementMatch(requirement_id=req_id, level=level, rationale="gold label")
            for req_id, level in levels.items()
            if level
        ],
    )


# Openers the v2 prompt bans: they ask for a summary of experience, not a situation or a how/why.
GENERIC_OPENER = re.compile(
    r"\b(what (experience|projects?) (do|have) you|can you (describe|tell me about) your "
    r"experience|describe your experience|have you (ever )?worked)\b",
    re.IGNORECASE,
)
# A gap question that presupposes the missing experience (the jd05 v1 failure): it asks for a
# past situation or for "your experience" instead of an approach. Rough regex, read by hand too.
PRESUPPOSES = re.compile(
    # "Walk me through how you would…" is an approach question (v5 run), so only a past one counts.
    r"\b(tell me about a time|walk me through(?! how (you'?d|you would|would you))"
    r"|describe a (situation|time|project)|how have you"
    r"|you've (worked|used|built|applied|managed|led)|in your (previous|past) roles?)\b",
    re.IGNORECASE,
)


def _presupposes(question: str) -> bool:
    return bool(PRESUPPOSES.search(question) or GENERIC_OPENER.search(question))


def _run_one(
    session: Session,
    llm: LLM,
    embedder,
    make_session,
    model: str,
    job: Job,
    question_count: int,
) -> dict[str, Any]:
    with make_session() as log_session:
        last_id = log_session.scalar(select(LlmCall.id).order_by(LlmCall.id.desc()).limit(1)) or 0
    call: dict[str, Any] = {"model": model}
    by_id = {r.id: r for r in job.requirements}
    levels = latest_levels(session, job.user_id, job.id)
    try:
        run = start_interview(session, llm, embedder, job.user_id, job, question_count, model=model)
    except LLMError as exc:
        call |= {"status": exc.kind, "error": str(exc), "questions": []}
    except NoQuestionsError as exc:
        call |= {"status": "no_questions", "error": str(exc), "questions": []}
    else:
        raw = run.parsed.value.questions
        call |= {
            "status": "ok",
            "degraded": run.session.degraded,
            "n_picked": len(run.picked),
            "n_raw_questions": len(raw),
            "n_raw_citations": sum(len(q.evidence_chunk_ids) for q in raw),
            "questions": [
                {
                    "requirement": by_id[q.requirement_id].text,
                    "priority": by_id[q.requirement_id].priority,
                    "level": levels.get(q.requirement_id),
                    "kind": q.kind,
                    "question": q.question,
                    "rubric_hints": q.rubric_hints,
                    "n_cited": len(q.evidence_chunk_ids),
                    "flags": q.flags,
                }
                for q in run.questions
            ],
        }
    session.rollback()
    with make_session() as log_session:
        rows = log_session.scalars(
            select(LlmCall).where(LlmCall.id > last_id, LlmCall.route == ROUTE).order_by(LlmCall.id)
        ).all()
    call["attempt_statuses"] = [r.status for r in rows]
    call["latency_ms"] = sum(r.latency_ms for r in rows)
    call["cost_usd"] = float(sum(r.cost_usd for r in rows))
    call["input_tokens"] = sum(r.input_tokens for r in rows)
    call["output_tokens"] = sum(r.output_tokens for r in rows)
    return call


def _summarize(calls: list[dict]) -> dict[str, Any]:
    n = len(calls)
    ok = [c for c in calls if c["status"] == "ok"]
    questions = [q for c in ok for q in c["questions"]]
    attempts = [s for c in calls for s in c["attempt_statuses"]]
    n_picked = sum(c["n_picked"] for c in ok)
    n_raw = sum(c["n_raw_citations"] for c in ok)
    n_invalid = sum(f.startswith("invalid_citation") for q in questions for f in q["flags"])
    latencies = [c["latency_ms"] for c in calls]
    gaps = [q for q in questions if q.get("level") == "none"]
    return {
        "n_calls": n,
        "ok_rate": _round(len(ok) / n if n else None),
        "errors": dict(Counter(c["status"] for c in calls if c["status"] != "ok")),
        # API attempts whose output validated (first try or after the schema retry).
        "schema_valid_rate": _round(attempts.count("ok") / len(attempts) if attempts else None),
        "n_degraded": sum(bool(c.get("degraded")) for c in ok),
        "n_questions": len(questions),
        # Picked requirements that got a usable question.
        "coverage": _round(len(questions) / n_picked if n_picked else None),
        "kinds": dict(Counter(q["kind"] for q in questions)),
        # Questions that refer to the candidate's own work (cite at least one excerpt).
        "grounded_rate": _round(
            sum(q["n_cited"] > 0 for q in questions) / len(questions) if questions else None
        ),
        "mean_hints": _round(
            statistics.mean(len(q["rubric_hints"]) for q in questions) if questions else None, 2
        ),
        # Rough multi-part check: more than one question mark.
        "multi_question_rate": _round(
            sum(q["question"].count("?") > 1 for q in questions) / len(questions)
            if questions
            else None
        ),
        # Banned "what experience do you have"-style openers (rough regex).
        "generic_opener_rate": _round(
            sum(bool(GENERIC_OPENER.search(q["question"])) for q in questions) / len(questions)
            if questions
            else None
        ),
        # Questions on gold-`none` requirements, and how many of them still ask for a past
        # situation (presupposing the missing experience).
        "n_gap_questions": len(gaps),
        "gap_presupposes_rate": _round(
            sum(_presupposes(q["question"]) for q in gaps) / len(gaps) if gaps else None
        ),
        # v4 asks for at most 35 words and a behavioral minimum (2 per session of 4+).
        "mean_words": _round(
            statistics.mean(len(q["question"].split()) for q in questions) if questions else None,
            1,
        ),
        "over_35_words_rate": _round(
            sum(len(q["question"].split()) > 35 for q in questions) / len(questions)
            if questions
            else None
        ),
        # v5: questions whose kind differs from the one code assigned.
        "kind_mismatch_rate": _round(
            sum("kind_mismatch" in q["flags"] for q in questions) / len(questions)
            if questions
            else None
        ),
        "sessions_under_2_behavioral": sum(
            sum(q["kind"] == "behavioral" for q in c["questions"]) < 2 for c in ok
        ),
        "raw_citation_validity": _round(1 - n_invalid / n_raw if n_raw else None),
        "flags": dict(Counter(f.split(":", 1)[0] for q in questions for f in q["flags"])),
        "latency_ms_p50": percentile(latencies, 50),
        "latency_ms_p95": percentile(latencies, 95),
        "mean_cost_usd": _round(statistics.mean(c["cost_usd"] for c in calls), 6)
        if calls
        else None,
        "total_cost_usd": _round(sum(c["cost_usd"] for c in calls), 6),
    }


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


class _FakeClient:
    """Stands in for boto3 in --fake-llm runs: one technical question per listed requirement,
    citing the first shown chunk."""

    def converse(self, **request: Any) -> dict[str, Any]:
        tool = request["toolConfig"]["toolChoice"]["tool"]["name"]
        user = " ".join(b.get("text", "") for b in request["messages"][0]["content"])
        system = " ".join(b.get("text", "") for b in request["system"])
        listed = re.findall(r"^(R\d+) \[\w+\] \[(behavioral|technical)\]", user, flags=re.MULTILINE)
        shown = re.findall(r"\[C(\d+)\]", system)
        tool_input = {
            "questions": [
                {
                    "requirement": label,
                    "kind": kind,
                    "question": f"Fake question about {label}?",
                    "rubric_hints": ["Fake hint."],
                    "evidence_chunk_ids": [f"C{shown[0]}"] if shown else [],
                }
                for label, kind in listed
            ]
        }
        return {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"toolUse": {"toolUseId": "fake", "name": tool, "input": tool_input}}
                    ],
                }
            },
            "stopReason": "tool_use",
            "usage": {"inputTokens": 2500, "outputTokens": 500},
        }


def print_report(report: dict) -> None:
    cfg = report["config"]
    print(
        f"\nprompt {report['prompt_version']} · {len(cfg['cases'])} cases · "
        f"{cfg['questions']} questions · runs {cfg['runs']}\n"
    )
    print(
        f"{'model':<34} {'ok':>4} {'valid':>5} {'qs':>4} {'cov':>5} {'grnd':>5} {'multi':>5} "
        f"{'citV':>5} {'gener':>5} {'gapP':>5} {'p50ms':>6} {'$/session':>9}  kinds"
    )
    for model, r in report["results"].items():
        print(
            f"{model:<34} {_fmt(r['ok_rate'], 4)} {_fmt(r['schema_valid_rate'])} "
            f"{r['n_questions']:>4} {_fmt(r['coverage'])} {_fmt(r['grounded_rate'])} "
            f"{_fmt(r['multi_question_rate'])} {_fmt(r['raw_citation_validity'])} "
            f"{_fmt(r['generic_opener_rate'])} {_fmt(r['gap_presupposes_rate'])} "
            f"{r['latency_ms_p50'] or 0:>6} {r['mean_cost_usd'] or 0:>9.6f}  {r['kinds']}"
        )
        if r["errors"]:
            print(f"{'':<34} errors: {r['errors']}")
        if r["flags"]:
            print(f"{'':<34} flags: {r['flags']}")
        print(
            f"{'':<34} words {r['mean_words']} (>35: {_fmt(r['over_35_words_rate'])}) · "
            f"sessions with <2 behavioral: {r['sessions_under_2_behavioral']} · "
            f"kind mismatch: {_fmt(r['kind_mismatch_rate'])} · "
            f"gap questions: {r['n_gap_questions']} · p95 {r['latency_ms_p95']} ms"
        )


def _fmt(value: float | None, width: int = 5) -> str:
    return f"{value:>{width}.2f}" if value is not None else f"{'-':>{width}}"


if __name__ == "__main__":
    main()
