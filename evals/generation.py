"""Generation eval (cover letter, résumé suggestions): claim counts per verifier verdict,
citation validity, validator flags, latency and cost per model.

    cd backend && PYTHONPATH=.. uv run python -m evals.generation --models <id> [<id> ...]

Each (profile, labeled JD) gets a job with the JD text and its **gold** requirements, then goes
through `app.pipelines.generation.generate_document` (the code `POST /jobs/{id}/generated`
runs) for each kind. There are no human claim labels yet (D16), so this measures what the
verifier says, not whether it is right: the judge-vs-human agreement comes later.
"""

import argparse
import json
import logging
import re
import statistics
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.embeddings.voyage import EmbeddingError
from app.llm import LLM, LLMError
from app.llm.bedrock_converse import ConverseBackend, converse_client
from app.llm.pricing import is_priced
from app.llm.prompts import verify_claims
from app.models import Job, LlmCall
from app.models import Requirement as RequirementRow
from app.pipelines.generation import PROMPTS, ROUTES, VERIFY_ROUTE, generate_document
from app.schemas.generation import ClaimVerdict, GeneratedKind
from evals.common import (
    DATA,
    DATA_VERSION,
    CachingEmbedder,
    EvalDataError,
    IngestedProfile,
    RecordingClient,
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
from evals.fit import _make_embedder
from evals.metrics import percentile

KINDS: tuple[GeneratedKind, ...] = get_args(GeneratedKind)
VERDICTS: tuple[ClaimVerdict, ...] = get_args(ClaimVerdict)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--models", nargs="+", help="Bedrock model/profile IDs (default: MODEL_MAIN from settings)"
    )
    parser.add_argument("--verifier", help="verifier model (default: MODEL_JUDGE, else the model)")
    parser.add_argument("--kinds", nargs="*", choices=KINDS, help="default: both")
    parser.add_argument("--jds", nargs="*", help="JD ids (default: every JD with gold labels)")
    parser.add_argument("--profiles", nargs="*", help="profile names (default: all present)")
    parser.add_argument("--runs", type=int, default=1, help="runs per (model, kind, profile, JD)")
    parser.add_argument("--out", type=Path, default=results_path("generation_v1.json"))
    parser.add_argument(
        "--record",
        type=Path,
        help="save each raw Converse response here (test fixtures; synthetic data only)",
    )
    parser.add_argument(
        "--fake-llm",
        action="store_true",
        help="offline dry run with canned claims and fake embeddings; prints, never writes",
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

    try:
        report = run(
            models,
            args.verifier,
            tuple(args.kinds or KINDS),
            args.jds,
            args.profiles,
            args.runs,
            args.fake_llm,
            args.record,
            args.voyage_rpm,
        )
    except EvalDataError as exc:
        raise SystemExit(f"eval data error: {exc}") from exc

    print_report(report)
    if args.fake_llm:
        print("\n--fake-llm: dry run, nothing written.")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"\nWrote {args.out}")


def run(
    models: list[str],
    verifier: str | None,
    kinds: tuple[GeneratedKind, ...],
    jd_ids: list[str] | None,
    profile_names: list[str] | None,
    runs: int,
    fake: bool,
    record_dir: Path | None = None,
    voyage_rpm: float | None = None,
) -> dict:
    jds = load_jds()
    requirements = load_requirements(jds)
    gold = load_gold(requirements)
    profiles = find_profiles(profile_names)
    present = {p.name for p in profiles}
    gold = [row for row in gold if row.profile in present]
    if jd_ids:
        gold = [row for row in gold if row.jd_id in jd_ids]
    cases = sorted({(row.profile, row.jd_id) for row in gold})
    if not cases:
        raise EvalDataError("no labeled (profile, JD) pairs for the selection")
    profiles = [p for p in profiles if any(p.name == name for name, _ in cases)]

    checked = [*models, *([verifier] if verifier else [])]
    if not fake and (unpriced := [m for m in checked if not is_priced(m)]):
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
                    raise EvalDataError(
                        f"{item.profile.name}: not every chunk was embedded (Voyage rate "
                        'limit? retry with a="--voyage-rpm 3")'
                    )
            jobs: dict[tuple[str, str], Job] = {}
            # Gold req_id per requirement ordinal, to map a claim's requirement back.
            req_ids: dict[tuple[str, str], list[str]] = {}
            for profile, jd_id in cases:
                jd = jds[jd_id]
                reqs = sorted(
                    (r for (j, _), r in requirements.items() if j == jd_id), key=lambda r: r.req_id
                )
                job = Job(
                    user_id=ingested[profile].user_id,
                    company=jd.company,
                    title=jd.title,
                    jd_text=(DATA / "jds" / jd.file).read_text(),
                    requirements=[
                        RequirementRow(
                            text=r.text, priority=r.priority, category=r.category, ordinal=i
                        )
                        for i, r in enumerate(reqs)
                    ],
                )
                session.add(job)
                jobs[(profile, jd_id)] = job
                req_ids[(profile, jd_id)] = [r.req_id for r in reqs]
            session.commit()
            # Embed every requirement query once, up front, so each kind and model sees the
            # same retrieval and a Voyage failure stops the run instead of degrading it.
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
                for kind in kinds:
                    for (profile, jd_id), job in jobs.items():
                        for run_index in range(runs):
                            if record_dir:
                                client.start(f"{kind}-{profile}-{jd_id}", run_index)
                            call = _run_one(
                                session,
                                llm,
                                embedder,
                                make_session,
                                model,
                                verifier,
                                kind,
                                job,
                                ingested[profile],
                                req_ids[(profile, jd_id)],
                            )
                            calls.append(
                                call
                                | {
                                    "kind": kind,
                                    "profile": profile,
                                    "jd_id": jd_id,
                                    "run": run_index,
                                }
                            )
                            print(
                                f"  {model} {kind} {profile} {jd_id} "
                                f"run {run_index}: {call['status']}"
                            )
    finally:
        close = getattr(inner, "close", None)
        if close:
            close()

    results = {
        model: {
            kind: _summarize([c for c in calls if c["model"] == model and c["kind"] == kind])
            for kind in kinds
        }
        for model in models
    }
    return {
        "eval": "generation",
        "version": "v1",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "data_hash": data_hash(),
        "data_version": DATA_VERSION,
        "prompt_versions": {
            **{kind: PROMPTS[kind].VERSION for kind in kinds},
            "verify": verify_claims.VERSION,
        },
        "config": {
            "models": models,
            "verifier": verifier or settings.model_judge or "(same as model)",
            "kinds": list(kinds),
            "cases": [f"{p}/{j}" for p, j in cases],
            "runs": runs,
            "requirements": "gold",
            "embedding_model": "fake-bag-of-words" if fake else settings.voyage_model,
            "fake_llm": fake,
        },
        "results": results,
        "per_call": calls,
    }


def _run_one(
    session: Session,
    llm: LLM,
    embedder,
    make_session,
    model: str,
    verifier: str | None,
    kind: GeneratedKind,
    job: Job,
    item: IngestedProfile,
    req_ids: list[str],
) -> dict[str, Any]:
    with make_session() as log_session:
        last_id = log_session.scalar(select(LlmCall.id).order_by(LlmCall.id.desc()).limit(1)) or 0
    call: dict[str, Any] = {"model": model}
    try:
        gen = generate_document(
            session, llm, embedder, job.user_id, job, kind, model=model, verifier_model=verifier
        )
    except LLMError as exc:
        call |= {"status": exc.kind, "error": str(exc), "claims": []}
    else:
        raw = gen.generated.value.claims
        gold_req = {req.id: req_ids[req.ordinal] for req in job.requirements}
        call |= {
            "status": "ok",
            "degraded": gen.doc.degraded,
            "verifier_model": gen.verified.model,
            "n_raw_citations": sum(len(c.evidence_chunk_ids) for c in raw),
            "claims": [
                {
                    "text": c.text,
                    "paragraph": c.paragraph,
                    "verdict": c.verdict,
                    "reason": c.reason,
                    "n_cited": len(c.evidence_chunk_ids),
                    # Stable chunk keys and the gold req_id, so claims can be frozen and
                    # labeled (evals/labeling.py claims).
                    "cited": [item.id_to_key[cid] for cid in c.evidence_chunk_ids],
                    "requirement": gold_req.get(c.requirement_id),
                    "flags": c.flags,
                }
                for c in gen.claims
            ],
        }
    session.rollback()
    with make_session() as log_session:
        rows = log_session.scalars(
            select(LlmCall).where(LlmCall.id > last_id).order_by(LlmCall.id)
        ).all()
    call["attempt_statuses"] = [f"{r.route}:{r.status}" for r in rows]
    for route in (ROUTES[kind], VERIFY_ROUTE):
        mine = [r for r in rows if r.route == route]
        prefix = "verify" if route == VERIFY_ROUTE else "generate"
        call[f"{prefix}_latency_ms"] = sum(r.latency_ms for r in mine)
        call[f"{prefix}_cost_usd"] = float(sum(r.cost_usd for r in mine))
        call[f"{prefix}_input_tokens"] = sum(r.input_tokens for r in mine)
        call[f"{prefix}_output_tokens"] = sum(r.output_tokens for r in mine)
    call["latency_ms"] = call["generate_latency_ms"] + call["verify_latency_ms"]
    call["cost_usd"] = call["generate_cost_usd"] + call["verify_cost_usd"]
    return call


def _summarize(calls: list[dict]) -> dict[str, Any]:
    n = len(calls)
    ok = [c for c in calls if c["status"] == "ok"]
    claims = [cl for c in ok for cl in c["claims"]]
    verdicts = Counter(cl["verdict"] for cl in claims)
    # Claims that state something about the candidate: the ones that can be wrong.
    factual = [cl for cl in claims if cl["verdict"] != "no_claim"]
    n_raw = sum(c["n_raw_citations"] for c in ok)
    n_invalid = sum(f.startswith("invalid_citation") for cl in claims for f in cl["flags"])
    latencies = [c["latency_ms"] for c in calls]
    return {
        "n_calls": n,
        "ok_rate": _round(len(ok) / n if n else None),
        "errors": dict(Counter(c["status"] for c in calls if c["status"] != "ok")),
        # Retrieval fell back to keyword-only; should be 0 (the run aborts on Voyage errors).
        "n_degraded": sum(bool(c.get("degraded")) for c in ok),
        "n_claims": len(claims),
        "mean_claims_per_doc": _round(len(claims) / len(ok) if ok else None, 2),
        "verdicts": {v: verdicts.get(v, 0) for v in VERDICTS},
        # Share of factual claims the verifier flagged (unsupported) or qualified (partial).
        "unsupported_rate": _round(verdicts["unsupported"] / len(factual) if factual else None),
        "partial_rate": _round(verdicts["partial"] / len(factual) if factual else None),
        "uncited_factual_rate": _round(
            sum(cl["n_cited"] == 0 for cl in factual) / len(factual) if factual else None
        ),
        "raw_citation_validity": _round(1 - n_invalid / n_raw if n_raw else None),
        "flags": dict(Counter(f.split(":", 1)[0] for cl in claims for f in cl["flags"])),
        "latency_ms_p50": percentile(latencies, 50),
        "latency_ms_p95": percentile(latencies, 95),
        "generate_latency_ms_p50": percentile([c["generate_latency_ms"] for c in calls], 50),
        "verify_latency_ms_p50": percentile([c["verify_latency_ms"] for c in calls], 50),
        "mean_cost_usd": _round(statistics.mean(c["cost_usd"] for c in calls), 6)
        if calls
        else None,
        "total_cost_usd": _round(sum(c["cost_usd"] for c in calls), 6),
    }


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


class _FakeClient:
    """Stands in for boto3 in --fake-llm runs: the writer cites the first shown chunk for
    every sentence but the first (a greeting with no citation); the verifier calls the
    greeting `no_claim` and everything else `supported`."""

    def converse(self, **request: Any) -> dict[str, Any]:
        tool = request["toolConfig"]["toolChoice"]["tool"]["name"]
        user = request["messages"][0]["content"]
        text = " ".join(b.get("text", "") for b in user) + " ".join(
            b.get("text", "") for b in request["system"]
        )
        labels = re.findall(r"^(K\d+):", text, flags=re.MULTILINE)
        if labels:
            tool_input = {
                "verdicts": [
                    {
                        "claim": label,
                        "verdict": "no_claim" if i == 0 else "supported",
                        "reason": "Fake.",
                    }
                    for i, label in enumerate(labels)
                ]
            }
        else:
            shown = re.findall(r"\[C(\d+)\]", text)
            tool_input = {
                "claims": [
                    {"text": "Dear hiring team,", "evidence_chunk_ids": [], "paragraph": 0},
                    *(
                        {
                            "text": f"Fake claim {i}.",
                            "evidence_chunk_ids": [f"C{shown[0]}"] if shown else [],
                            "requirement": "R1",
                            "paragraph": 1,
                        }
                        for i in range(3)
                    ),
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
            "usage": {"inputTokens": 3000, "outputTokens": 600},
        }


def print_report(report: dict) -> None:
    cfg = report["config"]
    print(
        f"\nprompts {report['prompt_versions']} · {len(cfg['cases'])} cases · runs {cfg['runs']}"
        f" · verifier {cfg['verifier']}\n"
    )
    print(
        f"{'model':<34} {'kind':<19} {'ok':>4} {'claims':>6} {'sup':>4} {'part':>4} "
        f"{'unsup':>5} {'none':>4} {'unsR':>5} {'citV':>5} {'p50ms':>6} {'$/doc':>9}"
    )
    for model, per_kind in report["results"].items():
        for kind, r in per_kind.items():
            v = r["verdicts"]
            print(
                f"{model:<34} {kind:<19} {_fmt(r['ok_rate'], 4)} {r['n_claims']:>6} "
                f"{v['supported']:>4} {v['partial']:>4} {v['unsupported']:>5} "
                f"{v['no_claim']:>4} {_fmt(r['unsupported_rate'])} "
                f"{_fmt(r['raw_citation_validity'])} {r['latency_ms_p50'] or 0:>6} "
                f"{r['mean_cost_usd'] or 0:>9.6f}"
            )
            if r["errors"]:
                print(f"{'':<34} errors: {r['errors']}")
            if r["flags"]:
                print(f"{'':<34} flags: {r['flags']}")


def _fmt(value: float | None, width: int = 5) -> str:
    return f"{value:>{width}.2f}" if value is not None else f"{'-':>{width}}"


if __name__ == "__main__":
    main()
