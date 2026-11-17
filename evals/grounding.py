"""Grounding eval (judge calibration): the claim verifier against 30 hand-labeled claims.

    cd backend && PYTHONPATH=.. uv run python -m evals.grounding --models <judge id> [...]

The claims in `data/gold/claims.csv` are frozen writer output (text + cited chunk keys,
sampled by `evals.labeling claims`). Only the verifier runs here: claims are grouped by the
letter they came from (one verifier call per letter, as in production), each judged against
only its own cited excerpts with `verify_claims`, then `apply_verdicts` applies the app's
rules (no valid citation → `unsupported` + `uncited`). So any judge model or prompt version
can be compared on the same claims. No Voyage calls: chunks are stored without embeddings.

Human `label` uses the verifier's own verdict definitions; `in_profile` says whether the claim
is true of the candidate at all (whole profile), separating miscitation from fabrication.
"""

import argparse
import json
import logging
import statistics
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.llm import LLM, LLMError
from app.llm.bedrock_converse import ConverseBackend, converse_client
from app.llm.pricing import is_priced
from app.llm.prompts import verify_claims
from app.llm.prompts.common import Evidence
from app.models import LlmCall
from app.pipelines.generation import (
    MAX_OUTPUT_TOKENS,
    VERIFY_ROUTE,
    ValidatedClaim,
    apply_verdicts,
    claim_label,
)
from app.schemas.generation import ClaimVerdicts
from evals.common import (
    BUCKETS,
    CLAIM_LABELS,
    DATA_VERSION,
    EvalDataError,
    GoldClaim,
    data_hash,
    eval_database,
    find_profiles,
    git_sha,
    ingest_profile,
    load_claims,
    load_jds,
    load_requirements,
    results_path,
)
from evals.generation import _FakeClient
from evals.metrics import accuracy, cohen_kappa, confusion, percentile

# What the UI presents as fact vs flags. `no_claim` needs no evidence, so it's "ok".
OK = frozenset({"supported", "no_claim"})
BINARY = ("ok", "flag")
# Targets (proposed 2026-11-06, before any v1 run; see evals/README.md).
TARGETS = {
    "binary_agreement": (">=", 0.85),
    "binary_kappa": (">=", 0.6),
    "false_pass_rate": ("<=", 0.10),
    "unsupported_after_verifier": ("<=", 0.05),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--models", nargs="+", help="judge model IDs (default: MODEL_JUDGE, else MODEL_MAIN)"
    )
    parser.add_argument("--runs", type=int, default=1, help="verifier runs per claim")
    parser.add_argument("--out", type=Path, default=results_path("grounding_v1.json"))
    parser.add_argument(
        "--fake-llm",
        action="store_true",
        help="offline dry run (every claim 'supported' but each letter's first); prints only",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    settings = get_settings()
    models = args.models or [m for m in [settings.model_judge or settings.model_main] if m]
    if not models:
        parser.error("pass --models, or set MODEL_JUDGE / MODEL_MAIN in backend/.env")
    try:
        report = run(models, args.runs, args.fake_llm)
    except EvalDataError as exc:
        raise SystemExit(f"eval data error: {exc}") from exc
    print_report(report)
    if args.fake_llm:
        print("\n--fake-llm: dry run, nothing written.")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"\nWrote {args.out}")


def run(models: list[str], runs: int, fake: bool) -> dict:
    jds = load_jds()
    requirements = load_requirements(jds)
    claims = load_claims(jds, requirements)
    if not claims:
        raise EvalDataError("no labeled claims in data/gold/claims.csv (evals.labeling claims)")
    if not fake and (unpriced := [m for m in models if not is_priced(m)]):
        raise SystemExit(f"no price in app/llm/pricing.py for {unpriced}; add it first")
    settings = get_settings()
    docs: dict[str, list[GoldClaim]] = defaultdict(list)
    for claim in claims:
        docs[claim.doc].append(claim)

    records: list[dict] = []
    calls: list[dict] = []
    profiles = find_profiles(sorted({c.profile for c in claims}))
    with eval_database() as engine, Session(engine) as session:
        ingested = {p.name: ingest_profile(session, p, embedder=None) for p in profiles}
        evidence = {
            name: {row["key"]: row for row in item.chunks} for name, item in ingested.items()
        }
        missing = [
            f"{c.claim_id}: {k}"
            for c in claims
            for k in c.evidence_keys
            if k not in ingested[c.profile].key_to_id
        ]
        if missing:
            raise EvalDataError("claim evidence keys not found:\n  " + "\n  ".join(missing))

        make_session = sessionmaker(engine, expire_on_commit=False)
        for model in models:
            client: Any = (
                _FakeClient()
                if fake
                else converse_client(settings.aws_region, settings.llm_timeout_s)
            )
            llm = LLM(ConverseBackend(client), settings, make_session)
            for run_index in range(runs):
                for doc, group in docs.items():
                    item = ingested[group[0].profile]
                    call, verdicts = _verify(
                        llm, make_session, model, item, evidence[item.profile.name], group
                    )
                    calls.append(call | {"doc": doc, "run": run_index})
                    for claim, (raw, final) in zip(group, verdicts, strict=True):
                        records.append(
                            {
                                "model": model,
                                "run": run_index,
                                "claim_id": claim.claim_id,
                                "jd_id": claim.jd_id,
                                "bucket": claim.bucket,
                                "human": claim.label,
                                "in_profile": claim.in_profile,
                                "raw_verdict": raw,
                                **final,
                            }
                        )
                    print(f"  {model} {doc} run {run_index}: {call['status']}")

    return {
        "eval": "grounding",
        "version": "v1",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "data_hash": data_hash(),
        "data_version": DATA_VERSION,
        "prompt_version": verify_claims.VERSION,
        "config": {
            "models": models,
            "runs": runs,
            "n_claims": len(claims),
            "n_docs": len(docs),
            "writer": sorted({f"{c.writer_model} · {c.writer_prompt_version}" for c in claims}),
            "sample": "stratified: equal claims per JD bucket, independent of verdicts",
            "fake_llm": fake,
        },
        "human_labels": dict(Counter(c.label for c in claims)),
        "targets": {k: f"{op} {v}" for k, (op, v) in TARGETS.items()},
        "results": {
            model: _summarize(
                [r for r in records if r["model"] == model],
                [c for c in calls if c["model"] == model],
            )
            for model in models
        },
        "per_claim": records,
        "per_call": calls,
    }


def _verify(
    llm: LLM,
    make_session,
    model: str,
    item,
    chunks: dict[str, dict],
    group: list[GoldClaim],
) -> tuple[dict, list[tuple[str | None, dict]]]:
    """One verifier call for one letter's sampled claims → (call stats, per claim (raw
    verdict, final verdict after the app's rules))."""
    with make_session() as log_session:
        last_id = log_session.scalar(select(LlmCall.id).order_by(LlmCall.id.desc()).limit(1)) or 0
    validated = [
        ValidatedClaim(c.text, c.paragraph, None, [item.key_to_id[k] for k in c.evidence_keys])
        for c in group
    ]

    def ev(key: str) -> Evidence:
        row = chunks[key]
        return Evidence(item.key_to_id[key], row["filename"], row["section"], row["text"])

    prompt = verify_claims.build(
        [
            verify_claims.ClaimInput(claim_label(i), c.text, [ev(k) for k in c.evidence_keys])
            for i, c in enumerate(group)
        ]
    )
    call: dict[str, Any] = {"model": model}
    try:
        verified = llm.parse(
            ClaimVerdicts,
            route=VERIFY_ROUTE,
            prompt=prompt,
            user_id=item.user_id,
            model=model,
            max_tokens=MAX_OUTPUT_TOKENS,
        )
    except LLMError as exc:
        call |= {"status": exc.kind, "error": str(exc)}
        out = [(None, {"verdict": None, "flags": [], "reason": ""}) for _ in group]
    else:
        raw: dict[str, str] = {}
        for entry in verified.value.verdicts:
            raw.setdefault(entry.claim, entry.verdict)
        apply_verdicts(validated, verified.value)
        call["status"] = "ok"
        out = [
            (
                raw.get(claim_label(i)),
                {"verdict": c.verdict, "flags": c.flags, "reason": c.reason},
            )
            for i, c in enumerate(validated)
        ]
    with make_session() as log_session:
        rows = log_session.scalars(
            select(LlmCall).where(LlmCall.id > last_id).order_by(LlmCall.id)
        ).all()
    call["attempt_statuses"] = [r.status for r in rows]
    call["latency_ms"] = sum(r.latency_ms for r in rows)
    call["cost_usd"] = float(sum(r.cost_usd for r in rows))
    return call, out


def _binary(label: str) -> str:
    return "ok" if label in OK else "flag"


def _agreement(records: list[dict]) -> dict[str, Any]:
    four = [(r["human"], r["verdict"]) for r in records]
    raw = [(r["human"], r["raw_verdict"] or "unsupported") for r in records]
    two = [(_binary(h), _binary(j)) for h, j in four]
    human_flag = [r for r in records if _binary(r["human"]) == "flag"]
    human_ok = [r for r in records if _binary(r["human"]) == "ok"]
    passed = [r for r in records if r["verdict"] == "supported"]
    factual = [r for r in records if r["human"] != "no_claim"]
    false_pass = [r for r in human_flag if r["verdict"] == "supported"]
    false_flag = [r for r in human_ok if _binary(r["verdict"]) == "flag"]
    return {
        "n": len(records),
        "agreement": _round(accuracy(four)),
        "kappa": _round(cohen_kappa(four, CLAIM_LABELS)),
        "raw_agreement": _round(accuracy(raw)),
        "binary_agreement": _round(accuracy(two)),
        "binary_kappa": _round(cohen_kappa(two, BINARY)),
        # Human: partial/unsupported; judge: supported. Shown to the user as fact.
        "n_false_pass": len(false_pass),
        "false_pass_rate": _round(len(false_pass) / len(human_flag) if human_flag else None),
        # Human: supported/no_claim; judge flags it (e.g. honest-gap sentences).
        "n_false_flag": len(false_flag),
        "false_flag_rate": _round(len(false_flag) / len(human_ok) if human_ok else None),
        # Share of the writer's factual claims a human flags, before any verification.
        "unsupported_before_verifier": _round(
            sum(_binary(r["human"]) == "flag" for r in factual) / len(factual) if factual else None
        ),
        # Of the claims the judge passes as supported, the share a human flags.
        "unsupported_after_verifier": _round(len(false_pass) / len(passed) if passed else None),
    }


def _summarize(records: list[dict], calls: list[dict]) -> dict[str, Any]:
    done = [r for r in records if r["verdict"] is not None]
    factual = [r for r in done if r["human"] != "no_claim"]
    stability = None
    by_claim: dict[str, set] = defaultdict(set)
    for r in done:
        by_claim[r["claim_id"]].add(r["verdict"])
    if len({r["run"] for r in done}) > 1:
        stability = _round(sum(len(v) == 1 for v in by_claim.values()) / len(by_claim))
    latencies = [c["latency_ms"] for c in calls]
    summary = _agreement(done)
    return {
        **summary,
        "n_not_verified": len(records) - len(done),
        "errors": dict(Counter(c["status"] for c in calls if c["status"] != "ok")),
        "confusion": confusion([(r["human"], r["verdict"]) for r in done], CLAIM_LABELS),
        "judge_verdicts": dict(Counter(r["verdict"] for r in done)),
        "flags": dict(Counter(f.split(":", 1)[0] for r in done for f in r["flags"])),
        # From `in_profile`: true nowhere in the profile vs true but cited wrongly.
        "fabricated": sum(r["in_profile"] == "no" for r in factual),
        "miscited": sum(r["human"] == "unsupported" and r["in_profile"] == "yes" for r in done),
        "verdict_stability": stability,
        "by_bucket": {
            b: _agreement([r for r in done if r["bucket"] == b])
            for b in BUCKETS
            if any(r["bucket"] == b for r in done)
        },
        "targets": {
            name: {
                "value": summary[name],
                "met": summary[name] is not None
                and (summary[name] >= v if op == ">=" else summary[name] <= v),
            }
            for name, (op, v) in TARGETS.items()
        },
        "latency_ms_p50": percentile(latencies, 50),
        "latency_ms_p95": percentile(latencies, 95),
        "mean_cost_usd": _round(statistics.mean(c["cost_usd"] for c in calls), 6)
        if calls
        else None,
        "total_cost_usd": _round(sum(c["cost_usd"] for c in calls), 6),
    }


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


def print_report(report: dict) -> None:
    cfg = report["config"]
    print(
        f"\nprompt {report['prompt_version']} · {cfg['n_claims']} claims in {cfg['n_docs']} "
        f"letters · runs {cfg['runs']} · human {report['human_labels']}\n"
    )
    print(
        f"{'judge':<34} {'agr':>5} {'κ':>5} {'bAgr':>5} {'bκ':>5} {'fPass':>5} {'fFlag':>5} "
        f"{'before':>6} {'after':>5} {'p50ms':>6} {'$/call':>9}"
    )
    for model, r in report["results"].items():
        print(
            f"{model:<34} {_fmt(r['agreement'])} {_fmt(r['kappa'])} "
            f"{_fmt(r['binary_agreement'])} {_fmt(r['binary_kappa'])} "
            f"{_fmt(r['false_pass_rate'])} {_fmt(r['false_flag_rate'])} "
            f"{_fmt(r['unsupported_before_verifier'], 6)} {_fmt(r['unsupported_after_verifier'])} "
            f"{r['latency_ms_p50'] or 0:>6} {r['mean_cost_usd'] or 0:>9.6f}"
        )
        if r["errors"]:
            print(f"{'':<34} errors: {r['errors']}")
        for name, t in r["targets"].items():
            print(
                f"{'':<34} target {name} {report['targets'][name]}: "
                f"{'MET' if t['met'] else 'NOT MET'} ({t['value']})"
            )


def _fmt(value: float | None, width: int = 5) -> str:
    return f"{value:>{width}.2f}" if value is not None else f"{'-':>{width}}"


if __name__ == "__main__":
    main()
