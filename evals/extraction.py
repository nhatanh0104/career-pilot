"""Extraction eval and model comparison: requirement precision/recall/F1 against gold, plus
schema-valid rate, latency, tokens and cost per model.

    cd backend && PYTHONPATH=.. uv run python -m evals.extraction --models <id> [<id> ...]

Each labeled JD goes through `app.pipelines.extraction.extract_requirements` (the code
`POST /jobs` runs) once per model and run. Predicted requirements are matched one-to-one to
the gold ones by Voyage cosine similarity (greedy, threshold 0.85). Priority and category
accuracy are measured on the matched pairs. `llm_calls` rows go to a throwaway `<db>_eval`
database, and the per-attempt statuses come from there, so retries are counted honestly.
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
from sqlalchemy.orm import sessionmaker

from app.config import get_settings
from app.embeddings.voyage import Embedder, EmbeddingNotConfigured, build_embedder
from app.llm import LLM, LLMError
from app.llm.bedrock_converse import ConverseBackend, converse_client
from app.llm.pricing import is_priced
from app.llm.prompts import extract_requirements as extract_prompt
from app.models import LlmCall
from app.pipelines.extraction import extract_requirements
from evals.common import (
    DATA,
    RESULTS,
    EvalDataError,
    Requirement,
    data_hash,
    eval_database,
    git_sha,
    load_jds,
    load_requirements,
)
from evals.metrics import cosine, greedy_match, percentile, precision_recall_f1

THRESHOLD = 0.85
# Decision rule, set before the first run (D6); see evals/README.md.
F1_TIE_MARGIN = 0.05


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--models", nargs="+", help="Bedrock model/profile IDs (default: MODEL_MAIN from settings)"
    )
    parser.add_argument("--jds", nargs="*", help="JD ids (default: every labeled JD)")
    parser.add_argument("--runs", type=int, default=1, help="calls per (model, JD)")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--out", type=Path, default=RESULTS / "extraction_v1.json")
    parser.add_argument(
        "--record",
        type=Path,
        help="save each raw Converse response here (test fixtures; synthetic JDs only)",
    )
    parser.add_argument(
        "--fake-llm",
        action="store_true",
        help="offline dry run: the 'model' echoes the gold labels, embeddings are fake; "
        "prints, never writes",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    # MODEL_MAIN usually lives in backend/.env, which only the settings read (not the shell).
    models = args.models or [m for m in [get_settings().model_main] if m]
    if not models:
        parser.error("pass --models, or set MODEL_MAIN in backend/.env")

    try:
        report = run(models, args.jds, args.runs, args.threshold, args.fake_llm, args.record)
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
    jd_ids: list[str] | None,
    runs: int,
    threshold: float,
    fake: bool,
    record_dir: Path | None = None,
) -> dict:
    jds = load_jds()
    requirements = load_requirements(jds)
    labeled = [jd_id for jd_id, jd in jds.items() if jd.labeled]
    jd_ids = jd_ids or labeled
    if unknown := set(jd_ids) - set(labeled):
        raise EvalDataError(f"not labeled JDs: {sorted(unknown)}")
    gold = {jd_id: [r for r in requirements.values() if r.jd_id == jd_id] for jd_id in jd_ids}
    jd_texts = {jd_id: (DATA / "jds" / jds[jd_id].file).read_text() for jd_id in jd_ids}

    if not fake and (unpriced := [m for m in models if not is_priced(m)]):
        raise SystemExit(f"no price in app/llm/pricing.py for {unpriced}; add it first")
    embedder = _make_embedder(fake)
    settings = get_settings()
    calls: list[dict] = []
    try:
        with eval_database() as engine:
            make_session = sessionmaker(engine, expire_on_commit=False)
            for model in models:
                client: Any = (
                    _EchoGoldClient(gold, jd_texts)
                    if fake
                    else converse_client(settings.aws_region, settings.llm_timeout_s)
                )
                if record_dir:
                    client = _RecordingClient(client, record_dir, model)
                llm = LLM(ConverseBackend(client), settings, make_session)
                for jd_id in jd_ids:
                    for run_index in range(runs):
                        if record_dir:
                            client.start(jd_id, run_index)
                        calls.append(
                            _run_one(llm, make_session, model, jd_id, run_index, jd_texts[jd_id])
                        )
                        print(f"  {model} {jd_id} run {run_index}: {calls[-1]['status']}")
            _score(calls, gold, embedder, threshold)
    finally:
        close = getattr(embedder, "close", None)
        if close:
            close()

    per_model = {model: _summarize([c for c in calls if c["model"] == model]) for model in models}
    return {
        "eval": "extraction",
        "version": "v1",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "data_hash": data_hash(),
        "prompt_version": extract_prompt.VERSION,
        "config": {
            "models": models,
            "jds": jd_ids,
            "runs": runs,
            "match": "greedy one-to-one, cosine >= threshold",
            "threshold": threshold,
            "embedding_model": "fake-bag-of-words" if fake else settings.voyage_model,
            "region": settings.aws_region,
            "fake_llm": fake,
        },
        "n_gold": {jd_id: len(reqs) for jd_id, reqs in gold.items()},
        "decision": _decide(per_model),
        "results": per_model,
        "per_call": calls,
    }


def _run_one(
    llm: LLM, make_session, model: str, jd_id: str, run_index: int, jd_text: str
) -> dict[str, Any]:
    with make_session() as session:
        last_id = session.scalar(select(LlmCall.id).order_by(LlmCall.id.desc()).limit(1)) or 0
    call: dict[str, Any] = {"model": model, "jd_id": jd_id, "run": run_index}
    try:
        parsed = extract_requirements(llm, jd_text, user_id=None, model=model)
    except LLMError as exc:
        call |= {"status": exc.kind, "error": str(exc), "predicted": []}
    else:
        call |= {
            "status": "ok",
            "predicted": [r.model_dump() for r in parsed.value.requirements],
        }
    with make_session() as session:
        rows = session.scalars(
            select(LlmCall).where(LlmCall.id > last_id).order_by(LlmCall.id)
        ).all()
    call["attempt_statuses"] = [row.status for row in rows]
    # Every attempt counts, failed ones too: this is what the call really cost.
    call["latency_ms"] = sum(row.latency_ms for row in rows)
    call["input_tokens"] = sum(row.input_tokens for row in rows)
    call["output_tokens"] = sum(row.output_tokens for row in rows)
    call["cost_usd"] = float(sum(row.cost_usd for row in rows))
    return call


def _score(calls: list[dict], gold: dict[str, list[Requirement]], embedder, threshold) -> None:
    texts = sorted(
        {r.text for reqs in gold.values() for r in reqs}
        | {p["text"] for c in calls for p in c["predicted"]}
    )
    vectors = dict(zip(texts, embedder.embed_documents(texts), strict=True)) if texts else {}
    for call in calls:
        golds = gold[call["jd_id"]]
        predicted = call["predicted"]
        similarity = [
            [cosine(vectors[p["text"]], vectors[g.text]) for g in golds] for p in predicted
        ]
        matches = greedy_match(similarity, threshold)
        prf = precision_recall_f1(len(predicted), len(golds), len(matches))
        matched_pred = {i for i, _, _ in matches}
        matched_gold = {j for _, j, _ in matches}
        call["n_predicted"] = len(predicted)
        call["n_gold"] = len(golds)
        call["n_matched"] = len(matches)
        call["precision"], call["recall"], call["f1"] = prf.precision, prf.recall, prf.f1
        call["priority_correct"] = sum(
            predicted[i]["priority"] == golds[j].priority for i, j, _ in matches
        )
        call["category_correct"] = sum(
            predicted[i]["category"] == golds[j].category for i, j, _ in matches
        )
        call["matches"] = [
            {"predicted": predicted[i]["text"], "gold_id": golds[j].req_id, "sim": round(s, 3)}
            for i, j, s in matches
        ]
        call["unmatched_predicted"] = [
            {
                "text": p["text"],
                # Nearest gold requirement, to spot a threshold that's too strict.
                "best_gold": _best(similarity[i], golds),
            }
            for i, p in enumerate(predicted)
            if i not in matched_pred
        ]
        call["unmatched_gold"] = [
            {"gold_id": g.req_id, "text": g.text}
            for j, g in enumerate(golds)
            if j not in matched_gold
        ]


def _best(row: list[float], golds: list[Requirement]) -> dict | None:
    if not row:
        return None
    j = max(range(len(row)), key=row.__getitem__)
    return {"gold_id": golds[j].req_id, "sim": round(row[j], 3)}


def _summarize(calls: list[dict]) -> dict[str, Any]:
    n = len(calls)
    ok = [c for c in calls if c["status"] == "ok"]
    first_try = [c for c in ok if "schema_error" not in c["attempt_statuses"]]
    # Failed calls count as zero predictions (precision undefined, recall 0).
    n_pred = sum(c["n_predicted"] for c in calls)
    n_gold = sum(c["n_gold"] for c in calls)
    n_matched = sum(c["n_matched"] for c in calls)
    prf = precision_recall_f1(n_pred, n_gold, n_matched)
    latencies = [c["latency_ms"] for c in calls]
    return {
        "n_calls": n,
        "schema_valid": len(ok) / n if n else None,
        "schema_valid_first_try": len(first_try) / n if n else None,
        "errors": dict(Counter(c["status"] for c in calls if c["status"] != "ok")),
        # Micro-averaged over all requirements of all calls.
        "precision": _round(prf.precision),
        "recall": _round(prf.recall),
        "f1": _round(prf.f1),
        "priority_accuracy": _round(
            sum(c["priority_correct"] for c in calls) / n_matched if n_matched else None
        ),
        "category_accuracy": _round(
            sum(c["category_correct"] for c in calls) / n_matched if n_matched else None
        ),
        "mean_predicted": _round(n_pred / n if n else None),
        "latency_ms_p50": percentile(latencies, 50),
        "latency_ms_p95": percentile(latencies, 95),
        "mean_input_tokens": _round(statistics.mean(c["input_tokens"] for c in calls)),
        "mean_output_tokens": _round(statistics.mean(c["output_tokens"] for c in calls)),
        "mean_cost_usd": _round(statistics.mean(c["cost_usd"] for c in calls), 6),
        "total_cost_usd": _round(sum(c["cost_usd"] for c in calls), 6),
    }


def _decide(per_model: dict[str, dict]) -> dict[str, Any]:
    """The rule from evals/README.md: gate on schema validity, rank by F1, and within
    F1_TIE_MARGIN of the best prefer lower cost, then lower p50 latency. The credit-budget
    gate is a human check (see docs/DECISIONS.md)."""
    passed = {m: r for m, r in per_model.items() if r["schema_valid"] == 1.0 and r["f1"]}
    if not passed:
        return {"passed_gate": [], "choice": None}
    best_f1 = max(r["f1"] for r in passed.values())
    contenders = [m for m, r in passed.items() if r["f1"] >= best_f1 - F1_TIE_MARGIN]
    contenders.sort(key=lambda m: (passed[m]["mean_cost_usd"], passed[m]["latency_ms_p50"]))
    return {
        "passed_gate": sorted(passed),
        "best_f1": best_f1,
        "within_margin": contenders,
        "choice": contenders[0],
    }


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


class _EchoGoldClient:
    """Stands in for boto3 in --fake-llm runs: answers with the gold requirements."""

    def __init__(self, gold: dict[str, list[Requirement]], jd_texts: dict[str, str]) -> None:
        self._by_text = {
            extract_prompt.escape_data(text, "job_description"): gold[jd_id]
            for jd_id, text in jd_texts.items()
        }

    def converse(self, **request: Any) -> dict[str, Any]:
        user = request["messages"][0]["content"][0]["text"]
        reqs = next(reqs for text, reqs in self._by_text.items() if text in user)
        tool_input = {
            "requirements": [
                {"text": r.text, "priority": r.priority, "category": r.category} for r in reqs
            ]
        }
        tool = request["toolConfig"]["toolChoice"]["tool"]["name"]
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
            "usage": {"inputTokens": 1000, "outputTokens": 200},
        }


class _RecordingClient:
    """Saves every raw Converse response (minus HTTP metadata) as `<model>__<jd>__r<run>.json`,
    a list in attempt order, for replay in the tests."""

    def __init__(self, inner: Any, out_dir: Path, model: str) -> None:
        self._inner = inner
        self._out_dir = out_dir
        self._slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
        self._path: Path | None = None
        self._responses: list[dict] = []

    def start(self, jd_id: str, run_index: int) -> None:
        self._path = self._out_dir / f"{self._slug}__{jd_id}__r{run_index}.json"
        self._responses = []

    def converse(self, **request: Any) -> dict[str, Any]:
        response = self._inner.converse(**request)
        assert self._path is not None, "call start() first"
        self._responses.append({k: v for k, v in response.items() if k != "ResponseMetadata"})
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._responses, indent=2, ensure_ascii=False) + "\n")
        return response


def print_report(report: dict) -> None:
    cfg = report["config"]
    print(
        f"\nprompt {report['prompt_version']} · JDs {', '.join(cfg['jds'])} · runs {cfg['runs']} "
        f"· match cosine >= {cfg['threshold']}\n"
    )
    header = (
        f"{'model':<48} {'valid':>5} {'1st':>5} {'P':>5} {'R':>5} {'F1':>5} {'prio':>5} "
        f"{'cat':>5} {'p50ms':>6} {'in':>6} {'out':>5} {'$/call':>9}"
    )
    print(header)
    for model, r in report["results"].items():
        print(
            f"{model:<48} {_fmt(r['schema_valid'])} {_fmt(r['schema_valid_first_try'])} "
            f"{_fmt(r['precision'])} {_fmt(r['recall'])} {_fmt(r['f1'])} "
            f"{_fmt(r['priority_accuracy'])} {_fmt(r['category_accuracy'])} "
            f"{r['latency_ms_p50'] or 0:>6} {r['mean_input_tokens'] or 0:>6.0f} "
            f"{r['mean_output_tokens'] or 0:>5.0f} {r['mean_cost_usd'] or 0:>9.6f}"
        )
        if r["errors"]:
            print(f"{'':<48} errors: {r['errors']}")
    decision = report["decision"]
    print(
        f"\ndecision rule → {decision.get('choice')} (within margin: "
        f"{decision.get('within_margin')}, passed gate: {decision.get('passed_gate')})"
    )


def _fmt(value: float | None) -> str:
    return f"{value:>5.2f}" if value is not None else f"{'-':>5}"


if __name__ == "__main__":
    main()
