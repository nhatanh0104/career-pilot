"""Run every eval on the frozen data with the production model routes, then summarize.

    cd backend && PYTHONPATH=.. uv run python -m evals.run_all [--only fit grounding] [--runs 3]
    cd backend && PYTHONPATH=.. uv run python -m evals.run_all --fake   # offline dry run
    cd backend && PYTHONPATH=.. uv run python -m evals.run_all --smoke  # 3 cases, CI eval-smoke

Each eval runs through its own module's `run()` (same code as `make eval-<name>`) with the
routes from settings: extraction/fit/generation on MODEL_MAIN (the verifier on MODEL_JUDGE),
grounding on MODEL_JUDGE, interview on MODEL_INTERVIEW, the coach on MODEL_COACH (each falls
back like the app does). Model comparisons and ablations stay in the per-eval scripts.

Reports go to `results/data_<version>/` under the per-eval scripts' default names, plus
`summary.json` (headline metrics, targets, cost, models, prompt versions per eval). A failing
eval is recorded and the rest still run; the exit code is 1 if any failed. `--fake` uses fake
LLMs and embeddings and writes nothing.

`--smoke` runs 3 cases (SMOKE_JDS with persona_sam, one run each) through extraction, fit and
the cover letter + verifier, checks SMOKE_CHECKS (loose floors: it catches a broken route or
prompt, not a quality change) and writes only `results/smoke_summary.json` (gitignored).
"""

import argparse
import json
import logging
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from app.config import get_settings
from evals import coach, extraction, fit, generation, grounding, interview, retrieval
from evals.common import DATA_VERSION, data_hash, git_sha, results_path

# Targets set before the first v1 run (2026-11-06; evals/README.md). Retrieval and grounding
# also check their own; these are the ones the scripts don't.
TARGETS: dict[str, dict[str, tuple[str, float]]] = {
    "extraction": {"f1": (">=", 0.90)},
    "fit": {"macro_f1": (">=", 0.80), "gap_recall": (">=", 0.85)},
    "coach": {"pairwise_accuracy": (">=", 0.9)},
}


# A good match, a clear mismatch and a real posting.
SMOKE_JDS = ["jd01", "jd05", "jd10"]
SMOKE_PROFILES = ["persona_sam"]


def _smoke_evals(routes: dict[str, str], fake: bool) -> dict[str, tuple[str, Callable]]:
    return {
        "extraction": (
            "",
            lambda: extraction.run([routes["main"]], SMOKE_JDS, 1, extraction.THRESHOLD, fake),
        ),
        "fit": ("", lambda: fit.run([routes["main"]], SMOKE_JDS, SMOKE_PROFILES, 1, fake)),
        "generation": (
            "",
            lambda: generation.run(
                [routes["main"]],
                routes["judge"],
                ("cover_letter",),
                SMOKE_JDS,
                SMOKE_PROFILES,
                1,
                fake,
            ),
        ),
    }


def smoke_checks(reports: dict[str, dict]) -> dict[str, dict[str, Any]]:
    """name → {value, met}. Every call must produce valid output; the mismatched JD must score
    below the good match; fit accuracy must clear a floor far below the measured 0.7-0.8."""
    checks: dict[str, dict[str, Any]] = {}

    def check(name: str, value: Any, met: bool) -> None:
        checks[name] = {"value": value, "met": bool(met)}

    for name, key in (("extraction", "schema_valid"), ("fit", "schema_valid")):
        if name in reports:
            for model, r in reports[name]["results"].items():
                check(f"{name} {model} {key} == 1", r.get(key), r.get(key) == 1)
    if "generation" in reports:
        for model, per_kind in reports["generation"]["results"].items():
            for kind, r in per_kind.items():
                check(f"generation {model} {kind} ok_rate == 1", r["ok_rate"], r["ok_rate"] == 1)
    if "fit" in reports:
        for model, r in reports["fit"]["results"].items():
            check(f"fit {model} accuracy >= 0.5", r["accuracy"], (r["accuracy"] or 0) >= 0.5)
        scores = {
            c["jd_id"]: c.get("score") for c in reports["fit"]["per_call"] if c["status"] == "ok"
        }
        good, bad = scores.get("jd01"), scores.get("jd05")
        check(
            "fit score jd05 < jd01",
            {"jd01": good, "jd05": bad},
            good is not None and bad is not None and bad < good,
        )
    return checks


def _routes(fake: bool) -> dict[str, str]:
    s = get_settings()
    main = s.model_main or ("fake-model" if fake else "")
    return {
        "main": main,
        "judge": s.model_judge or main,
        "interview": s.model_interview or main,
        "coach": s.model_coach or s.model_interview or main,
    }


def _evals(routes: dict[str, str], runs: int, fake: bool) -> dict[str, tuple[str, Callable]]:
    """name → (output file name, thunk returning the report)."""
    return {
        "retrieval": (
            "retrieval.json",
            lambda: retrieval.run(list(retrieval.MODES), retrieval.TOP_K, None, fake),
        ),
        "extraction": (
            "extraction_v1.json",
            lambda: extraction.run([routes["main"]], None, runs, extraction.THRESHOLD, fake),
        ),
        "fit": (fit.default_out_name(), lambda: fit.run([routes["main"]], None, None, runs, fake)),
        "generation": (
            "generation_v1.json",
            lambda: generation.run(
                [routes["main"]], routes["judge"], generation.KINDS, None, None, runs, fake
            ),
        ),
        "grounding": ("grounding_v1.json", lambda: grounding.run([routes["judge"]], runs, fake)),
        "interview": (
            "interview_questions_v5.json",
            lambda: interview.run([routes["interview"]], None, None, 5, runs, fake),
        ),
        "coach": ("coach_v1.json", lambda: coach.run([routes["coach"]], None, runs, True, fake)),
    }


def main() -> None:
    names = list(_evals(_routes(True), 1, True))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=names)
    parser.add_argument("--skip", nargs="+", choices=names, default=[])
    parser.add_argument("--runs", type=int, default=1, help="runs per case for the LLM evals")
    parser.add_argument("--fake", action="store_true", help="offline dry run, writes nothing")
    parser.add_argument(
        "--smoke", action="store_true", help="3 cases, pass/fail checks (CI eval-smoke)"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    routes = _routes(args.fake)
    if not routes["main"]:
        parser.error("set MODEL_MAIN (and the other routes) in backend/.env, or pass --fake")
    if args.smoke:
        return smoke(routes, args.fake)
    selected = [n for n in (args.only or names) if n not in args.skip]
    evals = _evals(routes, args.runs, args.fake)

    summary: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "data_hash": data_hash(),
        "data_version": DATA_VERSION,
        "routes": routes,
        "runs": args.runs,
        "fake": args.fake,
        "evals": {},
    }
    for name in selected:
        out_name, thunk = evals[name]
        print(f"\n=== {name}")
        try:
            report = thunk()
        except KeyboardInterrupt:
            raise
        except BaseException as exc:  # SystemExit too: one eval's failure mustn't stop the rest
            traceback.print_exc()
            summary["evals"][name] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            continue
        entry = {"status": "ok", **_headline(name, report)}
        if not args.fake:
            path = results_path(out_name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
            entry["file"] = str(path.relative_to(path.parents[2]))
        summary["evals"][name] = entry

    print_summary(summary)
    if not args.fake:
        path = results_path("summary.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(f"\nWrote {path}")
    else:
        print("\n--fake: dry run, nothing written.")
    if any(e["status"] != "ok" for e in summary["evals"].values()):
        raise SystemExit(1)


def smoke(routes: dict[str, str], fake: bool) -> None:
    summary: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "data_hash": data_hash(),
        "data_version": DATA_VERSION,
        "routes": routes,
        "cases": [f"{p}/{jd}" for p in SMOKE_PROFILES for jd in SMOKE_JDS],
        "fake": fake,
        "evals": {},
    }
    reports: dict[str, dict] = {}
    for name, (_, thunk) in _smoke_evals(routes, fake).items():
        print(f"\n=== smoke: {name}")
        try:
            reports[name] = thunk()
        except KeyboardInterrupt:
            raise
        except BaseException as exc:
            traceback.print_exc()
            summary["evals"][name] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            continue
        summary["evals"][name] = {"status": "ok", **_headline(name, reports[name])}
    summary["checks"] = smoke_checks(reports)
    cost = sum(
        float(m.get("total_cost_usd") or 0)
        for e in summary["evals"].values()
        for m in e.get("metrics", {}).values()
    )
    summary["total_cost_usd"] = round(cost, 6)

    print_summary(summary | {"runs": 1})
    print("\nsmoke checks:")
    for label, c in summary["checks"].items():
        print(f"  {'PASS' if c['met'] else 'FAIL'} {label} ({c['value']})")
    print(f"  cost ${summary['total_cost_usd']:.4f}")
    path = results_path("smoke_summary.json").parent.parent / "smoke_summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"\nWrote {path}")
    failed = any(e["status"] != "ok" for e in summary["evals"].values()) or not all(
        c["met"] for c in summary["checks"].values()
    )
    if failed:
        raise SystemExit(1)


def _pick(r: dict, keys: tuple[str, ...]) -> dict:
    return {k: r.get(k) for k in keys}


def _check(name: str, metrics: dict) -> dict:
    return {
        f"{metric} {op} {value}": {
            "value": metrics.get(metric),
            "met": metrics.get(metric) is not None
            and (metrics[metric] >= value if op == ">=" else metrics[metric] <= value),
        }
        for metric, (op, value) in TARGETS.get(name, {}).items()
    }


_OPS = ("latency_ms_p50", "latency_ms_p95", "mean_cost_usd", "total_cost_usd")


def _headline(name: str, report: dict) -> dict:
    """The few numbers per eval worth a table row, plus versions and models."""
    results = report["results"]
    out: dict[str, Any] = {
        "prompt_version": report.get("prompt_version") or report.get("prompt_versions"),
        "models": report.get("config", {}).get("models"),
    }
    if name == "retrieval":
        k = report["config"]["top_k"]
        out["metrics"] = {
            m: _pick(r, (f"recall@{k}", "mrr", f"hit@{k}")) for m, r in results.items()
        }
        out["targets"] = report["targets"]
        return out
    if name == "generation":
        out["metrics"] = {
            f"{model} {kind}": _pick(r, ("ok_rate", "unsupported_rate", "partial_rate", *_OPS))
            for model, per_kind in results.items()
            for kind, r in per_kind.items()
        }
        return out
    keys = {
        "extraction": ("schema_valid", "precision", "recall", "f1"),
        "fit": ("schema_valid", "accuracy", "macro_f1", "gap_recall", "score_mae"),
        "grounding": (
            "agreement",
            "kappa",
            "binary_agreement",
            "binary_kappa",
            "false_pass_rate",
            "false_flag_rate",
            "unsupported_before_verifier",
            "unsupported_after_verifier",
        ),
        "interview": ("ok_rate", "coverage", "grounded_rate", "gap_presupposes_rate"),
        "coach": ("ok_rate", "score_gap", "pairwise_accuracy", "tag_recall", "tag_precision"),
    }[name]
    out["metrics"] = {model: _pick(r, (*keys, *_OPS)) for model, r in results.items()}
    if name == "fit":
        for model, r in results.items():
            if agreement := r.get("agreement"):
                out["metrics"][model] |= {
                    "unanimous_rate": agreement["unanimous_rate"],
                    "mean_score_range": agreement["mean_score_range"],
                }
    out["targets"] = {
        model: (
            {f"{k} {report['targets'][k]}": v for k, v in r["targets"].items()}
            if name == "grounding"
            else _check(name, r)
        )
        for model, r in results.items()
    }
    return out


def print_summary(summary: dict) -> None:
    print(
        f"\n=== summary · data {summary['data_version']} ({summary['data_hash']}) · "
        f"git {summary['git_sha']} · runs {summary['runs']}"
    )
    for name, entry in summary["evals"].items():
        if entry["status"] != "ok":
            print(f"\n{name}: FAILED {entry['error']}")
            continue
        print(f"\n{name} · {entry['prompt_version']}")
        for row, metrics in entry["metrics"].items():
            cells = " ".join(
                f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()
            )
            print(f"  {row}: {cells}")
        targets = entry.get("targets") or {}
        flat = (
            targets.items()
            if name == "retrieval"
            else [(f"{model} {t}", v) for model, ts in targets.items() for t, v in ts.items()]
        )
        for label, t in flat:
            print(f"  target {label}: {'MET' if t['met'] else 'NOT MET'} ({t['value']})")


if __name__ == "__main__":
    main()
