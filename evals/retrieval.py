"""Retrieval eval: recall@k / MRR / hit@k for vector, keyword and hybrid search.

    cd backend && PYTHONPATH=.. uv run python -m evals.retrieval [--out results/retrieval_v0.json]

Each gold row is one (profile, requirement) pair with hand-labeled gold chunk keys. Profiles
are ingested into a throwaway `<db>_eval` database through the app's own ingestion path, and
every requirement is run through `app.retrieval.search.search`, the code the API runs.
Requirements with no gold evidence (true gaps) are counted but excluded from the averages.

The run aborts rather than writing misleading numbers when a gold key no longer exists (a
profile file changed: relabel), a chunk isn't embedded, or hybrid search degraded.
"""

import argparse
import json
import logging
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.orm import Session

from app.config import get_settings
from app.embeddings.voyage import Embedder, EmbeddingNotConfigured, build_embedder
from app.retrieval.rrf import RRF_K
from app.retrieval.search import CANDIDATES, TOP_K, search
from app.schemas.search import SearchMode
from evals.common import (
    DATA_VERSION,
    CachingEmbedder,
    EvalDataError,
    GoldRow,
    IngestedProfile,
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
from evals.metrics import QueryScore, aggregate, score_query

MODES: tuple[SearchMode, ...] = ("vector", "keyword", "hybrid")
# Set before the first run (D5) and not moved afterwards; see evals/README.md.
TARGET_HYBRID_RECALL = 0.8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modes", nargs="*", choices=MODES, default=list(MODES))
    parser.add_argument("--k", type=int, default=TOP_K)
    parser.add_argument("--profiles", nargs="*", help="profile names (default: all present)")
    parser.add_argument("--out", type=Path, default=results_path("retrieval.json"))
    parser.add_argument(
        "--fake-embeddings",
        action="store_true",
        help="offline dry run with the tests' bag-of-words embedder; prints, never writes",
    )
    parser.add_argument(
        "--voyage-rpm",
        type=float,
        help="space Voyage requests to this many per minute (e.g. 3 on the free tier)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    try:
        report = run(args.modes, args.k, args.profiles, args.fake_embeddings, args.voyage_rpm)
    except EvalDataError as exc:
        raise SystemExit(f"eval data error: {exc}") from exc

    print_table(report)
    if args.fake_embeddings:
        print("\n--fake-embeddings: dry run, nothing written.")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"\nWrote {args.out}")


def run(
    modes: list[SearchMode],
    k: int,
    profile_names: list[str] | None,
    fake_embeddings: bool,
    voyage_rpm: float | None = None,
) -> dict:
    jds = load_jds()
    requirements = load_requirements(jds)
    gold = load_gold(requirements)
    profiles = find_profiles(profile_names)
    present = {p.name for p in profiles}
    skipped = sorted({row.profile for row in gold} - present)
    gold = [row for row in gold if row.profile in present]
    if not gold:
        raise EvalDataError("no gold rows for the profiles present")

    settings = get_settings()
    inner = _make_embedder(fake_embeddings)
    embedder = CachingEmbedder(inner, min_interval_s=60 / voyage_rpm if voyage_rpm else 0.0)
    try:
        with eval_database() as engine, Session(engine) as session:
            ingested = {p.name: ingest_profile(session, p, embedder) for p in profiles}
            for item in ingested.values():
                if not item.all_embedded:
                    raise EvalDataError(f"{item.profile.name}: not every chunk was embedded")
            _check_gold_keys(gold, ingested)
            if {"vector", "hybrid"} & set(modes):
                embedder.prefetch_queries(
                    [requirements[(r.jd_id, r.req_id)].text for r in gold if r.gold_keys]
                )
            per_query = _run_queries(session, embedder, gold, ingested, requirements, modes, k)
    finally:
        close = getattr(inner, "close", None)
        if close:
            close()

    labeled = [row for row in gold if row.gold_keys]
    results = {}
    for mode in modes:
        rows = [q for q in per_query if q["mode"] == mode]
        results[mode] = _summarize(rows, jds, requirements, k)

    return {
        "eval": "retrieval",
        "version": "v0",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "data_hash": data_hash(),
        "data_version": DATA_VERSION,
        "profiles": {
            name: {"chunks": len(item.chunks), "private": item.profile.private}
            for name, item in ingested.items()
        },
        "profiles_skipped": skipped,
        "config": {
            "embedding_model": "fake-bag-of-words" if fake_embeddings else settings.voyage_model,
            "candidates": CANDIDATES,
            "rrf_k": RRF_K,
            "top_k": k,
        },
        "prompt_version": None,
        "model": None,
        "n_pairs": len(gold),
        "n_with_gold": len(labeled),
        "n_no_gold": len(gold) - len(labeled),
        "targets": _targets(results, k),
        "results": results,
        "per_query": per_query,
    }


def _make_embedder(fake: bool) -> Embedder:
    if fake:
        from tests.integration.helpers import FakeEmbedder

        return FakeEmbedder()
    try:
        return build_embedder(get_settings())
    except EmbeddingNotConfigured as exc:
        raise SystemExit(f"{exc} Set it in backend/.env, or pass --fake-embeddings.") from exc


def _check_gold_keys(gold: list[GoldRow], ingested: dict[str, IngestedProfile]) -> None:
    missing = sorted(
        f"{row.profile}/{row.jd_id}/{row.req_id}: {key}"
        for row in gold
        for key in row.gold_keys
        if key not in ingested[row.profile].key_to_id
    )
    if missing:
        raise EvalDataError(
            "gold chunk keys not found (profile files or the chunker changed; relabel "
            "from a fresh `make eval-chunks`):\n  " + "\n  ".join(missing)
        )


def _run_queries(session, embedder, gold, ingested, requirements, modes, k) -> list[dict]:
    per_query = []
    for row in gold:
        if not row.gold_keys:
            continue
        item = ingested[row.profile]
        req = requirements[(row.jd_id, row.req_id)]
        for mode in modes:
            response = search(session, embedder, item.user_id, req.text, mode=mode, top_k=k)
            if response.degraded:
                raise EvalDataError(f"{mode} search degraded to keyword-only for {req.text!r}")
            retrieved = [item.id_to_key[hit.chunk_id] for hit in response.hits]
            score = score_query(retrieved, row.gold_keys, k)
            per_query.append(
                {
                    "profile": row.profile,
                    "jd_id": row.jd_id,
                    "req_id": row.req_id,
                    "requirement": req.text,
                    "mode": mode,
                    "retrieved": retrieved,
                    "gold": list(row.gold_keys),
                    f"recall@{k}": round(score.recall, 4),
                    "rr": round(score.rr, 4),
                }
            )
    return per_query


def _summarize(rows: list[dict], jds, requirements, k: int) -> dict:
    def scores(selected: list[dict]) -> list[QueryScore]:
        return [score_query(q["retrieved"], q["gold"], k) for q in selected]

    def grouped(key_fn) -> dict:
        groups: dict[str, list[dict]] = defaultdict(list)
        for q in rows:
            groups[key_fn(q)].append(q)
        return {name: aggregate(scores(groups[name]), k) for name in sorted(groups)}

    return {
        **aggregate(scores(rows), k),
        "by_profile": grouped(lambda q: q["profile"]),
        "by_bucket": grouped(lambda q: jds[q["jd_id"]].bucket),
        "by_priority": grouped(lambda q: requirements[(q["jd_id"], q["req_id"])].priority),
    }


def _targets(results: dict, k: int) -> dict:
    metric = f"recall@{k}"
    targets: dict = {}
    if "hybrid" in results:
        hybrid = results["hybrid"][metric]
        targets[f"hybrid.{metric} >= {TARGET_HYBRID_RECALL}"] = {
            "value": hybrid,
            "met": hybrid is not None and hybrid >= TARGET_HYBRID_RECALL,
        }
        others = [results[m][metric] for m in ("vector", "keyword") if m in results]
        if others and None not in others and hybrid is not None:
            targets[f"hybrid.{metric} >= max(vector, keyword)"] = {
                "value": hybrid,
                "best_single": max(others),
                "met": hybrid >= max(others),
            }
    return targets


def print_table(report: dict) -> None:
    k = report["config"]["top_k"]
    print(
        f"profiles: {', '.join(report['profiles'])}"
        + (
            f" (skipped, not present: {', '.join(report['profiles_skipped'])})"
            if report["profiles_skipped"]
            else ""
        )
    )
    print(
        f"pairs: {report['n_pairs']} ({report['n_with_gold']} with gold evidence, "
        f"{report['n_no_gold']} gaps excluded)\n"
    )
    print(f"{'mode':<8} {'n':>4} {f'recall@{k}':>9} {'mrr':>7} {f'hit@{k}':>7}")
    for mode, r in report["results"].items():
        if not r["n"]:
            print(f"{mode:<8}    0         -       -       -")
            continue
        print(
            f"{mode:<8} {r['n']:>4} {r[f'recall@{k}']:>9.3f} {r['mrr']:>7.3f} {r[f'hit@{k}']:>7.3f}"
        )
    for name, target in report["targets"].items():
        print(f"target {name}: {'MET' if target['met'] else 'NOT MET'} ({target['value']})")


if __name__ == "__main__":
    main()
