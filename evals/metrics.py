"""Eval metrics: retrieval (ranked chunk keys) and extraction (requirement matching).
Pure functions, no database or network."""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


def recall_at_k(retrieved: Sequence[str], gold: Iterable[str], k: int) -> float:
    """|gold ∩ top-k| / |gold|. Undefined (ValueError) for an empty gold set."""
    gold_set = set(gold)
    if not gold_set:
        raise ValueError("recall is undefined without gold items")
    return len(gold_set & set(retrieved[:k])) / len(gold_set)


def reciprocal_rank(retrieved: Sequence[str], gold: Iterable[str], k: int) -> float:
    """1 / rank of the first gold item within the top k, 0 if there is none."""
    gold_set = set(gold)
    for rank, key in enumerate(retrieved[:k], start=1):
        if key in gold_set:
            return 1.0 / rank
    return 0.0


def hit_at_k(retrieved: Sequence[str], gold: Iterable[str], k: int) -> float:
    return 1.0 if set(gold) & set(retrieved[:k]) else 0.0


@dataclass(frozen=True)
class QueryScore:
    recall: float
    rr: float
    hit: float


def score_query(retrieved: Sequence[str], gold: Iterable[str], k: int) -> QueryScore:
    gold = list(gold)
    return QueryScore(
        recall=recall_at_k(retrieved, gold, k),
        rr=reciprocal_rank(retrieved, gold, k),
        hit=hit_at_k(retrieved, gold, k),
    )


def aggregate(scores: Sequence[QueryScore], k: int) -> dict[str, float | int | None]:
    """Macro-averages over queries (each requirement counts once)."""
    n = len(scores)
    if n == 0:
        return {"n": 0, f"recall@{k}": None, "mrr": None, f"hit@{k}": None}
    return {
        "n": n,
        f"recall@{k}": round(sum(s.recall for s in scores) / n, 4),
        "mrr": round(sum(s.rr for s in scores) / n, 4),
        f"hit@{k}": round(sum(s.hit for s in scores) / n, 4),
    }


# ---------------------------------------------------------------------------- extraction


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else 0.0


def greedy_match(
    similarity: Sequence[Sequence[float]], threshold: float
) -> list[tuple[int, int, float]]:
    """One-to-one matching of predicted (rows) to gold (columns) items.

    Takes the most similar remaining pair first; pairs below `threshold` never match.
    Returns (pred_index, gold_index, similarity), best first.
    """
    candidates = sorted(
        (
            (sim, i, j)
            for i, row in enumerate(similarity)
            for j, sim in enumerate(row)
            if sim >= threshold
        ),
        key=lambda c: (-c[0], c[1], c[2]),
    )
    used_pred: set[int] = set()
    used_gold: set[int] = set()
    matches = []
    for sim, i, j in candidates:
        if i in used_pred or j in used_gold:
            continue
        used_pred.add(i)
        used_gold.add(j)
        matches.append((i, j, sim))
    return matches


@dataclass(frozen=True)
class PRF:
    precision: float | None
    recall: float | None
    f1: float | None


def precision_recall_f1(n_pred: int, n_gold: int, n_matched: int) -> PRF:
    """None where undefined (no predictions / no gold)."""
    precision = n_matched / n_pred if n_pred else None
    recall = n_matched / n_gold if n_gold else None
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return PRF(precision, recall, f1)


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile, q in [0, 100]."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]
