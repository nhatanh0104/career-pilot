"""Retrieval metrics. Pure functions over ranked lists of chunk keys, no database."""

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
