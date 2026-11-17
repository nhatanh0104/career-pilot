"""Eval metrics: retrieval (ranked chunk keys), extraction (requirement matching), fit
(level classification) and the interview coach (score direction, weakness tags).
Pure functions, no database or network."""

import math
from collections import Counter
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


# ---------------------------------------------------------------------------- fit


def accuracy(pairs: Sequence[tuple[str, str]]) -> float | None:
    """Share of (gold, predicted) pairs that agree."""
    return sum(g == p for g, p in pairs) / len(pairs) if pairs else None


def per_class_prf(pairs: Sequence[tuple[str, str]], labels: Sequence[str]) -> dict[str, PRF]:
    """Precision/recall/F1 per label, one-vs-rest. Recall for a label is e.g. gap recall
    when the label is `none`."""
    result = {}
    for label in labels:
        n_pred = sum(p == label for _, p in pairs)
        n_gold = sum(g == label for g, _ in pairs)
        n_both = sum(g == p == label for g, p in pairs)
        result[label] = precision_recall_f1(n_pred, n_gold, n_both)
    return result


def macro_f1(pairs: Sequence[tuple[str, str]], labels: Sequence[str]) -> float | None:
    """Mean F1 over the labels that occur in gold. An undefined F1 (the label was never
    predicted) counts as 0."""
    per_class = per_class_prf(pairs, labels)
    present = [label for label in labels if any(g == label for g, _ in pairs)]
    if not present:
        return None
    return sum(per_class[label].f1 or 0.0 for label in present) / len(present)


def confusion(pairs: Sequence[tuple[str, str]], labels: Sequence[str]) -> dict[str, dict[str, int]]:
    """gold label → predicted label → count."""
    return {g: {p: sum(pair == (g, p) for pair in pairs) for p in labels} for g in labels}


# ---------------------------------------------------------------------------- coach


@dataclass(frozen=True)
class Direction:
    # Mean overall score of strong answers minus that of weak ones.
    mean_gap: float | None
    # Share of (strong, weak) pairs where the strong answer scored higher; ties count half.
    pairwise_accuracy: float | None


def score_direction(strong: Sequence[float], weak: Sequence[float]) -> Direction:
    """How well scores separate strong from weak answers. None without both kinds."""
    if not strong or not weak:
        return Direction(None, None)
    gap = sum(strong) / len(strong) - sum(weak) / len(weak)
    wins = sum(1.0 if s > w else 0.5 if s == w else 0.0 for s in strong for w in weak)
    return Direction(gap, wins / (len(strong) * len(weak)))


@dataclass(frozen=True)
class TagCase:
    predicted: frozenset[str]
    # Must be tagged.
    expected: frozenset[str]
    # May be tagged without counting as a false positive.
    acceptable: frozenset[str] = frozenset()


def tag_scores(cases: Sequence[TagCase]) -> PRF:
    """Micro-averaged over cases. Recall: expected tags that were predicted. Precision:
    predicted tags that were expected or acceptable."""
    n_pred = sum(len(c.predicted) for c in cases)
    n_gold = sum(len(c.expected) for c in cases)
    hits = sum(len(c.predicted & c.expected) for c in cases)
    allowed = sum(len(c.predicted & (c.expected | c.acceptable)) for c in cases)
    precision = allowed / n_pred if n_pred else None
    recall = hits / n_gold if n_gold else None
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return PRF(precision, recall, f1)


# ---------------------------------------------------------------------------- judge


def cohen_kappa(pairs: Sequence[tuple[str, str]], labels: Sequence[str]) -> float | None:
    """Cohen's κ between two raters over (a, b) pairs: (p_o - p_e) / (1 - p_e). None when it
    is undefined: no pairs, or chance agreement is already 1 (both raters always use the same
    single label)."""
    n = len(pairs)
    if n == 0:
        return None
    observed = sum(a == b for a, b in pairs) / n
    expected = sum(
        (sum(a == label for a, _ in pairs) / n) * (sum(b == label for _, b in pairs) / n)
        for label in labels
    )
    if expected >= 1.0:
        return None
    return (observed - expected) / (1 - expected)


# ---------------------------------------------------------------------------- run-to-run


@dataclass(frozen=True)
class Agreement:
    # Items seen in at least two runs (the only ones agreement is defined for).
    n_items: int
    # Share of items with the same label in every run.
    unanimous: float | None
    # Mean share of runs that agree with the item's most common label.
    modal: float | None


def run_agreement(labels_per_item: Sequence[Sequence[str]]) -> Agreement:
    """How often repeated runs of the same input give the same label."""
    items = [labels for labels in labels_per_item if len(labels) >= 2]
    if not items:
        return Agreement(0, None, None)
    unanimous = sum(len(set(labels)) == 1 for labels in items) / len(items)
    modal = sum(Counter(labels).most_common(1)[0][1] / len(labels) for labels in items) / len(items)
    return Agreement(len(items), unanimous, modal)


def majority_level(levels: Sequence[str]) -> str:
    """The most common fit level; a tie for most common goes to "partial" (the level between
    the tied ones, or one of them)."""
    if not levels:
        raise ValueError("no levels to vote on")
    counts = Counter(levels).most_common()
    top = [level for level, n in counts if n == counts[0][1]]
    return top[0] if len(top) == 1 else "partial"
