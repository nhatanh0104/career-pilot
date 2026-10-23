from collections.abc import Sequence

RRF_K = 60


def rrf_merge(
    ranked_lists: Sequence[Sequence[int]], k: int = RRF_K, top_n: int | None = None
) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score(id) = sum over lists of 1 / (k + rank), rank from 1.

    Returns (id, score) best first. Ties break on the best single rank, then the smaller id,
    so results are deterministic.
    """
    scores: dict[int, float] = {}
    best_rank: dict[int, int] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            best_rank[item] = min(rank, best_rank.get(item, rank))
    merged = sorted(scores.items(), key=lambda pair: (-pair[1], best_rank[pair[0]], pair[0]))
    return merged if top_n is None else merged[:top_n]
