import pytest

from evals.metrics import (
    QueryScore,
    aggregate,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
    score_query,
)


def test_recall_counts_gold_items_in_top_k():
    assert recall_at_k(["a", "b", "c"], ["a", "c", "z"], k=5) == pytest.approx(2 / 3)


def test_recall_ignores_items_past_k():
    assert recall_at_k(["x", "y", "a"], ["a"], k=2) == 0.0
    assert recall_at_k(["x", "y", "a"], ["a"], k=3) == 1.0


def test_recall_is_undefined_without_gold():
    with pytest.raises(ValueError):
        recall_at_k(["a"], [], k=5)


def test_duplicate_gold_keys_count_once():
    assert recall_at_k(["a"], ["a", "a"], k=5) == 1.0


def test_reciprocal_rank_uses_first_gold_hit():
    assert reciprocal_rank(["a", "b", "c"], ["a"], k=5) == 1.0
    assert reciprocal_rank(["x", "y", "c", "d"], ["d", "c"], k=5) == pytest.approx(1 / 3)


def test_reciprocal_rank_is_zero_when_gold_not_retrieved():
    assert reciprocal_rank(["x", "y"], ["a"], k=5) == 0.0
    assert reciprocal_rank(["x", "a"], ["a"], k=1) == 0.0


def test_hit_at_k():
    assert hit_at_k(["x", "a"], ["a", "b"], k=2) == 1.0
    assert hit_at_k(["x", "a"], ["a", "b"], k=1) == 0.0
    assert hit_at_k([], ["a"], k=5) == 0.0


def test_score_query_and_aggregate_macro_average():
    scores = [score_query(["a", "x"], ["a"], k=5), score_query(["x", "y"], ["a", "b"], k=5)]
    assert scores[0] == QueryScore(recall=1.0, rr=1.0, hit=1.0)
    assert aggregate(scores, k=5) == {"n": 2, "recall@5": 0.5, "mrr": 0.5, "hit@5": 0.5}


def test_aggregate_of_nothing_has_no_numbers():
    assert aggregate([], k=5) == {"n": 0, "recall@5": None, "mrr": None, "hit@5": None}
