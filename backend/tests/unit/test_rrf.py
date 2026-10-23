import pytest

from app.retrieval.rrf import rrf_merge


def test_scores_are_summed_reciprocal_ranks() -> None:
    merged = dict(rrf_merge([[1, 2], [2, 3]], k=60))

    assert merged[1] == pytest.approx(1 / 61)
    assert merged[2] == pytest.approx(1 / 62 + 1 / 61)
    assert merged[3] == pytest.approx(1 / 62)


def test_item_in_both_lists_beats_top_of_one_list() -> None:
    ranked = [item for item, _ in rrf_merge([[10, 20, 30], [40, 30, 50]])]

    assert ranked[0] == 30


def test_ties_break_on_best_rank_then_id() -> None:
    # 7 and 3 both score 1/61 + 1/63; 5 and 9 both 1/62 alone.
    ranked = [item for item, _ in rrf_merge([[7, 5, 3], [3, 9, 7]])]

    assert ranked == [3, 7, 5, 9]


def test_top_n_and_empty_lists() -> None:
    assert rrf_merge([[1, 2, 3], [4, 5]], top_n=2) == rrf_merge([[1, 2, 3], [4, 5]])[:2]
    assert rrf_merge([[], []]) == []
    # A single list keeps its order.
    assert [item for item, _ in rrf_merge([[], [8, 6, 4]])] == [8, 6, 4]
