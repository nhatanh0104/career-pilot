import pytest

from evals.metrics import (
    QueryScore,
    TagCase,
    accuracy,
    aggregate,
    cohen_kappa,
    confusion,
    cosine,
    greedy_match,
    hit_at_k,
    macro_f1,
    majority_level,
    per_class_prf,
    percentile,
    precision_recall_f1,
    recall_at_k,
    reciprocal_rank,
    run_agreement,
    score_direction,
    score_query,
    tag_scores,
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


# ---------------------------------------------------------------------------- extraction


def test_greedy_match_is_one_to_one_and_best_first():
    # pred 0 is close to both gold items; pred 1 only to gold 0, but less so.
    similarity = [[0.95, 0.90], [0.91, 0.10]]

    assert greedy_match(similarity, threshold=0.85) == [(0, 0, 0.95)]


def test_greedy_match_threshold_is_inclusive():
    assert greedy_match([[0.85, 0.84]], threshold=0.85) == [(0, 0, 0.85)]


def test_greedy_match_handles_empty_inputs():
    assert greedy_match([], threshold=0.85) == []
    assert greedy_match([[], []], threshold=0.85) == []


def test_precision_recall_f1():
    prf = precision_recall_f1(n_pred=10, n_gold=8, n_matched=6)

    assert prf.precision == pytest.approx(0.6)
    assert prf.recall == pytest.approx(0.75)
    assert prf.f1 == pytest.approx(2 * 0.6 * 0.75 / 1.35)


def test_precision_is_undefined_without_predictions():
    prf = precision_recall_f1(n_pred=0, n_gold=8, n_matched=0)

    assert prf.precision is None
    assert prf.recall == 0.0
    assert prf.f1 is None


def test_f1_is_zero_when_nothing_matches():
    assert precision_recall_f1(n_pred=3, n_gold=3, n_matched=0).f1 == 0.0


def test_cosine():
    assert cosine([1.0, 0.0], [2.0, 0.0]) == pytest.approx(1.0)
    assert cosine([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_percentile_nearest_rank():
    assert percentile([30, 10, 20, 40], 50) == 20
    assert percentile([30, 10, 20, 40], 95) == 40
    assert percentile([], 50) is None


LEVELS = ("strong", "partial", "none")


def test_accuracy():
    assert accuracy([("strong", "strong"), ("none", "partial")]) == 0.5
    assert accuracy([]) is None


def test_per_class_recall_of_none_is_gap_recall():
    pairs = [("none", "none"), ("none", "partial"), ("strong", "none"), ("strong", "strong")]

    none = per_class_prf(pairs, LEVELS)["none"]

    assert none.recall == 0.5
    assert none.precision == 0.5


def test_macro_f1_ignores_labels_absent_from_gold_and_zeroes_unpredicted():
    # strong: P 2/3, R 1 → F1 0.8. partial: never predicted → 0. none: absent from gold, skipped.
    pairs = [("strong", "strong"), ("partial", "strong"), ("strong", "strong")]

    assert macro_f1(pairs, LEVELS) == pytest.approx((0.8 + 0.0) / 2)


def test_macro_f1_perfect():
    pairs = [(level, level) for level in LEVELS]

    assert macro_f1(pairs, LEVELS) == 1.0


def test_confusion_counts():
    pairs = [("strong", "partial"), ("strong", "partial"), ("none", "none")]

    matrix = confusion(pairs, LEVELS)

    assert matrix["strong"]["partial"] == 2
    assert matrix["none"]["none"] == 1
    assert matrix["partial"] == {"strong": 0, "partial": 0, "none": 0}


def test_score_direction_counts_pairs_and_ties():
    d = score_direction([4.0, 3.0], [3.0, 2.0])
    assert d.mean_gap == pytest.approx(1.0)
    # (4>3, 4>2, 3=3 → ½, 3>2) / 4
    assert d.pairwise_accuracy == pytest.approx(3.5 / 4)


def test_score_direction_is_undefined_without_both_kinds():
    assert score_direction([4.0], []) == score_direction([], [2.0])
    assert score_direction([], [2.0]).pairwise_accuracy is None


def test_tag_scores_allow_acceptable_tags_in_precision_only():
    cases = [
        TagCase(frozenset({"vague_role", "rambling"}), frozenset({"vague_role", "no_metrics"})),
        TagCase(frozenset({"too_generic"}), frozenset(), frozenset({"too_generic"})),
    ]
    prf = tag_scores(cases)
    assert prf.recall == pytest.approx(1 / 2)
    assert prf.precision == pytest.approx(2 / 3)


def test_tag_scores_are_undefined_without_predictions_or_gold():
    prf = tag_scores([TagCase(frozenset(), frozenset())])
    assert (prf.precision, prf.recall, prf.f1) == (None, None, None)


def test_kappa_is_one_for_perfect_agreement():
    pairs = [("a", "a"), ("b", "b"), ("a", "a")]
    assert cohen_kappa(pairs, ["a", "b"]) == pytest.approx(1.0)


def test_kappa_is_zero_at_chance_agreement():
    # Rater A always says "a"; B splits evenly: agreement 0.5 = chance.
    pairs = [("a", "a"), ("a", "b"), ("a", "a"), ("a", "b")]
    assert cohen_kappa(pairs, ["a", "b"]) == pytest.approx(0.0)


def test_kappa_worked_example():
    # 50 items: both yes 20, A yes/B no 5, A no/B yes 10, both no 15.
    # p_o = 0.7; p_e = 0.5*0.6 + 0.5*0.4 = 0.5; kappa = 0.4.
    pairs = [("yes", "yes")] * 20 + [("yes", "no")] * 5 + [("no", "yes")] * 10 + [("no", "no")] * 15
    assert cohen_kappa(pairs, ["yes", "no"]) == pytest.approx(0.4)


def test_kappa_undefined_without_pairs_or_variation():
    assert cohen_kappa([], ["a", "b"]) is None
    assert cohen_kappa([("a", "a"), ("a", "a")], ["a", "b"]) is None


def test_run_agreement_counts_unanimous_and_modal_share():
    result = run_agreement([["strong"] * 3, ["strong", "partial", "strong"], ["none"]])
    # The single-run item is ignored.
    assert result.n_items == 2
    assert result.unanimous == pytest.approx(0.5)
    assert result.modal == pytest.approx((1 + 2 / 3) / 2)


def test_run_agreement_is_undefined_without_repeats():
    assert run_agreement([["strong"], []]).unanimous is None


def test_majority_level_picks_most_common():
    assert majority_level(["strong", "partial", "strong"]) == "strong"


@pytest.mark.parametrize(
    "levels", [["strong", "partial", "none"], ["strong", "none"], ["partial", "none"]]
)
def test_majority_level_ties_go_to_partial(levels):
    assert majority_level(levels) == "partial"


def test_majority_level_needs_levels():
    with pytest.raises(ValueError):
        majority_level([])
