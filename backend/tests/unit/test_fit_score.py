import pytest

from app.pipelines.fit_analysis import ValidatedMatch, score


def _matches(*levels: str) -> list[ValidatedMatch]:
    return [ValidatedMatch(i, level, "r") for i, level in enumerate(levels)]  # type: ignore[arg-type]


def _priorities(*priorities: str) -> dict[int, str]:
    return dict(enumerate(priorities))


@pytest.mark.parametrize(
    ("levels", "priorities", "expected"),
    [
        (("strong", "strong"), ("must", "nice"), 100),
        (("none", "none"), ("must", "nice"), 0),
        (("partial", "partial"), ("must", "must"), 50),
        # must = 2, nice = 1: 2 / 3.
        (("strong", "none"), ("must", "nice"), 67),
        # 1 / 3.
        (("none", "strong"), ("must", "nice"), 33),
        # (2 * 0.5 + 1 * 1) / 3.
        (("partial", "strong"), ("must", "nice"), 67),
        (("strong", "partial"), ("nice", "nice"), 75),
        # (2 + 1 + 0 + 0.5) / 6 = 58.3.
        (("strong", "partial", "none", "partial"), ("must", "must", "nice", "nice"), 58),
    ],
)
def test_score_weights_must_twice_nice(
    levels: tuple[str, ...], priorities: tuple[str, ...], expected: int
) -> None:
    assert score(_matches(*levels), _priorities(*priorities)) == expected


def test_score_without_requirements_is_zero() -> None:
    assert score([], {}) == 0
