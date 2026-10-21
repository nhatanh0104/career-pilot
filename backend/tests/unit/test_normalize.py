import pytest

from app.ingestion.normalize import content_hash, normalize_text
from app.ingestion.tokens import count_tokens


def test_collapses_whitespace_and_blank_lines() -> None:
    text = "  Led   the\tmigration  \r\n\r\n\r\n\nto Kubernetes.  "

    assert normalize_text(text) == "Led the migration\n\nto Kubernetes."


def test_folds_unicode_spaces_ligatures_and_invisible_characters() -> None:
    text = "Python\u00a0and\u2009Go, ﬁxed bugs, zero\u200bwidth, \ufeffBOM"

    assert normalize_text(text) == "Python and Go, fixed bugs, zerowidth, BOM"


@pytest.mark.parametrize("bullet", ["•", "▪", "●", "◦", "\u2013", "*", "-", "\x7f", "\uf0b7"])
def test_unifies_bullets(bullet: str) -> None:
    assert normalize_text(f"   {bullet}  Built an API") == "- Built an API"


def test_keeps_characters_that_are_not_bullets() -> None:
    text = "**Bold** start\n---\n-5% cost\n2020\u20132022"

    assert normalize_text(text) == text


def test_joins_words_hyphenated_across_lines() -> None:
    assert normalize_text("cut deploy-\nment time") == "cut deployment time"
    # Not wrapping artefacts: capitalized words and numbers keep their hyphen and line break.
    assert normalize_text("Kubernetes-\nNative") == "Kubernetes-\nNative"
    assert normalize_text("2020-\n2022") == "2020-\n2022"


def test_removes_control_characters() -> None:
    assert normalize_text("tab\x0bbed\x00 text") == "tabbed text"


def test_is_idempotent() -> None:
    text = " •  deploy-\nment\u00a0time\r\n\n\n\nﬁnal  "

    once = normalize_text(text)
    assert normalize_text(once) == once


def test_hash_ignores_formatting_differences() -> None:
    a = "Led the migration to Kubernetes.\n- Cut costs by 30%."
    b = "  Led the\u00a0 migration to Kubernetes.  \r\n  • Cut costs by 30%.\n"

    assert content_hash(a) == content_hash(b)
    assert content_hash(a) != content_hash("Led the migration to Docker.\n- Cut costs by 30%.")


def test_hash_is_sha256_hex() -> None:
    digest = content_hash("hello")

    assert len(digest) == 64
    assert set(digest) <= set("0123456789abcdef")


@pytest.mark.parametrize(("text", "expected"), [("", 0), ("abc", 1), ("abcd", 1), ("abcde", 2)])
def test_count_tokens_rounds_up(text: str, expected: int) -> None:
    assert count_tokens(text) == expected
