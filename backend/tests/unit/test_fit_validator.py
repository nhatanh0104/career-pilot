"""Citation validator against crafted bad model outputs."""

from typing import Any

from app.pipelines.fit_analysis import ValidatedMatch, validate_matches
from app.schemas.fit import FitMatchOutput

REQ_IDS = [101, 102, 103]
SHOWN = {11, 12, 13, 21}


def _output(*matches: dict[str, Any]) -> FitMatchOutput:
    return FitMatchOutput.model_validate({"matches": list(matches)})


def _match(label: str, level: str = "strong", ids: list[str] | None = None) -> dict[str, Any]:
    return {
        "requirement": label,
        "level": level,
        "rationale": "Reason.",
        "evidence_chunk_ids": ids if ids is not None else ["C11"],
    }


def _validate(*matches: dict[str, Any]) -> dict[int, ValidatedMatch]:
    return {m.requirement_id: m for m in validate_matches(_output(*matches), REQ_IDS, SHOWN)}


def test_valid_output_passes_unchanged() -> None:
    result = validate_matches(
        _output(
            _match("R1", "strong", ["C11", "C12"]),
            _match("R2", "partial", ["C13"]),
            _match("R3", "none", []),
        ),
        REQ_IDS,
        SHOWN,
    )

    assert [(m.requirement_id, m.level, m.evidence_chunk_ids, m.flags) for m in result] == [
        (101, "strong", [11, 12], []),
        (102, "partial", [13], []),
        (103, "none", [], []),
    ]
    assert all(m.rationale == "Reason." for m in result)


def test_invented_chunk_id_is_dropped_and_flagged() -> None:
    m = _validate(_match("R1", "strong", ["C11", "C99"]), _match("R2"), _match("R3"))[101]

    assert m.level == "strong"
    assert m.evidence_chunk_ids == [11]
    assert m.flags == ["invalid_citation:C99"]


def test_malformed_ids_are_dropped() -> None:
    m = _validate(
        _match("R1", "strong", ["12", "C12a", "c12", "chunk 12", "C12"]),
        _match("R2"),
        _match("R3"),
    )[101]

    assert m.evidence_chunk_ids == [12]
    assert m.flags == [
        "invalid_citation:12",
        "invalid_citation:C12a",
        "invalid_citation:c12",
        "invalid_citation:chunk 12",
    ]


def test_bracketed_label_as_shown_in_the_prompt_is_accepted() -> None:
    m = _validate(_match("R1", "strong", ["[C12]", " C13 "]), _match("R2"), _match("R3"))[101]

    assert m.evidence_chunk_ids == [12, 13]
    assert m.flags == []


def test_repeated_citation_is_kept_once() -> None:
    m = _validate(_match("R1", "strong", ["C11", "C11"]), _match("R2"), _match("R3"))[101]

    assert m.evidence_chunk_ids == [11]
    assert m.flags == []


def test_strong_with_only_invalid_ids_is_downgraded_to_none() -> None:
    m = _validate(_match("R1", "strong", ["C99"]), _match("R2"), _match("R3"))[101]

    assert m.level == "none"
    assert m.evidence_chunk_ids == []
    assert m.flags == ["invalid_citation:C99", "uncited_strong"]
    assert m.rationale.startswith("Rated strong by the model without valid evidence")
    assert m.rationale.endswith("Reason.")


def test_partial_without_citations_is_downgraded_to_none() -> None:
    m = _validate(_match("R1"), _match("R2", "partial", []), _match("R3"))[102]

    assert m.level == "none"
    assert m.flags == ["uncited_partial"]


def test_citations_beyond_the_limit_are_cut_and_flagged() -> None:
    m = _validate(
        _match("R1", "strong", ["C99", "C13", "C12", "C11", "C21"]), _match("R2"), _match("R3")
    )[101]

    assert m.evidence_chunk_ids == [13, 12, 11]
    assert m.flags == ["invalid_citation:C99", "too_many_citations"]


def test_citation_retrieved_for_another_requirement_is_kept() -> None:
    # C21 was shown to the model (retrieved for some requirement), so it's a valid citation.
    m = _validate(_match("R1", "strong", ["C21"]), _match("R2"), _match("R3"))[101]

    assert m.evidence_chunk_ids == [21]
    assert m.flags == []


def test_missing_requirement_becomes_not_assessed_gap() -> None:
    result = _validate(_match("R1"), _match("R3"))

    assert result[102].level == "none"
    assert result[102].flags == ["not_assessed"]
    assert result[102].evidence_chunk_ids == []


def test_duplicate_requirement_keeps_the_first_entry() -> None:
    result = _validate(
        _match("R1", "partial", ["C11"]),
        _match("R1", "strong", ["C12"]),
        _match("R1", "strong", ["C13"]),
        _match("R2"),
        _match("R3"),
    )

    assert result[101].level == "partial"
    assert result[101].evidence_chunk_ids == [11]
    assert result[101].flags == ["duplicate"]


def test_unknown_requirement_label_is_dropped() -> None:
    result = validate_matches(
        _output(_match("R1"), _match("R2"), _match("R3"), _match("R99")), REQ_IDS, SHOWN
    )

    assert [m.requirement_id for m in result] == REQ_IDS
    assert all(m.flags == [] for m in result)


def test_output_order_follows_requirements_not_the_model() -> None:
    result = validate_matches(_output(_match("R3"), _match("R1"), _match("R2")), REQ_IDS, SHOWN)

    assert [m.requirement_id for m in result] == REQ_IDS


def test_none_level_keeps_valid_citations() -> None:
    # Closest evidence for a gap is still useful to show; it doesn't change the score.
    m = _validate(_match("R1"), _match("R2"), _match("R3", "none", ["C13"]))[103]

    assert m.level == "none"
    assert m.evidence_chunk_ids == [13]
    assert m.flags == []
