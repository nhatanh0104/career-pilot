"""Claim citation and verdict validators against crafted bad model outputs."""

from typing import Any

import pytest
from pydantic import ValidationError

from app.pipelines.citations import validate_citations
from app.pipelines.generation import ValidatedClaim, apply_verdicts, validate_claims
from app.schemas.generation import ClaimLLM, ClaimSetOutput, ClaimVerdicts

REQ_IDS = [101, 102]
SHOWN = {11, 12, 13, 14}


def _claims(*claims: dict[str, Any]) -> ClaimSetOutput:
    return ClaimSetOutput.model_validate({"claims": list(claims)})


def _claim(text: str = "I built X.", ids: list[str] | None = None, **extra: Any) -> dict:
    return {"text": text, "evidence_chunk_ids": ids if ids is not None else ["C11"], **extra}


def _verdicts(*entries: tuple[str, str]) -> ClaimVerdicts:
    return ClaimVerdicts.model_validate(
        {"verdicts": [{"claim": c, "verdict": v, "reason": "Reason."} for c, v in entries]}
    )


def test_citation_helper_keeps_shown_ids_in_order_and_flags_the_rest() -> None:
    ids, flags = validate_citations(["C12", "[C11]", "C12", "C99", "chunk 3"], SHOWN)

    assert ids == [12, 11]
    assert flags == ["invalid_citation:C99", "invalid_citation:chunk 3"]


def test_citation_helper_cuts_beyond_the_cap() -> None:
    ids, flags = validate_citations(["C11", "C12", "C13", "C14"], SHOWN)

    assert ids == [11, 12, 13]
    assert flags == ["too_many_citations"]


def test_claims_map_requirement_labels_and_validate_citations() -> None:
    claims = validate_claims(
        _claims(
            _claim("Dear team.", [], paragraph=0),
            _claim("I built X.", ["C11", "C99"], requirement="R2", paragraph=1),
            _claim("I ran Y.", ["C12"], requirement="R9", paragraph=1),
        ),
        REQ_IDS,
        SHOWN,
    )

    assert [(c.requirement_id, c.evidence_chunk_ids, c.flags, c.paragraph) for c in claims] == [
        (None, [], [], 0),
        (102, [11], ["invalid_citation:C99"], 1),
        (None, [12], ["unknown_requirement"], 1),
    ]


@pytest.mark.parametrize("label", ["null", "None", "", "  n/a "])
def test_null_like_requirement_labels_mean_none(label: str) -> None:
    assert ClaimLLM.model_validate(_claim(requirement=label)).requirement is None


def test_paragraph_out_of_range_is_a_schema_error() -> None:
    with pytest.raises(ValidationError):
        ClaimLLM.model_validate(_claim(paragraph=9))


def _validated(*cited: list[int]) -> list[ValidatedClaim]:
    return [ValidatedClaim(f"Claim {i}.", 0, None, list(ids)) for i, ids in enumerate(cited)]


def test_verdicts_attach_by_label() -> None:
    claims = apply_verdicts(
        _validated([11], [12], [], [13]),
        _verdicts(
            ("K1", "supported"), ("K2", "partial"), ("K3", "no_claim"), ("K4", "unsupported")
        ),
    )

    assert [(c.verdict, c.flags) for c in claims] == [
        ("supported", []),
        ("partial", []),
        ("no_claim", []),
        ("unsupported", []),
    ]
    assert all(c.reason == "Reason." for c in claims)


def test_uncited_claim_cannot_be_supported() -> None:
    [claim] = apply_verdicts(_validated([]), _verdicts(("K1", "supported")))

    assert claim.verdict == "unsupported"
    assert claim.flags == ["uncited"]
    assert claim.reason.startswith("No valid evidence was cited")


def test_skipped_claim_stays_unsupported_and_flagged() -> None:
    claims = apply_verdicts(_validated([11], [12]), _verdicts(("K1", "supported")))

    assert claims[1].verdict == "unsupported"
    assert claims[1].flags == ["not_verified"]


def test_repeated_and_unknown_labels_keep_the_first_verdict() -> None:
    [claim] = apply_verdicts(
        _validated([11]), _verdicts(("K1", "partial"), ("K1", "supported"), ("K7", "supported"))
    )

    assert claim.verdict == "partial"
    assert claim.flags == []


def test_uncited_no_claim_tied_to_a_requirement_is_flagged() -> None:
    claims = [
        ValidatedClaim("I'm excited to bring my experience.", 0, 7, []),
        ValidatedClaim("Thank you for your time.", 0, None, []),
        ValidatedClaim("I enjoy dashboards.", 0, 7, [11]),
    ]
    apply_verdicts(claims, _verdicts(("K1", "no_claim"), ("K2", "no_claim"), ("K3", "no_claim")))

    assert [(c.verdict, c.flags) for c in claims] == [
        ("no_claim", ["uncited_no_claim"]),
        ("no_claim", []),
        ("no_claim", []),
    ]
