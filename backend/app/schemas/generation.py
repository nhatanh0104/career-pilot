from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from app.schemas.fit import MAX_CITATIONS_ACCEPTED, EvidenceOut

# Mirror GENERATED_KINDS / CLAIM_VERDICTS in app/models/generation.py (the CHECK constraint
# and the stored JSON).
GeneratedKind = Literal["cover_letter", "resume_suggestions"]
# `no_claim`: the sentence states nothing about the candidate (greeting, interest in the role,
# sign-off), so there is nothing to check.
ClaimVerdict = Literal["supported", "partial", "unsupported", "no_claim"]

MAX_CLAIMS = 40
MAX_PARAGRAPHS = 6


# ---------------------------------------------------------------------- LLM output


class ClaimLLM(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]
    # "C12" labels. No pattern on purpose: a malformed id is dropped and flagged by the
    # citation validator instead of costing a schema retry.
    evidence_chunk_ids: list[str] = Field(default_factory=list, max_length=MAX_CITATIONS_ACCEPTED)
    # "R3": the requirement the claim speaks to, if any; mapped back to its id in code.
    requirement: str | None = None
    # Cover letters only: 0-based paragraph index. Résumé suggestions leave it at 0.
    paragraph: int = Field(default=0, ge=0, le=MAX_PARAGRAPHS - 1)

    @field_validator("requirement", mode="before")
    @classmethod
    def _null_label(cls, value: object) -> object:
        # Nova Lite sends "null" (a string) for "no requirement".
        if isinstance(value, str) and value.strip().lower() in ("", "null", "none", "n/a"):
            return None
        return value


class ClaimSetOutput(BaseModel):
    """LLM output schema for `generate_cover_letter` and `suggest_resume_bullets`: the text
    as a list of claims, each citing its evidence."""

    claims: list[ClaimLLM] = Field(min_length=1, max_length=MAX_CLAIMS)


class ClaimVerdictLLM(BaseModel):
    # "K3": the label the verifier prompt gave the claim.
    claim: Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^K\d+$")]
    verdict: ClaimVerdict
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class ClaimVerdicts(BaseModel):
    """LLM output schema for `verify_claims`."""

    verdicts: list[ClaimVerdictLLM] = Field(min_length=1, max_length=MAX_CLAIMS)


# ---------------------------------------------------------------------- API


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: GeneratedKind


class VerdictCounts(BaseModel):
    supported: int = 0
    partial: int = 0
    unsupported: int = 0
    no_claim: int = 0


class ClaimOut(BaseModel):
    text: str
    paragraph: int
    requirement_id: int | None
    requirement_text: str | None
    verdict: ClaimVerdict
    # The verifier's reason, or what code decided (e.g. no valid citation).
    reason: str
    evidence: list[EvidenceOut]
    # What the validators changed; also "source_removed" when a cited chunk is gone.
    flags: list[str]


class GeneratedDocSummary(BaseModel):
    id: int
    job_id: int
    kind: GeneratedKind
    model: str
    prompt_version: str
    verifier_model: str
    verifier_prompt_version: str
    degraded: bool
    counts: VerdictCounts
    created_at: datetime


class GeneratedDocOut(GeneratedDocSummary):
    # In generation order; cover-letter paragraphs are rebuilt from `paragraph`.
    claims: list[ClaimOut]
