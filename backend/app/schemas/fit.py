from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from app.schemas.documents import DocumentKind
from app.schemas.jobs import MAX_REQUIREMENTS, Category, Priority

# Mirrors MATCH_LEVELS in app/models/fit.py (the CHECK constraint).
MatchLevel = Literal["strong", "partial", "none"]

# Citations kept per match; extras are cut by the validator. The schema allows more so its
# maxItems isn't read as a quota to fill (v1, with a cap of 5, always cited exactly 5).
MAX_CITATIONS = 3
MAX_CITATIONS_ACCEPTED = 10


class RequirementMatchLLM(BaseModel):
    # "R3": the label the prompt gave the requirement, mapped back to its id in code.
    requirement: Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^R\d+$")]
    level: MatchLevel
    rationale: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
    ]
    # "C12" labels. No pattern on purpose: a malformed id is dropped and flagged by the
    # citation validator instead of costing a schema retry.
    evidence_chunk_ids: list[str] = Field(default_factory=list, max_length=MAX_CITATIONS_ACCEPTED)


class FitMatchOutput(BaseModel):
    """LLM output schema for `match_requirements`. No score and no gap list: both are
    derived in code."""

    matches: list[RequirementMatchLLM] = Field(min_length=1, max_length=MAX_REQUIREMENTS)


class EvidenceOut(BaseModel):
    chunk_id: int
    document_id: int
    filename: str
    kind: DocumentKind
    section: str
    text: str


class RequirementMatchOut(BaseModel):
    requirement_id: int
    text: str
    priority: Priority
    category: Category
    level: MatchLevel
    rationale: str
    evidence: list[EvidenceOut]
    # What the citation validator changed; also "source_removed" when a cited chunk is gone.
    flags: list[str]


class FitAnalysisSummary(BaseModel):
    id: int
    job_id: int
    overall_score: int
    model: str
    prompt_version: str
    degraded: bool
    created_at: datetime


class FitAnalysisOut(FitAnalysisSummary):
    # In requirement order.
    matches: list[RequirementMatchOut]
    # Requirement ids with level "none", must-haves first.
    gaps: list[int]
