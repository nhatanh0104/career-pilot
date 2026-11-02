from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StringConstraints

# Mirrors PRIORITIES in app/models/jobs.py (the CHECK constraint).
Priority = Literal["must", "nice"]
# Fixed taxonomy shared with the eval labels (evals/README.md); evals import it from here.
Category = Literal[
    "language",
    "framework",
    "infra",
    "data",
    "ml",
    "practice",
    "domain",
    "soft",
    "education",
    "experience_years",
]
JobStatus = Literal["saved", "applied", "interviewing", "offer", "rejected"]

MAX_REQUIREMENTS = 15


class ExtractedRequirement(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=300)]
    priority: Priority
    category: Category


class RequirementExtraction(BaseModel):
    """LLM output schema for `extract_requirements`."""

    requirements: list[ExtractedRequirement] = Field(min_length=1, max_length=MAX_REQUIREMENTS)


class JobCreate(BaseModel):
    company: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]
    # Upper bound is MAX_JD_CHARS, checked in the route (it's a setting).
    jd_text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    url: HttpUrl | None = None


class JobUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: JobStatus


class RequirementOut(BaseModel):
    id: int
    text: str
    priority: Priority
    category: Category
    ordinal: int


class LatestAnalysis(BaseModel):
    """The newest fit analysis of a job, as shown in the tracker."""

    id: int
    overall_score: int
    degraded: bool
    created_at: datetime


class JobSummary(BaseModel):
    id: int
    company: str
    title: str
    url: str | None
    status: JobStatus
    requirement_count: int
    analysis_count: int
    latest_analysis: LatestAnalysis | None
    created_at: datetime
    # Only the status is editable, so for now this is the time of the last status change.
    updated_at: datetime


class JobOut(BaseModel):
    id: int
    company: str
    title: str
    url: str | None
    status: JobStatus
    jd_text: str
    created_at: datetime
    updated_at: datetime
    requirements: list[RequirementOut]
