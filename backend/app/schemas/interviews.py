from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.schemas.fit import MAX_CITATIONS_ACCEPTED, EvidenceOut
from app.schemas.jobs import Priority

# Mirrors INTERVIEW_KINDS in app/models/interviews.py (the CHECK constraint).
InterviewKind = Literal["behavioral", "technical"]

MIN_QUESTIONS = 3
MAX_QUESTIONS = 8
DEFAULT_QUESTIONS = 5
MAX_ANSWER_CHARS = 6000


# ---------------------------------------------------------------------- LLM output


class QuestionLLM(BaseModel):
    # "R3": the label the prompt gave the requirement, mapped back to its id in code. No
    # pattern: an unknown or malformed label is dropped by the validator, not retried.
    requirement: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    kind: InterviewKind
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=10, max_length=500)
    ]
    rubric_hints: list[
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    ] = Field(min_length=1, max_length=6)
    # "C12" labels of excerpts the question refers to; validated in code like every citation.
    evidence_chunk_ids: list[str] = Field(default_factory=list, max_length=MAX_CITATIONS_ACCEPTED)


class InterviewQuestionSet(BaseModel):
    """LLM output schema for `generate_interview_questions`: one question per listed
    requirement."""

    # Slack above MAX_QUESTIONS: extras are dropped by the validator, not retried.
    questions: list[QuestionLLM] = Field(min_length=1, max_length=2 * MAX_QUESTIONS)


# ---------------------------------------------------------------------- API


class StartInterviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_count: int = Field(default=DEFAULT_QUESTIONS, ge=MIN_QUESTIONS, le=MAX_QUESTIONS)


class AnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_ANSWER_CHARS)
    ]


class TurnRequirement(BaseModel):
    id: int
    text: str
    priority: Priority


class TurnOut(BaseModel):
    id: int
    ordinal: int
    kind: InterviewKind
    question: str
    rubric_hints: list[str]
    requirement: TurnRequirement
    evidence: list[EvidenceOut]
    # What the citation validator changed; also "source_removed" when a cited chunk is gone.
    flags: list[str]
    answer: str | None
    answered_at: datetime | None
    # Answer evaluation; null until the answer has been evaluated.
    scores: dict[str, Any] | None
    weakness_tags: list[str] | None
    feedback: str | None


class InterviewSummary(BaseModel):
    id: int
    job_id: int
    model: str
    prompt_version: str
    degraded: bool
    question_count: int
    answered_count: int
    created_at: datetime


class InterviewOut(InterviewSummary):
    job_title: str
    job_company: str
    turns: list[TurnOut]
