from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.coach.taxonomy import WeaknessTag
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


# ---------------------------------------------------------------------- answer evaluation

Score = Annotated[int, Field(ge=1, le=5)]
OutlineItem = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class AnswerScores(BaseModel):
    """1-5 per dimension; the overall score is their mean, computed in code."""

    structure: Score
    relevance: Score
    specificity: Score
    evidence: Score


class AnswerEvaluation(BaseModel):
    """LLM output schema for `evaluate_answer` (the coach loop's final result). Bounds are
    looser than the prompt asks for, so a slightly long answer isn't a retry."""

    feedback: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)
    ]
    # Repeats are dropped in code; the prompt asks for at most 4.
    weakness_tags: list[WeaknessTag] = Field(default_factory=list, max_length=8)
    scores: AnswerScores
    improved_answer_outline: list[OutlineItem] = Field(min_length=1, max_length=8)
    # "C12" labels of excerpts the candidate could have used; validated in code.
    evidence_chunk_ids: list[str] = Field(default_factory=list, max_length=MAX_CITATIONS_ACCEPTED)


class SearchExperienceArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=2, max_length=200)
    ] = Field(description="What to look for, e.g. a skill, project or claim from the answer.")


class GetRequirementArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirement: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10)
    ] = Field(description='The requirement label, e.g. "R2".')


class GetWeaknessHistoryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=5, ge=1, le=10, description="How many earlier answers to read.")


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


class CoachStepOut(BaseModel):
    """One tool call the coach made, for the "how the coach checked" view."""

    tool: str
    # E.g. the search query or the requirement label.
    detail: str
    ok: bool


class TurnEvaluationOut(BaseModel):
    scores: AnswerScores
    # Mean of the four scores, one decimal.
    overall: float
    weakness_tags: list[WeaknessTag]
    feedback: str
    improved_answer_outline: list[str]
    # Excerpts the candidate could have used.
    evidence: list[EvidenceOut]
    # What the citation validator changed; also "source_removed" when a cited chunk is gone.
    flags: list[str]
    model: str
    prompt_version: str
    evaluated_at: datetime
    steps: list[CoachStepOut]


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
    # Null until the answer is evaluated; cleared when the answer changes.
    evaluation: TurnEvaluationOut | None


class InterviewSummary(BaseModel):
    id: int
    job_id: int
    model: str
    prompt_version: str
    degraded: bool
    question_count: int
    answered_count: int
    evaluated_count: int
    # Mean overall score of the evaluated answers; null before the first evaluation.
    average_score: float | None
    created_at: datetime


class InterviewOut(InterviewSummary):
    job_title: str
    job_company: str
    turns: list[TurnOut]
