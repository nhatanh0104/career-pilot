import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.coach.taxonomy import WEAKNESS_TAGS
from app.db import Base
from app.models.jobs import Job, Requirement, _in

INTERVIEW_KINDS = ("behavioral", "technical")


def _tags_check() -> str:
    tags = ", ".join(repr(t) for t in WEAKNESS_TAGS)
    return f"weakness_tags <@ ARRAY[{tags}]::text[]"


class InterviewSession(Base):
    """One mock-interview session for a job: a fixed set of questions written up front.
    Starting again adds a session; history is kept. Progress is derived from the turns."""

    __tablename__ = "interview_sessions"
    __table_args__ = (Index("ix_interview_sessions_job_id_created_at", "job_id", "created_at"),)

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    job_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("jobs.id", ondelete="CASCADE"))
    # Denormalized from jobs so every query can filter by user directly.
    user_id: Mapped[uuid.UUID] = mapped_column(UUID, index=True)
    # The question writer.
    model: Mapped[str] = mapped_column(String(128))
    prompt_version: Mapped[str] = mapped_column(String(32))
    # True when retrieval fell back to keyword-only (query embedding failed or no key).
    degraded: Mapped[bool] = mapped_column(default=False, server_default="false")
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6), default=0, server_default="0")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    job: Mapped[Job] = relationship()
    turns: Mapped[list["InterviewTurn"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="InterviewTurn.ordinal",
    )


class InterviewTurn(Base):
    """One question of a session and the candidate's answer. The evaluation columns
    (`scores` … `evaluated_at`) stay null until the answer is evaluated by the coach, and are
    cleared when the answer changes."""

    __tablename__ = "interview_turns"
    __table_args__ = (
        CheckConstraint(_in("kind", INTERVIEW_KINDS), name="kind"),
        # The taxonomy is fixed on purpose (`app.coach.taxonomy`): counts across sessions
        # only mean something if the tags don't drift.
        CheckConstraint(_tags_check(), name="weakness_tags"),
        UniqueConstraint("session_id", "ordinal"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    session_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("interview_sessions.id", ondelete="CASCADE")
    )
    user_id: Mapped[uuid.UUID] = mapped_column(UUID, index=True)
    requirement_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("requirements.id", ondelete="CASCADE"), index=True
    )
    ordinal: Mapped[int]
    kind: Mapped[str] = mapped_column(String(16))
    question: Mapped[str] = mapped_column(Text)
    # What a strong answer covers; shown on request and given to the evaluator.
    rubric_hints: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list, server_default="{}")
    # Chunks the question refers to (validated: all were shown to the model). No FK on array
    # elements: readers flag `source_removed` for missing ids.
    evidence_chunk_ids: Mapped[list[int]] = mapped_column(
        ARRAY(BigInteger), default=list, server_default="{}"
    )
    # What the citation validator changed, e.g. "invalid_citation:C99".
    flags: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list, server_default="{}")
    answer: Mapped[str | None] = mapped_column(Text)
    answered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Answer evaluation (the coach, `app.coach.evaluate`); null until then.
    # {structure, relevance, specificity, evidence}: 1-5 each.
    scores: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    # Their mean, computed in code; stored so aggregates don't re-derive it.
    overall_score: Mapped[Decimal | None] = mapped_column(Numeric(3, 1))
    weakness_tags: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    feedback: Mapped[str | None] = mapped_column(Text)
    improved_answer_outline: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    # Excerpts the candidate could have used (validated: all were shown to the coach). No FK:
    # readers flag `source_removed`.
    evaluation_chunk_ids: Mapped[list[int] | None] = mapped_column(ARRAY(BigInteger))
    evaluation_flags: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    # The coach's tool calls: [{iteration, tool, args, ok, error, chunk_ids}], no excerpt text.
    coach_steps: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB)
    evaluation_model: Mapped[str | None] = mapped_column(String(128))
    evaluation_prompt_version: Mapped[str | None] = mapped_column(String(32))
    evaluation_cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(10, 6))
    evaluated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    session: Mapped[InterviewSession] = relationship(back_populates="turns")
    requirement: Mapped[Requirement] = relationship()

    def clear_evaluation(self) -> None:
        """Called when the answer changes: a score never sits next to an answer it didn't
        grade."""
        for column in EVALUATION_COLUMNS:
            setattr(self, column, None)


EVALUATION_COLUMNS = (
    "scores",
    "overall_score",
    "weakness_tags",
    "feedback",
    "improved_answer_outline",
    "evaluation_chunk_ids",
    "evaluation_flags",
    "coach_steps",
    "evaluation_model",
    "evaluation_prompt_version",
    "evaluation_cost_usd",
    "evaluated_at",
)
