import uuid
from datetime import datetime
from decimal import Decimal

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
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base
from app.models.jobs import Job, Requirement, _in

MATCH_LEVELS = ("strong", "partial", "none")


class FitAnalysis(Base):
    """One run of the fit pipeline for a job. Re-running adds a row; history is kept."""

    __tablename__ = "fit_analyses"
    __table_args__ = (Index("ix_fit_analyses_job_id_created_at", "job_id", "created_at"),)

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    job_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("jobs.id", ondelete="CASCADE"))
    # Denormalized from jobs so every query can filter by user directly.
    user_id: Mapped[uuid.UUID] = mapped_column(UUID, index=True)
    # 0-100, computed in code (must weighs 2, nice 1), never by the LLM.
    overall_score: Mapped[int]
    model: Mapped[str] = mapped_column(String(128))
    prompt_version: Mapped[str] = mapped_column(String(32))
    # True when retrieval fell back to keyword-only (query embedding failed or no key).
    degraded: Mapped[bool] = mapped_column(default=False, server_default="false")
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6), default=0, server_default="0")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    job: Mapped[Job] = relationship()
    matches: Mapped[list["RequirementMatch"]] = relationship(
        back_populates="analysis",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="RequirementMatch.id",
    )


class RequirementMatch(Base):
    __tablename__ = "requirement_matches"
    __table_args__ = (CheckConstraint(_in("level", MATCH_LEVELS), name="level"),)

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    analysis_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("fit_analyses.id", ondelete="CASCADE"), index=True
    )
    requirement_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("requirements.id", ondelete="CASCADE"), index=True
    )
    level: Mapped[str] = mapped_column(String(8))
    rationale: Mapped[str] = mapped_column(Text)
    # Validated: every id was shown to the model. No FK on array elements, so a chunk can
    # disappear when its document is replaced; readers must tolerate missing ids.
    evidence_chunk_ids: Mapped[list[int]] = mapped_column(
        ARRAY(BigInteger), default=list, server_default="{}"
    )
    # What the citation validator changed, e.g. "invalid_citation:C99", "uncited_strong".
    flags: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list, server_default="{}")

    analysis: Mapped[FitAnalysis] = relationship(back_populates="matches")
    requirement: Mapped[Requirement] = relationship()
