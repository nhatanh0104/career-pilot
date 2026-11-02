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
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base
from app.models.jobs import Job, _in

GENERATED_KINDS = ("cover_letter", "resume_suggestions")
CLAIM_VERDICTS = ("supported", "partial", "unsupported", "no_claim")


class GeneratedDoc(Base):
    """One generated cover letter or set of résumé suggestions for a job, with every claim's
    citations and verifier verdict. Regenerating adds a row; history is kept."""

    __tablename__ = "generated_docs"
    __table_args__ = (
        CheckConstraint(_in("kind", GENERATED_KINDS), name="kind"),
        Index("ix_generated_docs_job_id_kind_created_at", "job_id", "kind", "created_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    job_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("jobs.id", ondelete="CASCADE"))
    # Denormalized from jobs so every query can filter by user directly.
    user_id: Mapped[uuid.UUID] = mapped_column(UUID, index=True)
    kind: Mapped[str] = mapped_column(String(32))
    # {"claims": [{text, paragraph, requirement_id, evidence_chunk_ids, verdict, reason,
    # flags}]}. Chunk ids have no FK (like requirement_matches): readers flag missing ones.
    content: Mapped[dict[str, Any]] = mapped_column(JSONB)
    model: Mapped[str] = mapped_column(String(128))
    prompt_version: Mapped[str] = mapped_column(String(32))
    verifier_model: Mapped[str] = mapped_column(String(128))
    verifier_prompt_version: Mapped[str] = mapped_column(String(32))
    # True when retrieval fell back to keyword-only (query embedding failed or no key).
    degraded: Mapped[bool] = mapped_column(default=False, server_default="false")
    # Generation + verification.
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(10, 6), default=0, server_default="0")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    job: Mapped[Job] = relationship()
