"""Helpers shared by routes that return a job's cited evidence."""

import uuid
from collections.abc import Iterable

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Chunk, Document, Job
from app.schemas.fit import EvidenceOut


def load_evidence(
    session: Session, user_id: uuid.UUID, chunk_ids: Iterable[int]
) -> dict[int, EvidenceOut]:
    """The user's chunks among `chunk_ids`, with their document. Ids that are missing from the
    result were deleted (their document was removed or replaced): callers flag
    `source_removed`."""
    ids = set(chunk_ids)
    if not ids:
        return {}
    rows = session.execute(
        select(Chunk, Document.filename, Document.kind)
        .join(Document)
        .where(Chunk.id.in_(ids), Chunk.user_id == user_id)
    ).all()
    return {
        chunk.id: EvidenceOut(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            filename=filename,
            kind=kind,
            section=chunk.section,
            text=chunk.text,
        )
        for chunk, filename, kind in rows
    }


def require_job(session: Session, user_id: uuid.UUID, job_id: int) -> None:
    # Same answer for "doesn't exist" and "someone else's": ids don't leak.
    if session.scalar(select(Job.id).where(Job.id == job_id, Job.user_id == user_id)) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found.")
