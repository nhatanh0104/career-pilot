"""Store an uploaded file as a document + chunks: the only ingestion code that touches the DB."""

import logging
import uuid
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.ingestion.chunker import chunk_document
from app.ingestion.normalize import content_hash
from app.ingestion.parsers import parse
from app.models import Chunk, Document
from app.schemas.documents import DocumentKind, DocumentOut, UploadResult

logger = logging.getLogger(__name__)


def ingest_document(
    session: Session, user_id: uuid.UUID, kind: DocumentKind, filename: str, data: bytes
) -> UploadResult:
    """Parse, chunk and store a file. Raises `ParseError` subclasses for bad input.

    - Same content already stored for this user: no-op, returns the existing document.
    - Same kind + filename with new content: the old document (and, via ON DELETE CASCADE,
      its chunks) is replaced in the same transaction, so stale bullets can't be retrieved.

    Chunks are stored without embeddings; the embedding step fills them in (D4).
    """
    parsed = parse(filename, data)
    digest = content_hash(parsed.text)

    if existing := _find_by_hash(session, user_id, digest):
        return UploadResult(document=_document_out(session, existing), created=False)

    drafts = chunk_document(parsed, kind, fallback_section=Path(filename).stem)

    previous = session.scalars(
        select(Document).where(
            Document.user_id == user_id, Document.kind == kind, Document.filename == filename
        )
    ).all()
    replaced_ids = [old.id for old in previous]
    for old in previous:
        session.delete(old)

    document = Document(
        user_id=user_id,
        kind=kind,
        filename=filename,
        content_hash=digest,
        storage_path=None,  # TODO(D10): keep the original file in Supabase Storage
        chunks=[
            Chunk(
                user_id=user_id,
                section=draft.section,
                page=draft.page,
                ordinal=draft.ordinal,
                text=draft.text,
                token_count=draft.token_count,
            )
            for draft in drafts
        ],
    )
    session.add(document)
    try:
        session.commit()
    except IntegrityError:
        # A concurrent upload of the same content won the race on UNIQUE(user_id, content_hash).
        session.rollback()
        if existing := _find_by_hash(session, user_id, digest):
            return UploadResult(document=_document_out(session, existing), created=False)
        raise

    # Ids and counts only: résumé text is never logged.
    logger.info(
        "ingested document id=%s kind=%s chunks=%s replaced=%s",
        document.id,
        kind,
        len(drafts),
        replaced_ids,
    )
    return UploadResult(
        document=_document_out(session, document, chunk_count=len(drafts)),
        created=True,
        replaced_document_id=replaced_ids[-1] if replaced_ids else None,
    )


def list_documents(session: Session, user_id: uuid.UUID) -> list[DocumentOut]:
    rows = session.execute(
        select(Document, func.count(Chunk.id))
        .outerjoin(Chunk)
        .where(Document.user_id == user_id)
        .group_by(Document.id)
        .order_by(Document.created_at.desc(), Document.id.desc())
    ).all()
    return [_document_out(session, document, chunk_count=count) for document, count in rows]


def _find_by_hash(session: Session, user_id: uuid.UUID, digest: str) -> Document | None:
    return session.scalar(
        select(Document).where(Document.user_id == user_id, Document.content_hash == digest)
    )


def _document_out(
    session: Session, document: Document, chunk_count: int | None = None
) -> DocumentOut:
    if chunk_count is None:
        chunk_count = session.scalar(
            select(func.count(Chunk.id)).where(Chunk.document_id == document.id)
        )
    return DocumentOut(
        id=document.id,
        kind=document.kind,
        filename=document.filename,
        content_hash=document.content_hash,
        chunk_count=chunk_count or 0,
        created_at=document.created_at,
    )
