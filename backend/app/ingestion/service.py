"""Store an uploaded file as a document + chunks, then embed them (via `embed.py`)."""

import logging
import uuid
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.embeddings.voyage import Embedder, EmbeddingError
from app.ingestion.chunker import chunk_document
from app.ingestion.embed import embed_pending
from app.ingestion.normalize import content_hash
from app.ingestion.parsers import ParseError, parse
from app.models import Chunk, Document
from app.schemas.documents import DocumentKind, DocumentOut, UploadResult

logger = logging.getLogger(__name__)

# Chunk count and embedded-chunk count, so a backlog of unembedded chunks is visible.
_COUNTS = (func.count(Chunk.id), func.count(Chunk.embedding))


@dataclass(frozen=True)
class IngestLimits:
    max_chars: int
    max_chunks: int
    max_documents: int


class DocumentTooLarge(ParseError):
    pass


class TooManyDocuments(Exception):
    """The user already has the maximum number of documents; the message is displayable."""


def ingest_document(
    session: Session,
    user_id: uuid.UUID,
    kind: DocumentKind,
    filename: str,
    data: bytes,
    embedder: Embedder | None = None,
    limits: IngestLimits | None = None,
) -> UploadResult:
    """Parse, chunk, store and embed a file. Raises `ParseError` subclasses for bad input.

    - Same content already stored for this user: no-op, returns the existing document
      (after retrying any embeddings it's missing).
    - Same kind + filename with new content: the old document (and, via ON DELETE CASCADE,
      its chunks) is replaced in the same transaction, so stale bullets can't be retrieved.

    Chunks are committed before embedding. Without an embedder, or if Voyage fails, the
    upload still succeeds with `embedded=False`: chunks are keyword-searchable straight away
    and `make embed` fills in the embeddings later.

    `limits` (the API passes them; scripts and evals don't) cap the text, the chunks and the
    user's document count: `DocumentTooLarge` / `TooManyDocuments`, nothing stored.
    """
    parsed = parse(filename, data)
    if limits and len(parsed.text) > limits.max_chars:
        raise DocumentTooLarge(
            f"The document has more than {limits.max_chars:,} characters of text. "
            "Split it or trim it to the parts about your experience."
        )
    digest = content_hash(parsed.text)

    if existing := _find_by_hash(session, user_id, digest):
        _embed_document(session, embedder, existing.id)
        return _upload_result(session, existing, created=False)

    drafts = chunk_document(parsed, kind, fallback_section=Path(filename).stem)
    if limits and len(drafts) > limits.max_chunks:
        raise DocumentTooLarge(
            f"The document splits into {len(drafts)} sections, more than the "
            f"{limits.max_chunks} allowed. Split it into smaller files."
        )

    previous = session.scalars(
        select(Document).where(
            Document.user_id == user_id, Document.kind == kind, Document.filename == filename
        )
    ).all()
    replaced_ids = [old.id for old in previous]
    if limits:
        count = session.scalar(
            select(func.count()).select_from(Document).where(Document.user_id == user_id)
        )
        if (count or 0) - len(previous) >= limits.max_documents:
            raise TooManyDocuments(
                f"You can keep up to {limits.max_documents} documents. Delete one first."
            )
    for old in previous:
        session.delete(old)

    document = Document(
        user_id=user_id,
        kind=kind,
        filename=filename,
        content_hash=digest,
        storage_path=None,  # TODO: keep the original file in Supabase Storage (deferred from D10)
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
            return _upload_result(session, existing, created=False)
        raise

    # Ids and counts only: résumé text is never logged.
    logger.info(
        "ingested document id=%s kind=%s chunks=%s replaced=%s",
        document.id,
        kind,
        len(drafts),
        replaced_ids,
    )
    _embed_document(session, embedder, document.id)
    return _upload_result(
        session,
        document,
        created=True,
        replaced_document_id=replaced_ids[-1] if replaced_ids else None,
    )


def list_documents(session: Session, user_id: uuid.UUID) -> list[DocumentOut]:
    rows = session.execute(
        select(Document, *_COUNTS)
        .outerjoin(Chunk)
        .where(Document.user_id == user_id)
        .group_by(Document.id)
        .order_by(Document.created_at.desc(), Document.id.desc())
    ).all()
    return [_document_out(document, chunks, embedded) for document, chunks, embedded in rows]


def embed_document(
    session: Session, embedder: Embedder, user_id: uuid.UUID, document_id: int
) -> DocumentOut | None:
    """Embed the document's chunks that have no embedding yet (a retry after Voyage failed or
    no key was set at upload time). Returns the updated document, or None if the user has no
    such document.

    Raises `EmbeddingError` if Voyage fails; batches finished before the failure are kept.
    """
    document = session.scalar(
        select(Document).where(Document.id == document_id, Document.user_id == user_id)
    )
    if document is None:
        return None
    try:
        embed_pending(session, embedder, document_id=document.id)
    except EmbeddingError:
        session.rollback()
        raise
    return _document_out(document, *_counts(session, document.id))


def _embed_document(session: Session, embedder: Embedder | None, document_id: int) -> None:
    if embedder is None:
        return
    try:
        embed_pending(session, embedder, document_id=document_id)
    except EmbeddingError as exc:
        session.rollback()
        logger.warning("embedding failed for document id=%s: %s", document_id, exc)


def _find_by_hash(session: Session, user_id: uuid.UUID, digest: str) -> Document | None:
    return session.scalar(
        select(Document).where(Document.user_id == user_id, Document.content_hash == digest)
    )


def _upload_result(
    session: Session, document: Document, created: bool, replaced_document_id: int | None = None
) -> UploadResult:
    chunks, embedded = _counts(session, document.id)
    return UploadResult(
        document=_document_out(document, chunks, embedded),
        created=created,
        embedded=embedded == chunks,
        replaced_document_id=replaced_document_id,
    )


def _counts(session: Session, document_id: int) -> tuple[int, int]:
    """(chunks, embedded chunks) for one document."""
    chunks, embedded = session.execute(
        select(*_COUNTS).where(Chunk.document_id == document_id)
    ).one()
    return chunks, embedded


def _document_out(document: Document, chunk_count: int, embedded_count: int) -> DocumentOut:
    return DocumentOut(
        id=document.id,
        kind=document.kind,
        filename=document.filename,
        content_hash=document.content_hash,
        chunk_count=chunk_count,
        embedded_count=embedded_count,
        created_at=document.created_at,
    )
