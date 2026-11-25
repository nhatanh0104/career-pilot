import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Response, UploadFile, status
from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import get_db
from app.deps import get_current_user_id
from app.embeddings.voyage import Embedder, EmbeddingError, get_embedder
from app.ingestion.parsers import ParseError, UnsupportedFileType
from app.ingestion.service import (
    IngestLimits,
    TooManyDocuments,
    embed_document,
    ingest_document,
    list_documents,
)
from app.models import Document
from app.ratelimit import UPLOAD_LIMIT
from app.schemas.documents import DocumentKind, DocumentOut, UploadResult

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

DbSession = Annotated[Session, Depends(get_db)]
UserId = Annotated[uuid.UUID, Depends(get_current_user_id)]


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(UPLOAD_LIMIT)],
    responses={200: {"description": "Identical content was already stored; nothing changed."}},
)
def upload_document(
    file: UploadFile,
    kind: Annotated[DocumentKind, Form()],
    response: Response,
    session: DbSession,
    user_id: UserId,
    settings: Annotated[Settings, Depends(get_settings)],
    embedder: Annotated[Embedder | None, Depends(get_embedder)],
) -> UploadResult:
    # Read one byte past the limit to detect oversized files without trusting headers.
    data = file.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"File is larger than {settings.max_upload_bytes // (1024 * 1024)} MB.",
        )

    try:
        result = ingest_document(
            session,
            user_id,
            kind,
            file.filename or "upload",
            data,
            embedder,
            limits=IngestLimits(
                max_chars=settings.max_document_chars,
                max_chunks=settings.max_chunks_per_document,
                max_documents=settings.max_documents_per_user,
            ),
        )
    except TooManyDocuments as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except UnsupportedFileType as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc)) from exc
    except ParseError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    if not result.created:
        response.status_code = status.HTTP_200_OK
    return result


@router.get("")
def get_documents(session: DbSession, user_id: UserId) -> list[DocumentOut]:
    return list_documents(session, user_id)


@router.post("/{document_id}/embed", dependencies=[Depends(UPLOAD_LIMIT)])
def retry_embedding(
    document_id: int,
    session: DbSession,
    user_id: UserId,
    embedder: Annotated[Embedder | None, Depends(get_embedder)],
) -> DocumentOut:
    """Embed the document's chunks that are still missing an embedding.

    Uploads succeed even when Voyage fails; this is the retry. A no-op when every chunk is
    already embedded.
    """
    if embedder is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Embeddings are not configured on the server."
        )
    try:
        document = embed_document(session, embedder, user_id, document_id)
    except EmbeddingError as exc:
        logger.warning("embedding retry failed for document id=%s: %s", document_id, exc)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The embedding service is busy or unreachable. Try again in a minute.",
        ) from exc
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
    return document


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: int, session: DbSession, user_id: UserId) -> None:
    """Delete a document and its chunks (ON DELETE CASCADE).

    Past analyses keep their levels and scores; evidence they cited from this document is
    reported as `source_removed`.
    """
    deleted = session.execute(
        delete(Document).where(Document.id == document_id, Document.user_id == user_id)
    ).rowcount
    if not deleted:
        # Same answer for "doesn't exist" and "someone else's": ids don't leak.
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
    session.commit()
