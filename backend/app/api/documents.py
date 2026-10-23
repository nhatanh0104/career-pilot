import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import get_db
from app.deps import get_current_user_id
from app.embeddings.voyage import Embedder, get_embedder
from app.ingestion.parsers import ParseError, UnsupportedFileType
from app.ingestion.service import ingest_document, list_documents
from app.schemas.documents import DocumentKind, DocumentOut, UploadResult

router = APIRouter(prefix="/documents", tags=["documents"])

DbSession = Annotated[Session, Depends(get_db)]
UserId = Annotated[uuid.UUID, Depends(get_current_user_id)]


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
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
        result = ingest_document(session, user_id, kind, file.filename or "upload", data, embedder)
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
