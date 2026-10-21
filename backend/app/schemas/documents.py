from datetime import datetime
from typing import Literal

from pydantic import BaseModel

# Mirrors the CHECK constraint on documents.kind.
DocumentKind = Literal["resume", "notes"]


class DocumentOut(BaseModel):
    id: int
    kind: DocumentKind
    filename: str
    content_hash: str
    chunk_count: int
    created_at: datetime


class UploadResult(BaseModel):
    document: DocumentOut
    # False when identical content was already stored: the upload was a no-op.
    created: bool
    # Set when an edited version of the same file (same kind + filename) was replaced.
    replaced_document_id: int | None = None
