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
    # Chunks with an embedding; below chunk_count until `make embed` catches up.
    embedded_count: int
    created_at: datetime


class UploadResult(BaseModel):
    document: DocumentOut
    # False when identical content was already stored: the upload was a no-op.
    created: bool
    # True when every chunk has an embedding. False without a Voyage key or if Voyage failed:
    # keyword search still works, and `make embed` fills the embeddings in later.
    embedded: bool
    # Set when an edited version of the same file (same kind + filename) was replaced.
    replaced_document_id: int | None = None
