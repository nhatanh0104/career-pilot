from typing import Literal

from pydantic import BaseModel

from app.schemas.documents import DocumentKind

SearchMode = Literal["hybrid", "vector", "keyword"]


class SearchHit(BaseModel):
    chunk_id: int
    document_id: int
    filename: str
    kind: DocumentKind
    section: str
    text: str
    # RRF score in hybrid mode; 1 / (60 + rank) of the single list otherwise.
    score: float
    # 1-based rank in each candidate list, None when the chunk wasn't in it.
    vector_rank: int | None
    keyword_rank: int | None


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    # True when hybrid search fell back to keyword-only because embedding the query failed.
    degraded: bool = False
    hits: list[SearchHit]
