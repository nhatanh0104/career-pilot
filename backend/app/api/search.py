import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import get_current_user_id
from app.embeddings.voyage import Embedder, EmbeddingError, get_embedder
from app.ratelimit import SEARCH_LIMIT
from app.retrieval.search import TOP_K, search
from app.schemas.search import SearchMode, SearchResponse

router = APIRouter(prefix="/search", tags=["search"])


@router.get("", dependencies=[Depends(SEARCH_LIMIT)])
def search_chunks(
    q: Annotated[str, Query(min_length=1, max_length=500)],
    session: Annotated[Session, Depends(get_db)],
    user_id: Annotated[uuid.UUID, Depends(get_current_user_id)],
    embedder: Annotated[Embedder | None, Depends(get_embedder)],
    mode: SearchMode = "hybrid",
    k: Annotated[int, Query(ge=1, le=20)] = TOP_K,
) -> SearchResponse:
    try:
        return search(session, embedder, user_id, q, mode=mode, top_k=k)
    except EmbeddingError as exc:
        # Only vector mode raises; hybrid falls back to keyword search instead.
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Embeddings are unavailable."
        ) from exc
