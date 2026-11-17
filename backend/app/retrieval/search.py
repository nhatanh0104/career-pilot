"""Hybrid retrieval: top 20 pgvector + top 20 Postgres full-text → RRF (k=60) → top 5.

Every query is filtered by `user_id`. The single-list modes exist for the retrieval eval
(vector vs keyword vs hybrid), so it measures the same code the app runs.
"""

import logging
import uuid
from collections.abc import Sequence

from sqlalchemy import Text, func, select, text
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.orm import Session

from app.embeddings.voyage import Embedder, EmbeddingError, EmbeddingNotConfigured
from app.models import Chunk, Document
from app.retrieval.rrf import RRF_K, rrf_merge
from app.schemas.search import SearchHit, SearchMode, SearchResponse

logger = logging.getLogger(__name__)

CANDIDATES = 20
TOP_K = 5


def vector_search(
    session: Session, user_id: uuid.UUID, query_vec: list[float], limit: int = CANDIDATES
) -> list[int]:
    # HNSW applies the user_id filter after the index scan, so it can return fewer than
    # `limit` rows; iterative scans (pgvector >= 0.8) keep scanning until enough rows match.
    # relaxed_order is fine because the outer ORDER BY re-sorts the rows exactly.
    session.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
    return list(
        session.scalars(
            select(Chunk.id)
            .where(Chunk.user_id == user_id, Chunk.embedding.is_not(None))
            .order_by(Chunk.embedding.cosine_distance(query_vec), Chunk.id)
            .limit(limit)
        )
    )


def keyword_search(
    session: Session, user_id: uuid.UUID, q: str, limit: int = CANDIDATES
) -> list[int]:
    # OR the query's lexemes together. plainto_tsquery ANDs them, so a requirement-length
    # query ("5+ years of Python and distributed systems") would match almost nothing;
    # ts_rank_cd still ranks chunks that match more of the terms higher. A query of only
    # stopwords gives an empty tsquery, which matches nothing.
    tsquery = func.replace(func.plainto_tsquery("english", q).cast(Text), " & ", " | ").cast(
        TSQUERY
    )
    return list(
        session.scalars(
            select(Chunk.id)
            .where(Chunk.user_id == user_id, Chunk.tsv.bool_op("@@")(tsquery))
            .order_by(func.ts_rank_cd(Chunk.tsv, tsquery).desc(), Chunk.id)
            .limit(limit)
        )
    )


def search(
    session: Session,
    embedder: Embedder | None,
    user_id: uuid.UUID,
    q: str,
    mode: SearchMode = "hybrid",
    top_k: int = TOP_K,
) -> SearchResponse:
    """Raises `EmbeddingError` only in vector mode; hybrid degrades to keyword-only."""
    query_vec = None
    degraded = False
    if mode in ("vector", "hybrid"):
        try:
            if embedder is None:
                raise EmbeddingNotConfigured("VOYAGE_API_KEY is not set.")
            query_vec = embedder.embed_query(q)
        except EmbeddingError as exc:
            if mode == "vector":
                raise
            logger.warning("query embedding failed, keyword-only search: %s", exc)
            degraded = True

    return SearchResponse(
        query=q,
        mode=mode,
        degraded=degraded,
        hits=_retrieve(session, user_id, q, query_vec, keyword=mode != "vector", top_k=top_k),
    )


def search_many(
    session: Session,
    embedder: Embedder | None,
    user_id: uuid.UUID,
    queries: Sequence[str],
    top_k: int = TOP_K,
    mode: SearchMode = "hybrid",
) -> tuple[list[list[SearchHit]], bool]:
    """Search for each query (hybrid by default), embedding all of them in one batch.

    Returns the hits per query (same order) and whether retrieval was degraded to
    keyword-only because the queries couldn't be embedded. As in `search`, only hybrid
    degrades; vector mode raises `EmbeddingError`. The single-list modes are for the evals.
    """
    vectors: list[list[float]] | list[None] = [None] * len(queries)
    degraded = False
    if mode in ("vector", "hybrid"):
        try:
            if embedder is None:
                raise EmbeddingNotConfigured("VOYAGE_API_KEY is not set.")
            vectors = embedder.embed_queries(queries)
        except EmbeddingError as exc:
            if mode == "vector":
                raise
            logger.warning("query embedding failed, keyword-only search: %s", exc)
            degraded = True

    hits = [
        _retrieve(session, user_id, q, vec, keyword=mode != "vector", top_k=top_k)
        for q, vec in zip(queries, vectors, strict=True)
    ]
    return hits, degraded


def _retrieve(
    session: Session,
    user_id: uuid.UUID,
    q: str,
    query_vec: list[float] | None,
    keyword: bool,
    top_k: int,
) -> list[SearchHit]:
    """The vector list (when there is a query vector) and/or the keyword list, RRF-merged."""
    vector_ids = vector_search(session, user_id, query_vec) if query_vec is not None else []
    keyword_ids = keyword_search(session, user_id, q) if keyword else []
    ranked = rrf_merge([vector_ids, keyword_ids], k=RRF_K, top_n=top_k)
    return _load_hits(session, ranked, vector_ids, keyword_ids)


def _load_hits(
    session: Session,
    ranked: list[tuple[int, float]],
    vector_ids: list[int],
    keyword_ids: list[int],
) -> list[SearchHit]:
    if not ranked:
        return []
    rows = session.execute(
        select(Chunk, Document.filename, Document.kind)
        .join(Document)
        .where(Chunk.id.in_([chunk_id for chunk_id, _ in ranked]))
    ).all()
    by_id = {chunk.id: (chunk, filename, kind) for chunk, filename, kind in rows}
    vector_rank = {chunk_id: rank for rank, chunk_id in enumerate(vector_ids, start=1)}
    keyword_rank = {chunk_id: rank for rank, chunk_id in enumerate(keyword_ids, start=1)}

    hits = []
    for chunk_id, score in ranked:
        chunk, filename, kind = by_id[chunk_id]
        hits.append(
            SearchHit(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=filename,
                kind=kind,
                section=chunk.section,
                text=chunk.text,
                score=score,
                vector_rank=vector_rank.get(chunk_id),
                keyword_rank=keyword_rank.get(chunk_id),
            )
        )
    return hits
