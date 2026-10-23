"""Fill in chunk embeddings, at upload time or later as a backfill (`make embed`)."""

import argparse
import logging
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_sessionmaker
from app.embeddings.voyage import BATCH_SIZE, Embedder, EmbeddingNotConfigured, build_embedder
from app.models import Chunk

logger = logging.getLogger(__name__)


def embedding_input(chunk: Chunk) -> str:
    # Same text the `tsv` column indexes, so vector and keyword search see the same content.
    return f"{chunk.section}\n{chunk.text}" if chunk.section else chunk.text


def embed_pending(
    session: Session,
    embedder: Embedder,
    *,
    user_id: uuid.UUID | None = None,
    document_id: int | None = None,
) -> int:
    """Embed chunks that have no embedding yet; returns how many were embedded.

    Commits after each batch, so a failure partway through (raised as `EmbeddingError`)
    keeps the batches already done and a rerun picks up the rest.
    """
    query = select(Chunk).where(Chunk.embedding.is_(None)).order_by(Chunk.id).limit(BATCH_SIZE)
    if user_id is not None:
        query = query.where(Chunk.user_id == user_id)
    if document_id is not None:
        query = query.where(Chunk.document_id == document_id)

    done = 0
    while chunks := session.scalars(query).all():
        vectors = embedder.embed_documents([embedding_input(chunk) for chunk in chunks])
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk.embedding = vector
        session.commit()
        done += len(chunks)
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed all chunks that have no embedding yet.")
    parser.add_argument("--user-id", type=uuid.UUID, help="only this user's chunks")
    args = parser.parse_args()
    logging.basicConfig(level=get_settings().log_level)

    try:
        embedder = build_embedder(get_settings())
    except EmbeddingNotConfigured as exc:
        raise SystemExit(f"{exc} Set it in backend/.env first.") from exc
    try:
        with get_sessionmaker()() as session:
            count = embed_pending(session, embedder, user_id=args.user_id)
    finally:
        embedder.close()
    print(f"Embedded {count} chunks.")


if __name__ == "__main__":
    main()
