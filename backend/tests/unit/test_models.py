from sqlalchemy import Computed

from app.db import Base
from app.models import EMBEDDING_DIM, Chunk


def test_metadata_has_all_tables() -> None:
    assert set(Base.metadata.tables) == {
        "documents",
        "chunks",
        "jobs",
        "requirements",
        "llm_calls",
        "fit_analyses",
        "requirement_matches",
        "generated_docs",
        "interview_sessions",
        "interview_turns",
        "app_users",
    }


def test_chunk_embedding_matches_voyage_dimension() -> None:
    assert EMBEDDING_DIM == 1024
    assert Chunk.__table__.c.embedding.type.dim == EMBEDDING_DIM


def test_chunk_tsv_is_generated_by_postgres() -> None:
    computed = Chunk.__table__.c.tsv.computed

    assert isinstance(computed, Computed)
    assert computed.persisted
    # The explicit config makes to_tsvector immutable, which generated columns require.
    assert "to_tsvector('english'" in str(computed.sqltext)


def test_chunk_indexes_use_hnsw_cosine_and_gin() -> None:
    indexes = {index.name: index for index in Chunk.__table__.indexes}

    hnsw = indexes["ix_chunks_embedding_hnsw"]
    assert hnsw.dialect_options["postgresql"]["using"] == "hnsw"
    assert hnsw.dialect_options["postgresql"]["ops"] == {"embedding": "vector_cosine_ops"}
    assert indexes["ix_chunks_tsv"].dialect_options["postgresql"]["using"] == "gin"
