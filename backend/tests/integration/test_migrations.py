import uuid

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, delete, select, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import EMBEDDING_DIM, Chunk, Document, Job

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def migrated_session(alembic_config: Config, test_db_url: URL):
    # Full round trip first: a downgrade that doesn't undo the upgrade fails here.
    command.upgrade(alembic_config, "head")
    command.downgrade(alembic_config, "base")
    command.upgrade(alembic_config, "head")

    engine = create_engine(test_db_url)
    with Session(engine) as session:
        yield session
    engine.dispose()


def test_models_match_migrations(alembic_config: Config, migrated_session: Session) -> None:
    # Raises if the models have changes no migration covers.
    command.check(alembic_config)


def test_rls_enabled_on_all_tables(migrated_session: Session) -> None:
    rows = migrated_session.execute(
        text(
            "SELECT relname, relrowsecurity FROM pg_class "
            "WHERE relname IN ('documents', 'chunks', 'jobs', 'requirements', 'llm_calls', "
            "'fit_analyses', 'requirement_matches', 'generated_docs')"
        )
    ).all()

    assert len(rows) == 8
    assert all(enabled for _, enabled in rows)


def test_chunk_round_trip_with_vector_and_tsv(migrated_session: Session) -> None:
    user_id = uuid.uuid4()
    document = Document(user_id=user_id, kind="resume", filename="cv.md", content_hash="a" * 64)
    document.chunks = [
        Chunk(
            user_id=user_id,
            section="Acme Corp — Backend Engineer",
            ordinal=0,
            text="Migrated services to Kubernetes and cut deploy time by 40%.",
            token_count=12,
            embedding=[1.0] + [0.0] * (EMBEDDING_DIM - 1),
        )
    ]
    migrated_session.add(document)
    migrated_session.commit()

    keyword_hit = migrated_session.scalar(
        select(Chunk.id).where(
            Chunk.tsv.bool_op("@@")(text("plainto_tsquery('english', 'kubernetes')"))
        )
    )
    assert keyword_hit == document.chunks[0].id

    query = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
    distance = migrated_session.scalar(select(Chunk.embedding.cosine_distance(query)))
    assert distance == pytest.approx(0.0)

    # ON DELETE CASCADE: removing the document removes its chunks.
    migrated_session.execute(delete(Document).where(Document.id == document.id))
    migrated_session.commit()
    assert migrated_session.scalar(select(Chunk.id).where(Chunk.user_id == user_id)) is None


def test_duplicate_upload_is_rejected(migrated_session: Session) -> None:
    user_id = uuid.uuid4()
    for _ in range(2):
        migrated_session.add(
            Document(user_id=user_id, kind="notes", filename="n.md", content_hash="b" * 64)
        )

    with pytest.raises(IntegrityError):
        migrated_session.commit()
    migrated_session.rollback()


def test_check_constraints_reject_unknown_values(migrated_session: Session) -> None:
    migrated_session.add(
        Job(user_id=uuid.uuid4(), company="X", title="Y", jd_text="Z", status="ghosted")
    )

    with pytest.raises(IntegrityError):
        migrated_session.commit()
    migrated_session.rollback()
