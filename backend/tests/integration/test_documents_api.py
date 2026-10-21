import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, func, select, text
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.db import get_db
from app.deps import get_current_user_id
from app.main import create_app
from app.models import Chunk, Document

pytestmark = pytest.mark.integration

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
RESUME = (FIXTURES / "resume.md").read_bytes()


@pytest.fixture(scope="module")
def engine(alembic_config: Config, test_db_url: URL) -> Iterator[Engine]:
    command.upgrade(alembic_config, "head")
    engine = create_engine(test_db_url)
    yield engine
    engine.dispose()


@pytest.fixture
def db(engine: Engine) -> Iterator[Session]:
    with Session(engine) as session:
        yield session


@pytest.fixture
def user_id() -> uuid.UUID:
    # A fresh user per test keeps tests independent without truncating tables.
    return uuid.uuid4()


def _client(engine: Engine, user_id: uuid.UUID, **settings: object) -> TestClient:
    app = create_app()
    make_session = sessionmaker(engine, expire_on_commit=False)

    def override_db() -> Iterator[Session]:
        with make_session() as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_current_user_id] = lambda: user_id
    if settings:
        app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, **settings)
    return TestClient(app)


@pytest.fixture
def api(engine: Engine, user_id: uuid.UUID) -> TestClient:
    return _client(engine, user_id)


def _upload(api: TestClient, name: str, data: bytes, kind: str = "resume"):
    return api.post("/documents", data={"kind": kind}, files={"file": (name, data)})


def _document_count(db: Session, user_id: uuid.UUID) -> int:
    return db.scalar(select(func.count(Document.id)).where(Document.user_id == user_id))


def test_upload_stores_chunks_without_embeddings(
    api: TestClient, db: Session, user_id: uuid.UUID
) -> None:
    response = _upload(api, "resume.md", RESUME)

    assert response.status_code == 201
    body = response.json()
    assert body["created"] is True
    assert body["replaced_document_id"] is None
    assert body["document"]["chunk_count"] == 11

    chunks = db.scalars(
        select(Chunk).where(Chunk.document_id == body["document"]["id"]).order_by(Chunk.ordinal)
    ).all()
    assert len(chunks) == 11
    assert all(c.user_id == user_id and c.embedding is None for c in chunks)
    # The generated tsv column makes chunks keyword-searchable straight away.
    hits = db.scalars(
        select(Chunk.section).where(
            Chunk.user_id == user_id,
            Chunk.tsv.bool_op("@@")(text("plainto_tsquery('english', 'kubernetes')")),
        )
    ).all()
    assert "Skills" in hits
    assert any("Harbor Freight Analytics" in section for section in hits)


@pytest.mark.parametrize("name", ["resume.md", "resume.docx", "resume.pdf"])
def test_every_format_uploads(api: TestClient, name: str) -> None:
    response = _upload(api, name, (FIXTURES / name).read_bytes())

    assert response.status_code == 201
    assert response.json()["document"]["chunk_count"] == 11


def test_reupload_of_same_content_is_a_noop(
    api: TestClient, db: Session, user_id: uuid.UUID
) -> None:
    first = _upload(api, "resume.md", RESUME).json()
    # Different bytes, same text after normalization (CRLF line endings, trailing spaces).
    again = _upload(api, "resume.md", RESUME.replace(b"\n", b"  \r\n"))

    assert again.status_code == 200
    assert again.json()["created"] is False
    assert again.json()["document"]["id"] == first["document"]["id"]
    assert _document_count(db, user_id) == 1


def test_edited_file_replaces_previous_version(
    api: TestClient, db: Session, user_id: uuid.UUID
) -> None:
    old_id = _upload(api, "resume.md", RESUME).json()["document"]["id"]
    edited = RESUME.replace(b"Kafka processing 50k", b"Kafka processing 80k")

    response = _upload(api, "resume.md", edited)

    assert response.status_code == 201
    assert response.json()["replaced_document_id"] == old_id
    assert _document_count(db, user_id) == 1
    assert db.scalar(select(func.count(Chunk.id)).where(Chunk.document_id == old_id)) == 0
    assert db.scalar(select(func.count(Chunk.id)).where(Chunk.text.contains("80k"))) >= 1


def test_same_filename_as_other_kind_is_not_replaced(
    api: TestClient, db: Session, user_id: uuid.UUID
) -> None:
    _upload(api, "cv.md", RESUME, kind="resume")
    _upload(api, "cv.md", (FIXTURES / "notes.md").read_bytes(), kind="notes")

    assert _document_count(db, user_id) == 2


def test_documents_are_scoped_to_the_user(engine: Engine, api: TestClient) -> None:
    _upload(api, "resume.md", RESUME)
    other = _client(engine, uuid.uuid4())

    assert other.get("/documents").json() == []
    # The same content is a new document for another user, not a dedup hit.
    assert _upload(other, "resume.md", RESUME).status_code == 201


def test_list_documents(api: TestClient) -> None:
    _upload(api, "resume.md", RESUME)
    _upload(api, "notes.md", (FIXTURES / "notes.md").read_bytes(), kind="notes")

    documents = api.get("/documents").json()

    assert [d["filename"] for d in documents] == ["notes.md", "resume.md"]
    assert [d["chunk_count"] for d in documents] == [4, 11]


@pytest.mark.parametrize(
    ("name", "data", "kind", "status"),
    [
        ("virus.exe", b"MZ...", "resume", 415),
        ("empty.md", b"", "resume", 422),
        ("blank.md", b"  \n\n  ", "notes", 422),
        ("broken.pdf", b"not a pdf", "resume", 422),
        ("resume.md", RESUME, "cover_letter", 422),
    ],
)
def test_bad_uploads_are_rejected(
    api: TestClient, db: Session, user_id: uuid.UUID, name: str, data: bytes, kind: str, status: int
) -> None:
    assert _upload(api, name, data, kind).status_code == status
    assert _document_count(db, user_id) == 0


def test_oversized_upload_is_rejected(engine: Engine, user_id: uuid.UUID) -> None:
    api = _client(engine, user_id, max_upload_bytes=100)

    assert _upload(api, "resume.md", RESUME).status_code == 413
