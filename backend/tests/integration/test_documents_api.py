import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, func, select, text
from sqlalchemy.orm import Session

from app.models import Chunk, Document
from tests.integration.helpers import (
    FIXTURES,
    RESUME,
    FailingEmbedder,
    FakeEmbedder,
    make_client,
    upload,
)

pytestmark = pytest.mark.integration


def _document_count(db: Session, user_id: uuid.UUID) -> int:
    return db.scalar(select(func.count(Document.id)).where(Document.user_id == user_id))


def test_upload_without_voyage_key_stores_chunks_without_embeddings(
    api: TestClient, db: Session, user_id: uuid.UUID
) -> None:
    response = upload(api, "resume.md", RESUME)

    assert response.status_code == 201
    body = response.json()
    assert body["created"] is True
    assert body["embedded"] is False
    assert body["replaced_document_id"] is None
    assert body["document"]["chunk_count"] == 11
    assert body["document"]["embedded_count"] == 0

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
    response = upload(api, name, (FIXTURES / name).read_bytes())

    assert response.status_code == 201
    assert response.json()["document"]["chunk_count"] == 11


def test_reupload_of_same_content_is_a_noop(
    api: TestClient, db: Session, user_id: uuid.UUID
) -> None:
    first = upload(api, "resume.md", RESUME).json()
    # Different bytes, same text after normalization (CRLF line endings, trailing spaces).
    again = upload(api, "resume.md", RESUME.replace(b"\n", b"  \r\n"))

    assert again.status_code == 200
    assert again.json()["created"] is False
    assert again.json()["document"]["id"] == first["document"]["id"]
    assert _document_count(db, user_id) == 1


def test_edited_file_replaces_previous_version(
    api: TestClient, db: Session, user_id: uuid.UUID
) -> None:
    old_id = upload(api, "resume.md", RESUME).json()["document"]["id"]
    edited = RESUME.replace(b"Kafka processing 50k", b"Kafka processing 80k")

    response = upload(api, "resume.md", edited)

    assert response.status_code == 201
    assert response.json()["replaced_document_id"] == old_id
    assert _document_count(db, user_id) == 1
    assert db.scalar(select(func.count(Chunk.id)).where(Chunk.document_id == old_id)) == 0
    assert db.scalar(select(func.count(Chunk.id)).where(Chunk.text.contains("80k"))) >= 1


def test_same_filename_as_other_kind_is_not_replaced(
    api: TestClient, db: Session, user_id: uuid.UUID
) -> None:
    upload(api, "cv.md", RESUME, kind="resume")
    upload(api, "cv.md", (FIXTURES / "notes.md").read_bytes(), kind="notes")

    assert _document_count(db, user_id) == 2


def test_documents_are_scoped_to_the_user(engine: Engine, api: TestClient) -> None:
    upload(api, "resume.md", RESUME)
    other = make_client(engine, uuid.uuid4())

    assert other.get("/documents").json() == []
    # The same content is a new document for another user, not a dedup hit.
    assert upload(other, "resume.md", RESUME).status_code == 201


def _unembedded_upload(api: TestClient) -> dict:
    """Upload with no Voyage key (the `api` fixture), so every chunk is stored unembedded."""
    document = upload(api, "resume.md", RESUME).json()["document"]
    assert document["embedded_count"] == 0
    return document


def test_retry_embedding_fills_in_missing_embeddings(
    engine: Engine, api: TestClient, user_id: uuid.UUID
) -> None:
    document = _unembedded_upload(api)
    embedder = FakeEmbedder()
    retry = make_client(engine, user_id, embedder=embedder)

    response = retry.post(f"/documents/{document['id']}/embed")

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == document["id"]
    assert body["embedded_count"] == body["chunk_count"] == document["chunk_count"]
    # Nothing left to do: a second retry makes no Voyage call.
    calls = len(embedder.calls)
    assert retry.post(f"/documents/{document['id']}/embed").json() == body
    assert len(embedder.calls) == calls


def test_retry_embedding_when_voyage_fails_is_503(
    engine: Engine, api: TestClient, user_id: uuid.UUID
) -> None:
    document = _unembedded_upload(api)
    retry = make_client(engine, user_id, embedder=FailingEmbedder())

    response = retry.post(f"/documents/{document['id']}/embed")

    assert response.status_code == 503
    assert api.get("/documents").json()[0]["embedded_count"] == 0


def test_retry_embedding_without_voyage_key_is_503(api: TestClient) -> None:
    document = _unembedded_upload(api)

    assert api.post(f"/documents/{document['id']}/embed").status_code == 503


def test_retry_embedding_other_users_document_is_404(engine: Engine, api: TestClient) -> None:
    document = _unembedded_upload(api)
    other = make_client(engine, uuid.uuid4(), embedder=FakeEmbedder())

    assert other.post(f"/documents/{document['id']}/embed").status_code == 404
    assert api.get("/documents").json()[0]["embedded_count"] == 0


def test_delete_document_removes_it_and_its_chunks(
    api: TestClient, db: Session, user_id: uuid.UUID
) -> None:
    doc_id = upload(api, "resume.md", RESUME).json()["document"]["id"]

    response = api.delete(f"/documents/{doc_id}")

    assert response.status_code == 204
    assert _document_count(db, user_id) == 0
    assert db.scalar(select(func.count(Chunk.id)).where(Chunk.document_id == doc_id)) == 0
    assert api.get("/documents").json() == []
    assert api.delete(f"/documents/{doc_id}").status_code == 404
    # The same file can be uploaded again afterwards (no stale dedup hit).
    assert upload(api, "resume.md", RESUME).status_code == 201


def test_other_users_document_cannot_be_deleted(
    engine: Engine, api: TestClient, db: Session, user_id: uuid.UUID
) -> None:
    doc_id = upload(api, "resume.md", RESUME).json()["document"]["id"]
    other = make_client(engine, uuid.uuid4())

    assert other.delete(f"/documents/{doc_id}").status_code == 404
    assert _document_count(db, user_id) == 1


def test_list_documents(api: TestClient) -> None:
    upload(api, "resume.md", RESUME)
    upload(api, "notes.md", (FIXTURES / "notes.md").read_bytes(), kind="notes")

    documents = api.get("/documents").json()

    assert [d["filename"] for d in documents] == ["notes.md", "resume.md"]
    assert [d["chunk_count"] for d in documents] == [4, 11]
    assert [d["embedded_count"] for d in documents] == [0, 0]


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
    assert upload(api, name, data, kind).status_code == status
    assert _document_count(db, user_id) == 0


def test_oversized_upload_is_rejected(engine: Engine, user_id: uuid.UUID) -> None:
    api = make_client(engine, user_id, max_upload_bytes=100)

    assert upload(api, "resume.md", RESUME).status_code == 413


def test_document_count_is_capped_per_user(engine: Engine, user_id: uuid.UUID) -> None:
    api = make_client(engine, user_id, max_documents_per_user=1)
    assert upload(api, "a.md", b"# Role\n- Built dashboards in Tableau.").status_code == 201

    blocked = upload(api, "b.md", b"# Role\n- Wrote SQL for reports.", kind="notes")
    # Replacing the same file doesn't add a document.
    replaced = upload(api, "a.md", b"# Role\n- Built weekly dashboards in Tableau.")

    assert blocked.status_code == 409
    assert "up to 1 documents" in blocked.json()["detail"]
    assert replaced.status_code == 201


def test_very_long_documents_are_rejected(engine: Engine, user_id: uuid.UUID) -> None:
    api = make_client(engine, user_id, max_document_chars=50)

    response = upload(api, "long.md", b"# Notes\n" + b"Python and SQL work. " * 10, kind="notes")

    assert response.status_code == 422
    assert "more than 50 characters" in response.json()["detail"]
