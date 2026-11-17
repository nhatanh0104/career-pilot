import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from app.embeddings.voyage import EmbeddingError
from app.ingestion.embed import embed_pending
from app.models import Chunk
from app.retrieval.search import search, search_many
from tests.integration.helpers import (
    NOTES,
    RESUME,
    FailingEmbedder,
    FakeEmbedder,
    make_client,
    upload,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def api(engine: Engine, user_id: uuid.UUID, embedder: FakeEmbedder) -> TestClient:
    client = make_client(engine, user_id, embedder=embedder)
    assert upload(client, "resume.md", RESUME).json()["embedded"] is True
    assert upload(client, "notes.md", NOTES, kind="notes").json()["embedded"] is True
    return client


def _search(api: TestClient, q: str, mode: str = "hybrid", **params: object) -> dict:
    response = api.get("/search", params={"q": q, "mode": mode, **params})
    assert response.status_code == 200, response.text
    return response.json()


def _unembedded(db: Session, user_id: uuid.UUID) -> int:
    return db.scalar(
        select(func.count(Chunk.id)).where(Chunk.user_id == user_id, Chunk.embedding.is_(None))
    )


def test_upload_embeds_every_chunk(
    api: TestClient, db: Session, user_id: uuid.UUID, embedder: FakeEmbedder
) -> None:
    assert _unembedded(db, user_id) == 0
    assert [d["embedded_count"] for d in api.get("/documents").json()] == [4, 11]
    # One batch per document, all with input_type="document".
    assert embedder.calls == [("document", 11), ("document", 4)]


def test_keyword_search_finds_exact_terms(api: TestClient) -> None:
    body = _search(api, "kubernetes", mode="keyword")

    assert body["mode"] == "keyword"
    assert body["degraded"] is False
    assert any("EKS" in hit["text"] for hit in body["hits"])
    assert all(hit["vector_rank"] is None for hit in body["hits"])


def test_long_queries_still_match_keywords(api: TestClient) -> None:
    # ANDing every term would match nothing; OR semantics ranks the best overlap first.
    q = "reduce query latency with postgres full text search indexes"

    keyword = _search(api, q, mode="keyword")
    hybrid = _search(api, q)

    # Either the résumé bullet or the notes write-up about the same Postgres search project.
    for body in (keyword, hybrid):
        texts = [hit["text"] for hit in body["hits"]]
        assert "Postgres" in texts[0] or "PostgreSQL" in texts[0]
        assert any("GIN indexes" in text for text in texts)


def test_hybrid_merges_both_lists(api: TestClient) -> None:
    hits = _search(api, "kafka event ingestion pipeline", k=5)["hits"]

    assert len(hits) == 5
    assert "Kafka" in hits[0]["text"]
    assert hits[0]["vector_rank"] is not None and hits[0]["keyword_rank"] is not None
    assert [hit["score"] for hit in hits] == sorted((hit["score"] for hit in hits), reverse=True)
    assert {hit["filename"] for hit in hits} <= {"resume.md", "notes.md"}


def test_vector_search_returns_only_embedded_chunks(
    api: TestClient, engine: Engine, user_id: uuid.UUID
) -> None:
    # Chunks of a document uploaded without a key have no embedding yet.
    make_client(engine, user_id).post(
        "/documents",
        data={"kind": "notes"},
        files={"file": ("extra.md", b"# Extra\n\nKafka consumer lag dashboards.")},
    )

    hits = _search(api, "kafka", mode="vector", k=20)["hits"]

    assert hits
    assert "extra.md" not in {hit["filename"] for hit in hits}
    assert all(hit["keyword_rank"] is None for hit in hits)


def test_search_is_scoped_to_the_user(api: TestClient, engine: Engine) -> None:
    other = make_client(engine, uuid.uuid4(), embedder=FakeEmbedder())

    assert _search(other, "kubernetes")["hits"] == []


def test_failed_embedding_keeps_upload_and_backfill_fills_it(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    api = make_client(engine, user_id, embedder=FailingEmbedder())

    response = upload(api, "resume.md", RESUME)

    assert response.status_code == 201
    assert response.json()["embedded"] is False
    assert _unembedded(db, user_id) == 11

    assert embed_pending(db, FakeEmbedder(), user_id=user_id) == 11
    assert _unembedded(db, user_id) == 0


def test_reupload_retries_missing_embeddings(engine: Engine, user_id: uuid.UUID) -> None:
    upload(make_client(engine, user_id), "resume.md", RESUME)

    again = upload(make_client(engine, user_id, embedder=FakeEmbedder()), "resume.md", RESUME)

    assert again.status_code == 200
    assert again.json()["embedded"] is True


def test_hybrid_degrades_to_keyword_when_embedding_fails(
    api: TestClient, engine: Engine, user_id: uuid.UUID
) -> None:
    failing = make_client(engine, user_id, embedder=FailingEmbedder())

    body = _search(failing, "kubernetes")

    assert body["degraded"] is True
    assert body["hits"]
    assert failing.get("/search", params={"q": "kubernetes", "mode": "vector"}).status_code == 503
    # No key at all behaves the same way.
    assert (
        make_client(engine, user_id).get("/search", params={"q": "x", "mode": "vector"}).status_code
        == 503
    )


@pytest.mark.parametrize(
    "params",
    [
        {"q": ""},
        {"q": "x" * 501},
        {"q": "python", "k": 0},
        {"q": "python", "k": 50},
        {"q": "python", "mode": "fuzzy"},
    ],
)
def test_bad_queries_are_rejected(api: TestClient, params: dict) -> None:
    assert api.get("/search", params=params).status_code == 422


def test_stopword_only_query_returns_nothing(api: TestClient) -> None:
    assert _search(api, "the and of", mode="keyword")["hits"] == []


@pytest.mark.parametrize("mode", ["hybrid", "vector", "keyword"])
def test_search_many_matches_single_search_per_mode(
    api: TestClient, db: Session, user_id: uuid.UUID, embedder: FakeEmbedder, mode: str
) -> None:
    queries = ["kubernetes", "python data pipelines"]

    hits, degraded = search_many(db, embedder, user_id, queries, mode=mode)

    assert degraded is False
    assert [[h.chunk_id for h in q_hits] for q_hits in hits] == [
        [h.chunk_id for h in search(db, embedder, user_id, q, mode=mode).hits] for q in queries
    ]
    if mode == "keyword":
        assert all(h.vector_rank is None for q_hits in hits for h in q_hits)
    if mode == "vector":
        assert all(h.keyword_rank is None for q_hits in hits for h in q_hits)


def test_search_many_vector_mode_raises_instead_of_degrading(
    api: TestClient, db: Session, user_id: uuid.UUID
) -> None:
    with pytest.raises(EmbeddingError):
        search_many(db, FailingEmbedder(), user_id, ["kubernetes"], mode="vector")
    hits, degraded = search_many(db, FailingEmbedder(), user_id, ["kubernetes"])
    assert degraded is True
    assert hits[0]
