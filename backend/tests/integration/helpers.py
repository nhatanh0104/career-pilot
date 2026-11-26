import hashlib
import math
import re
import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.auth import TokenVerifier, get_token_verifier
from app.config import Settings, get_settings
from app.db import get_db
from app.deps import get_current_user_id
from app.embeddings.voyage import Embedder, EmbeddingError, get_embedder
from app.llm import LLM, get_llm
from app.main import create_app
from app.models import EMBEDDING_DIM
from app.supabase_admin import AuthAdmin, get_auth_admin

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
RESUME = (FIXTURES / "resume.md").read_bytes()
NOTES = (FIXTURES / "notes.md").read_bytes()


class FakeEmbedder:
    """Deterministic bag-of-words embedder: each word hashes to one of 1024 dims.

    Texts that share words end up close in cosine distance, so vector search returns
    meaningful results with no network.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(("document", len(texts)))
        return [_bag_of_words(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(("query", 1))
        return _bag_of_words(text)

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(("query", len(texts)))
        return [_bag_of_words(text) for text in texts]


class FailingEmbedder:
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise EmbeddingError("Voyage is down.")

    def embed_query(self, text: str) -> list[float]:
        raise EmbeddingError("Voyage is down.")

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        raise EmbeddingError("Voyage is down.")


def _bag_of_words(text: str) -> list[float]:
    vector = [0.0] * EMBEDDING_DIM
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % EMBEDDING_DIM] += 1.0
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def make_client(
    engine: Engine,
    user_id: uuid.UUID,
    embedder: Embedder | None = None,
    llm: LLM | None = None,
    verifier: TokenVerifier | None = None,
    auth_admin: AuthAdmin | None = None,
    **settings: object,
) -> TestClient:
    """An app wired to the test database. `embedder=None` / `llm=None` mean no Voyage key /
    no model configured; the real Voyage and Bedrock clients are never used in tests.

    Requests run as `user_id`, unless `verifier` is given: then the real auth dependency runs
    and checks bearer tokens with it (`user_id` is ignored). `auth_admin=None` means no
    Supabase secret key (the real admin API is never called)."""
    app = create_app()
    make_session = sessionmaker(engine, expire_on_commit=False)

    def override_db() -> Iterator[Session]:
        with make_session() as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    if verifier is None:
        app.dependency_overrides[get_current_user_id] = lambda: user_id
    else:
        app.dependency_overrides[get_token_verifier] = lambda: verifier
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_llm] = lambda: llm
    app.dependency_overrides[get_auth_admin] = lambda: auth_admin
    if settings:
        app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, **settings)
    return TestClient(app)


def upload(api: TestClient, name: str, data: bytes, kind: str = "resume"):
    return api.post("/documents", data={"kind": kind}, files={"file": (name, data)})
