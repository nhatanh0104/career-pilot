"""`GET /health/db`: the keep-alive endpoint runs a real query."""

import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import Engine
from sqlalchemy.exc import OperationalError

from app.db import get_db
from tests.auth_fakes import make_verifier
from tests.integration.helpers import make_client

pytestmark = pytest.mark.integration


def test_health_db_queries_the_database(engine: Engine) -> None:
    response = make_client(engine, uuid.uuid4()).get("/health/db")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_db_is_503_when_the_database_is_down(engine: Engine) -> None:
    class DownSession:
        def execute(self, *_args, **_kwargs):
            raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    def down() -> Iterator[DownSession]:
        yield DownSession()

    api = make_client(engine, uuid.uuid4())
    api.app.dependency_overrides[get_db] = down

    response = api.get("/health/db")

    assert response.status_code == 503
    assert response.json() == {"detail": "Database unavailable."}


def test_health_db_needs_no_token(engine: Engine) -> None:
    api = make_client(engine, uuid.uuid4(), verifier=make_verifier(), env="production")

    assert api.get("/health/db").status_code == 200
