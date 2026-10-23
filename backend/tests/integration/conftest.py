import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.config import get_settings
from tests.integration.helpers import make_client

ALEMBIC_INI = Path(__file__).resolve().parents[2] / "alembic.ini"


@pytest.fixture(scope="session")
def test_db_url() -> Iterator[URL]:
    """A throwaway `<db>_test` database next to DATABASE_URL, so tests never touch dev data.

    Skips when Postgres isn't reachable locally; fails in CI, where it must be.
    """
    base = make_url(get_settings().database_url)
    url = base.set(database=f"{base.database}_test")
    admin = create_engine(base.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{url.database}" WITH (FORCE)'))
            conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    except OperationalError as exc:
        admin.dispose()
        if os.environ.get("CI"):
            raise
        pytest.skip(f"Postgres not reachable (run `make db`): {exc.orig}")

    yield url

    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{url.database}" WITH (FORCE)'))
    admin.dispose()


@pytest.fixture(scope="session")
def alembic_config(test_db_url: URL) -> Config:
    config = Config(str(ALEMBIC_INI))
    # configparser interpolation: escape `%` in passwords.
    url = test_db_url.render_as_string(hide_password=False).replace("%", "%%")
    config.set_main_option("sqlalchemy.url", url)
    return config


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


@pytest.fixture
def api(engine: Engine, user_id: uuid.UUID) -> TestClient:
    return make_client(engine, user_id)
