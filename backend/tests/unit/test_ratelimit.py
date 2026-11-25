import uuid

from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.deps import get_current_user_id
from app.llm import get_llm
from app.main import create_app

JOB = {"company": "Acme", "title": "Analyst", "jd_text": "We need SQL and Python skills."}


def _client(user_id: uuid.UUID, **settings: object) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_current_user_id] = lambda: user_id
    app.dependency_overrides[get_llm] = lambda: None
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, **settings)
    return TestClient(app)


def test_llm_routes_allow_ten_a_minute_per_user() -> None:
    api = _client(uuid.uuid4())

    # No model configured → 503, but each request still counts.
    assert [api.post("/jobs", json=JOB).status_code for _ in range(10)] == [503] * 10
    limited = api.post("/jobs", json=JOB)

    assert limited.status_code == 429
    assert 1 <= int(limited.headers["Retry-After"]) <= 60
    assert limited.json()["detail"].startswith("Too many requests. Try again in")


def test_limits_are_per_user() -> None:
    app_user, other = uuid.uuid4(), uuid.uuid4()
    api = _client(app_user)
    for _ in range(10):
        api.post("/jobs", json=JOB)

    api.app.dependency_overrides[get_current_user_id] = lambda: other  # type: ignore[attr-defined]
    assert api.post("/jobs", json=JOB).status_code == 503


def test_limits_can_be_switched_off() -> None:
    api = _client(uuid.uuid4(), rate_limits_enabled=False)

    assert {api.post("/jobs", json=JOB).status_code for _ in range(12)} == {503}


def test_retry_after_is_exposed_to_the_browser() -> None:
    api = _client(uuid.uuid4(), allowed_origins=["http://localhost:3000"])
    response = api.post("/jobs", json=JOB, headers={"Origin": "http://localhost:3000"})

    assert "retry-after" in response.headers["access-control-expose-headers"].lower()
