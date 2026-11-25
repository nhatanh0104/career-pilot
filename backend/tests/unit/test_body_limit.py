import uuid

from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.deps import get_current_user_id
from app.llm import get_llm
from app.main import create_app


def _client(monkeypatch, **settings: object) -> TestClient:
    for key, value in settings.items():
        monkeypatch.setenv(key.upper(), str(value))
    get_settings.cache_clear()
    app = create_app()
    get_settings.cache_clear()
    app.dependency_overrides[get_current_user_id] = uuid.uuid4
    app.dependency_overrides[get_llm] = lambda: None
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, rate_limits_enabled=False
    )
    return TestClient(app)


def test_oversized_json_is_rejected_before_the_route(monkeypatch) -> None:
    api = _client(monkeypatch, max_json_body_bytes=1000)
    big = {"company": "A", "title": "B", "jd_text": "x" * 2000}

    response = api.post("/jobs", json=big)

    assert response.status_code == 413
    assert response.json() == {"detail": "The request is larger than 0 KB."}


def test_small_json_passes(monkeypatch) -> None:
    api = _client(monkeypatch, max_json_body_bytes=10_000)
    small = {"company": "A", "title": "B", "jd_text": "We need SQL skills here."}

    # No model configured: the route ran.
    assert api.post("/jobs", json=small).status_code == 503


def test_chunked_body_without_length_is_counted(monkeypatch) -> None:
    api = _client(monkeypatch, max_json_body_bytes=1000)

    def chunks():
        yield b'{"company": "A", "title": "B", "jd_text": "'
        for _ in range(10):
            yield b"x" * 200
        yield b'"}'

    response = api.post("/jobs", content=chunks(), headers={"Content-Type": "application/json"})

    assert response.status_code == 413


def test_oversized_upload_gets_the_file_message(monkeypatch) -> None:
    api = _client(monkeypatch, max_upload_bytes=1024)

    response = api.post(
        "/documents",
        files={"file": ("cv.md", b"x" * 200_000, "text/markdown")},
        data={"kind": "resume"},
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "File is larger than 0 MB."
