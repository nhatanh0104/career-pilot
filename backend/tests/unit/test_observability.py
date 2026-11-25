import json
import logging

import pytest
import sentry_sdk
from fastapi import APIRouter
from fastapi.testclient import TestClient
from sentry_sdk.transport import Transport

from app.config import Settings
from app.main import create_app
from app.observability import JsonFormatter, init_sentry, request_id_var, scrub_event

SECRET = "Résumé text: 10 years at Acme"


class Captured(Transport):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict] = []

    def capture_envelope(self, envelope) -> None:
        for item in envelope.items:
            if item.type == "event":
                self.events.append(item.payload.json)


@pytest.fixture
def sentry():
    transport = Captured()
    assert init_sentry(
        Settings(_env_file=None, sentry_dsn="https://key@o0.ingest.sentry.io/1"), transport
    )
    yield transport
    sentry_sdk.init()  # back to a disabled client


def _app_with_crash() -> TestClient:
    app = create_app()
    router = APIRouter()

    @router.post("/boom")
    def boom(body: dict) -> None:
        resume = body["text"]  # a local the event must not carry
        raise RuntimeError(f"failed after {len(resume)} chars")

    @router.post("/bad")
    def bad(body: dict) -> None:
        from fastapi import HTTPException

        raise HTTPException(429, "limit")

    app.include_router(router)
    return TestClient(app, raise_server_exceptions=False)


def test_server_errors_reach_sentry_without_user_text(sentry: Captured) -> None:
    api = _app_with_crash()

    response = api.post(
        "/boom?q=secret", json={"text": SECRET}, headers={"Origin": "http://localhost:3000"}
    )
    sentry_sdk.flush()

    assert response.status_code == 500
    # Inside CORS, so the browser can read it, and with the id to quote.
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert response.headers["x-request-id"] in response.json()["detail"]
    [event] = sentry.events
    dumped = json.dumps(event, ensure_ascii=False)
    assert "RuntimeError" in dumped
    assert SECRET not in dumped
    assert "secret" not in dumped.replace("sentry", "")  # query string dropped
    assert event["tags"]["request_id"] == response.headers["x-request-id"]


def test_client_errors_are_not_reported(sentry: Captured) -> None:
    api = _app_with_crash()

    assert api.post("/bad", json={}).status_code == 429
    sentry_sdk.flush()

    assert sentry.events == []


def test_no_dsn_means_no_sentry() -> None:
    assert not init_sentry(Settings(_env_file=None, sentry_dsn=""))


def test_scrub_drops_request_data_and_long_messages() -> None:
    event = {
        "request": {"data": SECRET, "query_string": "q=x", "url": "/jobs"},
        "logentry": {"message": "x" * 500, "params": [SECRET]},
    }
    scrubbed = scrub_event(event, {})

    assert scrubbed["request"] == {"url": "/jobs"}
    assert len(scrubbed["logentry"]["message"]) == 200
    assert "params" not in scrubbed["logentry"]


def test_every_response_has_a_request_id() -> None:
    api = TestClient(create_app())

    generated = api.get("/health").headers["x-request-id"]
    kept = api.get("/health", headers={"X-Request-ID": "abc-12345678"}).headers["x-request-id"]
    replaced = api.get("/health", headers={"X-Request-ID": "bad\nid value"}).headers["x-request-id"]

    assert len(generated) == 32
    assert kept == "abc-12345678"
    assert replaced != "bad\nid value" and len(replaced) == 32


def test_json_logs_carry_the_request_id() -> None:
    record = logging.LogRecord("app", logging.INFO, __file__, 1, "hello %s", ("world",), None)
    token = request_id_var.set("req-123")
    try:
        line = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)

    assert line["msg"] == "hello world"
    assert line["request_id"] == "req-123"
    assert line["level"] == "INFO"


def test_llm_failures_tag_the_sentry_scope(sentry: Captured) -> None:
    from app.llm import LLMUnavailable
    from app.llm.client import _CallLog
    from app.llm.pricing import Usage

    with sentry_sdk.isolation_scope():
        log = _CallLog(lambda: None, "fit_match", "zai.glm-4.7", "v1", None)
        log.add(Usage(), 0.0, "unavailable")
        sentry_sdk.capture_exception(LLMUnavailable("down"))
    sentry_sdk.flush()

    [event] = sentry.events
    assert event["tags"]["llm.route"] == "fit_match"
    assert event["tags"]["llm.model"] == "zai.glm-4.7"
    assert event["tags"]["llm.status"] == "unavailable"
