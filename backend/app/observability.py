"""Errors to Sentry, JSON logs and a request id: what's needed to debug the deploy.

Nothing a user wrote may leave the server through here: résumé, JD and answer text appear in
request bodies, SQL parameters, stack-frame locals and LLM prompts, so all of those are off
(`data_collection`, sentry-sdk 3), and `before_send` drops what's left (request data, long
log messages). Expected client errors (4xx, including 429 limits) aren't reported.
"""

import contextvars
import json
import logging
import os
import uuid
from datetime import UTC, datetime
from typing import Any

import sentry_sdk
from sentry_sdk.integrations.fastapi import FastApiIntegration
from sentry_sdk.integrations.starlette import StarletteIntegration
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import Settings

REQUEST_ID_HEADER = "x-request-id"
MAX_MESSAGE_CHARS = 200

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "request_id", default=None
)

# Only server errors: 4xx are the client's (or our limits'), and don't need an alert.
_FAILED_STATUS = set(range(500, 600))

DATA_COLLECTION: dict[str, Any] = {
    "user_info": False,
    "cookies": {"mode": "off"},
    "http_headers": {"request": {"mode": "allowlist", "terms": ["user-agent", "x-request-id"]}},
    "http_bodies": [],
    # `GET /search?q=` carries the user's query.
    "url_query_params": {"mode": "off"},
    "gen_ai": {"inputs": False, "outputs": False},
    "mcp": {"inputs": False, "outputs": False},
    "database_query_data": False,
    "stack_frame_variables": False,
    "frame_context_lines": 0,
}


def init_sentry(settings: Settings, transport: Any = None) -> bool:
    """Start Sentry when SENTRY_DSN is set; returns whether it did. `transport` is for tests."""
    if not settings.sentry_dsn:
        return False
    sentry_sdk.init(
        transport=transport,
        dsn=settings.sentry_dsn,
        environment=settings.env,
        release=os.environ.get("RENDER_GIT_COMMIT") or None,
        traces_sample_rate=settings.sentry_traces_sample_rate,
        data_collection=DATA_COLLECTION,
        max_request_body_size="never",
        before_send=scrub_event,
        before_breadcrumb=scrub_breadcrumb,
        integrations=[
            StarletteIntegration(failed_request_status_codes=_FAILED_STATUS),
            FastApiIntegration(failed_request_status_codes=_FAILED_STATUS),
        ],
    )
    return True


def scrub_event(event: dict[str, Any], _hint: dict[str, Any]) -> dict[str, Any]:
    request = event.get("request")
    if isinstance(request, dict):
        for key in ("data", "cookies", "query_string"):
            request.pop(key, None)
    logentry = event.get("logentry")
    if isinstance(logentry, dict):
        for key in ("message", "formatted"):
            if isinstance(logentry.get(key), str):
                logentry[key] = logentry[key][:MAX_MESSAGE_CHARS]
        logentry.pop("params", None)
    if request_id := request_id_var.get():
        event.setdefault("tags", {})["request_id"] = request_id
    return event


def scrub_breadcrumb(crumb: dict[str, Any], _hint: dict[str, Any]) -> dict[str, Any] | None:
    message = crumb.get("message")
    if isinstance(message, str) and len(message) > MAX_MESSAGE_CHARS:
        crumb["message"] = message[:MAX_MESSAGE_CHARS] + "…"
    crumb.pop("data", None)
    return crumb


class RequestId:
    """Reads `X-Request-ID` (or makes one), puts it in the logs and on the response."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = dict(scope["headers"]).get(REQUEST_ID_HEADER.encode(), b"").decode("latin-1")
        # Accept a caller's id only if it looks like one (no log injection).
        request_id = (
            incoming
            if 8 <= len(incoming) <= 64
            and incoming.isascii()
            and incoming.replace("-", "").isalnum()
            else uuid.uuid4().hex
        )
        token = request_id_var.set(request_id)
        # Sentry catches unhandled errors outside this middleware, after the context var is
        # reset; its per-request isolation scope still has the tag.
        sentry_sdk.get_isolation_scope().set_tag("request_id", request_id)

        started = False

        async def send_with_id(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                headers = list(message.get("headers", []))
                headers.append((REQUEST_ID_HEADER.encode(), request_id.encode()))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception:
            # Answer here, inside CORS and with the id, then re-raise so Sentry and the server
            # log still see the error (Starlette sends nothing more once a response started).
            if not started:
                body = json.dumps(
                    {"detail": f"Something went wrong on the server (request {request_id})."}
                ).encode()
                await send_with_id(
                    {
                        "type": "http.response.start",
                        "status": 500,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode()),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": body})
            raise
        finally:
            request_id_var.reset(token)


class JsonFormatter(logging.Formatter):
    """One JSON object per line, with the request id when there is one."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if request_id := request_id_var.get():
            entry["request_id"] = request_id
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def configure_logging(settings: Settings) -> None:
    """JSON logs outside local development; plain text locally."""
    handler = logging.StreamHandler()
    if settings.env != "local":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(levelname)s [%(name)s] %(message)s"))
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(settings.log_level)
