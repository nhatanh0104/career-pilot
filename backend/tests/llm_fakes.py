"""Replay of recorded Bedrock Converse responses, so LLM tests never reach AWS.

Fixtures in `fixtures/llm/` are raw Converse responses recorded by
`evals.extraction --record` (synthetic JDs only). Failure cases are derived from them here
rather than hand-edited copies, so they stay in sync with the real response shape.
"""

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError
from sqlalchemy.orm import Session

from app.config import Settings
from app.llm import LLM
from app.llm.bedrock_converse import ConverseBackend

LLM_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "llm"
TEST_MODEL = "us.amazon.nova-lite-v1:0"


def recorded(name: str) -> dict[str, Any]:
    return json.loads((LLM_FIXTURES / f"{name}.json").read_text())


def extraction_response(jd_id: str = "jd01") -> dict[str, Any]:
    return recorded(f"nova-lite__extract__{jd_id}")


def with_tool_input(response: dict[str, Any], tool_input: dict[str, Any]) -> dict[str, Any]:
    response = copy.deepcopy(response)
    for block in response["output"]["message"]["content"]:
        if "toolUse" in block:
            block["toolUse"]["input"] = tool_input
    return response


def invalid_extraction() -> dict[str, Any]:
    """Schema-invalid: a priority outside the enum."""
    response = extraction_response()
    tool_input = copy.deepcopy(_tool_input(response))
    tool_input["requirements"][0]["priority"] = "required"
    return with_tool_input(response, tool_input)


def with_stop_reason(response: dict[str, Any], stop_reason: str) -> dict[str, Any]:
    response = copy.deepcopy(response)
    response["stopReason"] = stop_reason
    return response


def text_only(text: str = "Sorry, I can't help with that.") -> dict[str, Any]:
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 900, "outputTokens": 12},
    }


def client_error(code: str, status: int) -> ClientError:
    return ClientError(
        {
            "Error": {"Code": code, "Message": "test"},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        "Converse",
    )


def _tool_input(response: dict[str, Any]) -> dict[str, Any]:
    return next(b["toolUse"]["input"] for b in response["output"]["message"]["content"])


class FakeConverseClient:
    """Stands in for the boto3 bedrock-runtime client: returns (or raises) queued items in
    order and keeps every request for assertions."""

    def __init__(self, *items: dict[str, Any] | Exception) -> None:
        self._items = list(items)
        self.requests: list[dict[str, Any]] = []

    def converse(self, **request: Any) -> dict[str, Any]:
        self.requests.append(request)
        if not self._items:
            raise AssertionError("FakeConverseClient: no more queued responses")
        item = self._items.pop(0)
        if isinstance(item, Exception):
            raise item
        return copy.deepcopy(item)


def make_llm(
    client: FakeConverseClient,
    session_factory: Callable[[], Session],
    **settings: Any,
) -> tuple[LLM, list[float]]:
    """An `LLM` over the fake client; returns it with the list its backoff sleeps go to."""
    sleeps: list[float] = []
    config = Settings(_env_file=None, **{"model_main": TEST_MODEL, **settings})
    return LLM(ConverseBackend(client), config, session_factory, sleep=sleeps.append), sleeps
