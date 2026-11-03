"""Replay of recorded Bedrock Converse responses, so LLM tests never reach AWS.

Fixtures in `fixtures/llm/` are raw Converse responses recorded by
`evals.extraction --record` (synthetic JDs only). Failure cases are derived from them here
rather than hand-edited copies, so they stay in sync with the real response shape.
"""

import copy
import json
import re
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


def match_response(jd_id: str = "jd01") -> dict[str, Any]:
    """Recorded by `evals.fit --record` on persona_sam; its chunk ids belong to the eval
    database, so tests remap them with `remap_citations`."""
    return recorded(f"nova-lite__match__{jd_id}")


def generation_response(kind: str, jd_id: str = "jd01") -> dict[str, Any]:
    """Recorded by `evals.generation --record` on persona_sam (`kind`: cover_letter or
    resume); remap its chunk ids with `remap_citations(..., key="claims")`."""
    return recorded(f"nova-lite__{kind}__{jd_id}")


def verify_response(kind: str, jd_id: str = "jd01") -> dict[str, Any]:
    """The verifier's answer to `generation_response(kind)`; its K labels are positional."""
    return recorded(f"nova-lite__verify_{kind}__{jd_id}")


def interview_questions_response(jd_id: str = "jd01") -> dict[str, Any]:
    """Recorded by `evals.interview --record` on persona_sam (5 questions, R1-R5, no fit
    analysis); remap its chunk ids with `remap_citations(..., key="questions")`."""
    return recorded(f"nova-lite__interview_questions__{jd_id}")


def shown_chunk_ids(request: dict[str, Any]) -> list[int]:
    """The `[C<id>]` labels in the evidence block of a match request, in prompt order."""
    text = " ".join(block.get("text", "") for block in request["system"])
    return [int(c) for c in dict.fromkeys(re.findall(r"\[C(\d+)\]", text))]


def remap_citations(
    response: dict[str, Any], key: str = "matches"
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A queued item that answers with `response`, the recorded chunk labels of its `key`
    items mapped onto the chunks actually shown in the request (first recorded id → first
    shown, and so on)."""

    def answer(request: dict[str, Any]) -> dict[str, Any]:
        shown = shown_chunk_ids(request)
        tool_input = copy.deepcopy(tool_input_of(response))
        recorded_ids = list(
            dict.fromkeys(c for m in tool_input[key] for c in m["evidence_chunk_ids"])
        )
        mapping = {c: f"C{shown[i % len(shown)]}" for i, c in enumerate(recorded_ids)}
        for m in tool_input[key]:
            m["evidence_chunk_ids"] = list(
                dict.fromkeys(mapping[c] for c in m["evidence_chunk_ids"])
            )
        return with_tool_input(response, tool_input)

    return answer


def with_tool_input(response: dict[str, Any], tool_input: dict[str, Any]) -> dict[str, Any]:
    response = copy.deepcopy(response)
    for block in response["output"]["message"]["content"]:
        if "toolUse" in block:
            block["toolUse"]["input"] = tool_input
    return response


def split_tool_calls(response: dict[str, Any], key: str = "matches") -> dict[str, Any]:
    """The same answer sent as one tool call per `key` item, as Nova Lite sometimes does."""
    response = copy.deepcopy(response)
    tool_input = tool_input_of(response)
    response["output"]["message"]["content"] = [
        {"toolUse": {"toolUseId": f"tooluse_{i}", "name": "submit_result", "input": {key: [item]}}}
        for i, item in enumerate(tool_input[key])
    ]
    return response


def listed_requirements(request: dict[str, Any]) -> list[str]:
    """The `R<n>` labels listed in the job block of a request, in prompt order."""
    text = " ".join(block.get("text", "") for block in request["messages"][0]["content"])
    return re.findall(r"^(R\d+) \[", text, flags=re.MULTILINE)


def listed_kinds(request: dict[str, Any]) -> list[tuple[str, str]]:
    """(label, kind) of each requirement listed in an interview-question request."""
    text = " ".join(block.get("text", "") for block in request["messages"][0]["content"])
    return re.findall(r"^(R\d+) \[\w+\] \[(behavioral|technical)\]", text, flags=re.MULTILINE)


def interview_questions(
    edit: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A queued item that answers `generate_interview_questions` with one question per listed
    requirement, of the kind its line asks for, citing the first shown chunk on technical
    ones. Built on a recorded response's envelope (stop reason, usage); `edit` can rewrite
    the question list (e.g. to add bad labels or citations)."""

    def answer(request: dict[str, Any]) -> dict[str, Any]:
        shown = shown_chunk_ids(request)
        questions = [
            {
                "requirement": label,
                "kind": kind,
                "question": f"Walk me through how you handled {label} in your recent work?",
                "rubric_hints": ["names a concrete project", "states the measured result"],
                "evidence_chunk_ids": [f"C{shown[0]}"] if kind == "technical" and shown else [],
            }
            for label, kind in listed_kinds(request)
        ]
        if edit:
            questions = edit(questions)
        return with_tool_input(match_response(), {"questions": questions})

    return answer


def invalid_extraction() -> dict[str, Any]:
    """Schema-invalid: a priority outside the enum."""
    response = extraction_response()
    tool_input = copy.deepcopy(tool_input_of(response))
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


def tool_input_of(response: dict[str, Any]) -> dict[str, Any]:
    return next(b["toolUse"]["input"] for b in response["output"]["message"]["content"])


class FakeConverseClient:
    """Stands in for the boto3 bedrock-runtime client: returns (or raises) queued items in
    order and keeps every request for assertions. A callable item is called with the request
    and its result returned."""

    def __init__(
        self, *items: dict[str, Any] | Exception | Callable[[dict[str, Any]], dict[str, Any]]
    ) -> None:
        self._items = list(items)
        self.requests: list[dict[str, Any]] = []

    def converse(self, **request: Any) -> dict[str, Any]:
        self.requests.append(request)
        if not self._items:
            raise AssertionError("FakeConverseClient: no more queued responses")
        item = self._items.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            item = item(request)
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
