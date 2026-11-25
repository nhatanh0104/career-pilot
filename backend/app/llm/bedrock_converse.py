"""Bedrock Converse API backend (boto3). Works with every Bedrock text model.

Structured output is one forced tool call: the tool's input schema is the output schema, and
`toolChoice` names that tool. Nova 1/2, Claude Haiku 4.5 and Kimi accept a named `toolChoice`
(checked 2026-10-27); models that don't run in a fallback mode (`app/llm/models.py`: the tool
under `toolChoice: auto`, or JSON in text with the schema in the system prompt).

Tool conversations (`complete_turn`) send the transcript as Converse messages. A forced turn
lists only the forced tool: mid-conversation, Kimi K2.5 ignored a forced `toolChoice` while
other tools were still listed (3/3 in the 2026-11-04 probe), and complied when the forced tool
was the only one. Bedrock accepts earlier `toolUse` blocks for tools no longer listed. No
`strict` on tool specs: the Nova models reject the field (only Kimi accepts it), so tool
inputs are validated in code instead.
"""

import json
import logging
import re
from functools import lru_cache
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    CredentialRetrievalError,
    NoCredentialsError,
    NoRegionError,
    PartialCredentialsError,
    ReadTimeoutError,
)
from botocore.exceptions import ConnectionError as BotoConnectionError

from app.llm.backend import (
    AssistantTurn,
    ConversationRequest,
    Message,
    RawResult,
    StopReason,
    StructuredRequest,
    ToolResults,
    ToolUse,
    TurnResult,
    UserText,
)
from app.llm.errors import LLMAccessError, LLMRequestError, LLMUnavailable
from app.llm.models import OutputMode, output_mode
from app.llm.pricing import Usage, supports_caching

logger = logging.getLogger(__name__)

RETRYABLE_CODES = frozenset(
    {
        "ThrottlingException",
        "ServiceUnavailableException",
        "InternalServerException",
        "ModelNotReadyException",
        "ModelTimeoutException",
        # HTTP 424 "Model produced invalid sequence as part of ToolUse": Nova sometimes samples
        # a malformed tool call; the same request usually succeeds on the next try.
        "ModelErrorException",
    }
)

STOP_REASONS: dict[str, StopReason] = {
    "tool_use": "tool_use",
    "end_turn": "end_turn",
    "stop_sequence": "end_turn",
    "max_tokens": "max_tokens",
    "model_context_window_exceeded": "max_tokens",
    "guardrail_intervened": "refusal",
    "content_filtered": "refusal",
    # Claude's own refusal stop reason, in case Converse passes it through.
    "refusal": "refusal",
}


# Bedrock answers these when the credentials or IAM/model access are wrong.
ACCESS_ERROR_CODES = frozenset(
    {
        "AccessDeniedException",
        "UnrecognizedClientException",  # unknown access key id
        "InvalidSignatureException",  # wrong secret key
        "ExpiredTokenException",
    }
)
# botocore raises these before sending anything: no usable credentials or region.
SETUP_ERRORS = (
    NoCredentialsError,
    PartialCredentialsError,
    CredentialRetrievalError,
    NoRegionError,
)


class ConverseBackend:
    def __init__(self, client: Any) -> None:
        # Any object with boto3's `converse(**kwargs)`; tests pass a recorded-response fake.
        self._client = client

    def complete_structured(self, request: StructuredRequest) -> RawResult:
        mode = output_mode(request.model)
        return parse_converse_response(
            self._converse(build_converse_request(request, mode)), request.tool_name, mode
        )

    def complete_turn(self, request: ConversationRequest) -> TurnResult:
        return parse_turn_response(self._converse(build_conversation_request(request)))

    def _converse(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """One Converse call, its failures mapped onto the typed LLM errors."""
        try:
            return self._client.converse(**kwargs)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "ClientError")
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if code in RETRYABLE_CODES or (status or 0) >= 500:
                raise LLMUnavailable(code) from exc
            # The AWS message names the model/permission, never our prompt; log it for setup bugs.
            logger.error("bedrock rejected the request: %s: %s", code, exc)
            if code in ACCESS_ERROR_CODES:
                raise LLMAccessError(code) from exc
            raise LLMRequestError(code) from exc
        except (ReadTimeoutError, BotoConnectionError) as exc:
            raise LLMUnavailable(type(exc).__name__) from exc
        except SETUP_ERRORS as exc:
            logger.error("can't call bedrock: %s", exc)
            raise LLMAccessError(type(exc).__name__) from exc
        except BotoCoreError as exc:
            raise LLMRequestError(type(exc).__name__) from exc


def _system_blocks(model: str, system: str, cacheable_prefix: str | None) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    if cacheable_prefix:
        blocks.append({"text": cacheable_prefix})
        if supports_caching(model):
            blocks.append({"cachePoint": {"type": "default"}})
    blocks.append({"text": system})
    return blocks


def build_converse_request(
    request: StructuredRequest, mode: OutputMode = "forced"
) -> dict[str, Any]:
    """The Converse kwargs for one structured call; `mode` is the model's output mode
    (`app/llm/models.py`)."""
    system = request.system
    if mode == "auto":
        system += (
            f"\n\nAnswer only by calling the {request.tool_name} tool, once, with the whole "
            "result. Do not answer in text."
        )
    elif mode == "json_text":
        system += (
            "\n\nAnswer with one JSON object and nothing else: no prose, no Markdown. It must "
            "match this JSON schema:\n" + json.dumps(request.json_schema, ensure_ascii=False)
        )
    kwargs: dict[str, Any] = {
        "modelId": request.model,
        "system": _system_blocks(request.model, system, request.cacheable_prefix),
        "messages": [{"role": "user", "content": [{"text": request.user}]}],
        "inferenceConfig": {
            "maxTokens": request.max_tokens,
            "temperature": request.temperature,
        },
    }
    if mode != "json_text":
        kwargs["toolConfig"] = {
            "tools": [
                {
                    "toolSpec": {
                        "name": request.tool_name,
                        "description": request.tool_description,
                        "inputSchema": {"json": request.json_schema},
                    }
                }
            ],
            "toolChoice": (
                {"tool": {"name": request.tool_name}} if mode == "forced" else {"auto": {}}
            ),
        }
    return kwargs


def merge_tool_inputs(inputs: list[Any]) -> dict[str, Any] | None:
    """One result object from the forced tool's calls.

    Even with a forced toolChoice, a model can split its answer over several calls (Nova Lite
    sometimes sends one call per requirement, each with a one-item `matches` list). Calls with
    the same keys merge losslessly: list values are concatenated, other values must agree.
    Anything else returns None, which fails validation and takes the schema-retry path.
    """
    if not inputs or not all(isinstance(i, dict) for i in inputs):
        return None
    if len(inputs) == 1:
        return inputs[0]
    keys = inputs[0].keys()
    if any(i.keys() != keys for i in inputs):
        return None
    merged: dict[str, Any] = {}
    for key in keys:
        values = [i[key] for i in inputs]
        if all(isinstance(v, list) for v in values):
            merged[key] = [item for v in values for item in v]
        elif all(v == values[0] for v in values):
            merged[key] = values[0]
        else:
            return None
    logger.info("merged %d calls of the structured-output tool", len(inputs))
    return merged


def parse_converse_response(
    response: dict[str, Any], tool_name: str, mode: OutputMode = "forced"
) -> RawResult:
    raw_stop = response.get("stopReason", "")
    content = response.get("output", {}).get("message", {}).get("content", [])
    tool_input = merge_tool_inputs(
        [
            block["toolUse"].get("input")
            for block in content
            if "toolUse" in block and block["toolUse"].get("name") == tool_name
        ]
    )
    stop = STOP_REASONS.get(raw_stop, "other")
    if tool_input is None and mode != "forced":
        # Fallback modes may answer in text; reasoning blocks are never the answer.
        tool_input = extract_json_object(
            "\n".join(block["text"] for block in content if "text" in block)
        )
        if tool_input is not None and stop == "end_turn":
            stop = "tool_use"
    return RawResult(
        tool_input=tool_input if isinstance(tool_input, dict) else None,
        stop_reason=stop,
        raw_stop_reason=raw_stop,
        usage=_usage(response),
    )


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """The JSON object in a text answer: a fenced block if there is one, else the span from
    the first `{` to the last `}`. None when nothing parses as an object."""
    candidates = [m.group(1) for m in _FENCE.finditer(text)]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate.strip())
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _converse_message(message: Message) -> dict[str, Any]:
    match message:
        case UserText(text):
            return {"role": "user", "content": [{"text": text}]}
        case AssistantTurn(raw):
            return raw
        case ToolResults(results):
            return {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": r.tool_use_id,
                            "content": [{"text": r.text}],
                            "status": "error" if r.is_error else "success",
                        }
                    }
                    for r in results
                ],
            }
    raise TypeError(f"unknown message {message!r}")


def build_conversation_request(request: ConversationRequest) -> dict[str, Any]:
    forced = request.tool_choice
    # A forced turn lists only the forced tool (see the module docstring).
    tools = [t for t in request.tools if forced is None or t.name == forced]
    if forced is not None and not tools:
        raise ValueError(f"forced tool {forced!r} is not among the request's tools")
    return {
        "modelId": request.model,
        "system": _system_blocks(request.model, request.system, request.cacheable_prefix),
        "messages": [_converse_message(m) for m in request.messages],
        "toolConfig": {
            "tools": [
                {
                    "toolSpec": {
                        "name": t.name,
                        "description": t.description,
                        "inputSchema": {"json": t.json_schema},
                    }
                }
                for t in tools
            ],
            "toolChoice": {"auto": {}} if forced is None else {"tool": {"name": forced}},
        },
        "inferenceConfig": {
            "maxTokens": request.max_tokens,
            "temperature": request.temperature,
        },
    }


def parse_turn_response(response: dict[str, Any]) -> TurnResult:
    raw_stop = response.get("stopReason", "")
    message = response.get("output", {}).get("message") or {"role": "assistant", "content": []}
    tool_uses = tuple(
        ToolUse(
            id=block["toolUse"].get("toolUseId", ""),
            name=block["toolUse"].get("name", ""),
            input=block["toolUse"].get("input"),
        )
        for block in message.get("content", [])
        if "toolUse" in block
    )
    return TurnResult(
        message=AssistantTurn(message),
        tool_uses=tool_uses,
        stop_reason=STOP_REASONS.get(raw_stop, "other"),
        raw_stop_reason=raw_stop,
        usage=_usage(response),
    )


def _usage(response: dict[str, Any]) -> Usage:
    usage = response.get("usage", {})
    return Usage(
        input_tokens=usage.get("inputTokens", 0),
        output_tokens=usage.get("outputTokens", 0),
        cache_read_tokens=usage.get("cacheReadInputTokens", 0),
        cache_write_tokens=usage.get("cacheWriteInputTokens", 0),
    )


@lru_cache
def converse_client(region: str, timeout_s: float) -> Any:
    """One boto3 client per process (clients are thread-safe). botocore's own retries are off:
    `LLM.parse` retries, so every attempt gets an `llm_calls` row."""
    return boto3.client(
        "bedrock-runtime",
        region_name=region,
        config=Config(
            read_timeout=timeout_s,
            connect_timeout=10,
            retries={"max_attempts": 1, "mode": "standard"},
        ),
    )
