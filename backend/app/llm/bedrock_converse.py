"""Bedrock Converse API backend (boto3). Works with every Bedrock text model.

Structured output is one forced tool call: the tool's input schema is the output schema, and
`toolChoice` names that tool. All shortlisted models (Nova 1/2, Claude Haiku 4.5) accept a
named `toolChoice` (checked 2026-10-27).
"""

import logging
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

from app.llm.backend import RawResult, StopReason, StructuredRequest
from app.llm.errors import LLMAccessError, LLMRequestError, LLMUnavailable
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
        try:
            response = self._client.converse(**build_converse_request(request))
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
        return parse_converse_response(response, request.tool_name)


def build_converse_request(request: StructuredRequest) -> dict[str, Any]:
    system: list[dict[str, Any]] = []
    if request.cacheable_prefix:
        system.append({"text": request.cacheable_prefix})
        if supports_caching(request.model):
            system.append({"cachePoint": {"type": "default"}})
    system.append({"text": request.system})
    return {
        "modelId": request.model,
        "system": system,
        "messages": [{"role": "user", "content": [{"text": request.user}]}],
        "toolConfig": {
            "tools": [
                {
                    "toolSpec": {
                        "name": request.tool_name,
                        "description": request.tool_description,
                        "inputSchema": {"json": request.json_schema},
                    }
                }
            ],
            "toolChoice": {"tool": {"name": request.tool_name}},
        },
        "inferenceConfig": {
            "maxTokens": request.max_tokens,
            "temperature": request.temperature,
        },
    }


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


def parse_converse_response(response: dict[str, Any], tool_name: str) -> RawResult:
    raw_stop = response.get("stopReason", "")
    content = response.get("output", {}).get("message", {}).get("content", [])
    tool_input = merge_tool_inputs(
        [
            block["toolUse"].get("input")
            for block in content
            if "toolUse" in block and block["toolUse"].get("name") == tool_name
        ]
    )
    usage = response.get("usage", {})
    return RawResult(
        tool_input=tool_input if isinstance(tool_input, dict) else None,
        stop_reason=STOP_REASONS.get(raw_stop, "other"),
        raw_stop_reason=raw_stop,
        usage=Usage(
            input_tokens=usage.get("inputTokens", 0),
            output_tokens=usage.get("outputTokens", 0),
            cache_read_tokens=usage.get("cacheReadInputTokens", 0),
            cache_write_tokens=usage.get("cacheWriteInputTokens", 0),
        ),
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
