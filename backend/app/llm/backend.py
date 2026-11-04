"""The provider-facing interface. `LLM.parse` and `LLM.run_tools` (client.py) are the only
callers.

A backend sends one request (a structured-output call, or one turn of a tool conversation)
and normalizes the response. Retries, logging, cost and validation live in the client, so
every backend behaves the same.
"""

from dataclasses import dataclass
from typing import Any, Literal, Protocol

from app.llm.pricing import Usage

# Normalized stop reasons. `other` covers anything a backend doesn't recognize.
StopReason = Literal["tool_use", "end_turn", "max_tokens", "refusal", "other"]


@dataclass(frozen=True)
class StructuredRequest:
    model: str
    system: str
    user: str
    # Name, description and JSON schema of the single tool the model is forced to call.
    tool_name: str
    tool_description: str
    json_schema: dict[str, Any]
    max_tokens: int
    # Stable prefix (e.g. the candidate profile) sent before `system`, with a cache point
    # after it, so the provider can cache it. None when the route has nothing to cache.
    cacheable_prefix: str | None = None
    temperature: float = 0.0


@dataclass(frozen=True)
class RawResult:
    # The forced tool's arguments; None when the model answered with text instead.
    tool_input: dict[str, Any] | None
    stop_reason: StopReason
    # The provider's own value, for logs and `llm_calls.error`.
    raw_stop_reason: str
    usage: Usage


# ---------------------------------------------------------------- multi-turn tool use
#
# `LLM.run_tools` keeps a provider-neutral transcript; each backend turns it into its own
# message format. The assistant's turns are kept as the provider's raw message, so they go
# back exactly as received (tool-use ids, any text or reasoning blocks).


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    json_schema: dict[str, Any]


@dataclass(frozen=True)
class UserText:
    text: str


@dataclass(frozen=True)
class AssistantTurn:
    # The provider's raw assistant message.
    raw: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    tool_use_id: str
    text: str
    is_error: bool = False


@dataclass(frozen=True)
class ToolResults:
    """Every result for one assistant turn, sent back together in one user message."""

    results: tuple[ToolResult, ...]


Message = UserText | AssistantTurn | ToolResults


@dataclass(frozen=True)
class ConversationRequest:
    model: str
    system: str
    messages: tuple[Message, ...]
    tools: tuple[ToolSpec, ...]
    # None → the model picks (auto); a tool name → that tool is forced.
    tool_choice: str | None
    max_tokens: int
    cacheable_prefix: str | None = None
    temperature: float = 0.0


@dataclass(frozen=True)
class ToolUse:
    id: str
    name: str
    # Whatever the model sent; validated by the caller.
    input: Any


@dataclass(frozen=True)
class TurnResult:
    message: AssistantTurn
    tool_uses: tuple[ToolUse, ...]
    stop_reason: StopReason
    raw_stop_reason: str
    usage: Usage


class LLMBackend(Protocol):
    def complete_structured(self, request: StructuredRequest) -> RawResult:
        """Raises `LLMUnavailable` (retryable) or `LLMRequestError` (not retryable)."""
        ...

    def complete_turn(self, request: ConversationRequest) -> TurnResult:
        """One model turn of a tool conversation. Raises like `complete_structured`."""
        ...
