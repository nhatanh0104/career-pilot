"""The provider-facing interface. `LLM.parse` (client.py) is the only caller.

A backend sends one structured-output request and normalizes the response. Retries, logging,
cost and validation live in the client, so every backend behaves the same.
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


class LLMBackend(Protocol):
    def complete_structured(self, request: StructuredRequest) -> RawResult:
        """Raises `LLMUnavailable` (retryable) or `LLMRequestError` (not retryable)."""
        ...
