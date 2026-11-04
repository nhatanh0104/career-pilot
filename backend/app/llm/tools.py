"""Types for `LLM.run_tools`, the bounded tool-calling loop (client.py).

The loop is generic: a pipeline passes the tools (name, description, argument model) and an
executor that runs them. `app.llm` never touches the database or knows what a tool does.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from pydantic import BaseModel

from app.llm.pricing import Usage


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    # Validated before the executor sees them; invalid arguments go back to the model as an
    # error result.
    args: type[BaseModel]


@dataclass(frozen=True)
class ToolOutput:
    # What the model reads.
    text: str
    # For the caller only (e.g. the chunk ids a search returned); never sent to the model.
    data: Any = None


class ToolError(Exception):
    """Raised by an executor for an expected failure (e.g. an unknown requirement label). Its
    message goes to the model as the error result, so it must not contain private text.
    Any other exception is reported to the model as an internal error, without details."""


ToolExecutor = Callable[[str, BaseModel], ToolOutput]


@dataclass(frozen=True)
class ToolStep:
    """One tool call the model made, the final-result tool's failed attempts included."""

    iteration: int
    tool: str
    # The model's arguments as sent (a dict when it sent one), valid or not.
    args: dict[str, Any] | None
    ok: bool
    error: str | None = None
    data: Any = None


@dataclass(frozen=True)
class ToolRun[T: BaseModel]:
    value: T
    model: str
    steps: list[ToolStep] = field(default_factory=list)
    # Model turns used, the final one included.
    iterations: int = 0
    # True when the result only came on the forced last turn.
    forced: bool = False
    usage: Usage = field(default_factory=Usage)
    cost_usd: Decimal = Decimal(0)
    latency_ms: int = 0
    # API calls made, retries included.
    attempts: int = 0
