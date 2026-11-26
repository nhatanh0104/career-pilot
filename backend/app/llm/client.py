"""`LLM.parse`: the one function pipelines call to get validated structured output, and
`LLM.run_tools`: the bounded tool-calling loop (only the interview coach uses it).

Flow per call: model set? → cost cap → backend call (retrying throttling/5xx/timeouts with
backoff) → refusal / truncation checks → Pydantic validation (one retry with the errors fed
back) → `Parsed`. Every API attempt is recorded in `llm_calls`, failed ones included.

`run_tools` makes one such call per model turn (cost cap, retries, refusal/truncation checks
and `llm_calls` rows included); see its docstring for the loop rules.
"""

import logging
import random
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import partial
from typing import Annotated, Any, Protocol

import sentry_sdk
from fastapi import Depends
from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings
from app.db import get_sessionmaker
from app.llm.backend import (
    ConversationRequest,
    LLMBackend,
    Message,
    StopReason,
    StructuredRequest,
    ToolResult,
    ToolResults,
    ToolSpec,
    ToolUse,
    TurnResult,
    UserText,
)
from app.llm.bedrock_converse import ConverseBackend, converse_client, merge_tool_inputs
from app.llm.errors import (
    LLMError,
    LLMLoopExhausted,
    LLMNotConfigured,
    LLMRefusal,
    LLMSchemaError,
    LLMTruncated,
    LLMUnavailable,
)
from app.llm.pricing import Usage, cost_usd, is_priced
from app.llm.schema import tool_schema
from app.llm.tools import Tool, ToolError, ToolExecutor, ToolRun, ToolStep
from app.llm.usage import CapPolicy, SessionFactory, check_cost_cap, record_call

logger = logging.getLogger(__name__)

BACKOFF_BASE_S = 1.0
BACKOFF_MAX_S = 16.0
TOOL_NAME = "submit_result"
# Validation messages only, never the offending values: those can quote the JD or résumé.
MAX_ERRORS_FED_BACK = 10
DEFAULT_MAX_ITERATIONS = 6
NO_TOOL_CALL_REMINDER = f"Call {TOOL_NAME} with your result now."


class _Completion(Protocol):
    """What `_call` needs from a backend result (`RawResult` or `TurnResult`)."""

    @property
    def stop_reason(self) -> StopReason: ...
    @property
    def raw_stop_reason(self) -> str: ...
    @property
    def usage(self) -> Usage: ...


@dataclass(frozen=True)
class Prompt:
    version: str
    system: str
    user: str
    # The stable candidate-profile block, cached when the model supports it.
    cacheable_prefix: str | None = None


@dataclass(frozen=True)
class Parsed[T: BaseModel]:
    value: T
    model: str
    usage: Usage
    cost_usd: Decimal
    latency_ms: int
    # API calls made, retries included.
    attempts: int


class LLM:
    def __init__(
        self,
        backend: LLMBackend,
        settings: Settings,
        session_factory: SessionFactory,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._backend = backend
        self._settings = settings
        self._session_factory = session_factory
        self._sleep = sleep

    @property
    def judge_model(self) -> str | None:
        """MODEL_JUDGE for checking routes (e.g. `verify_claims`); None means MODEL_MAIN."""
        return self._settings.model_judge or None

    @property
    def interview_model(self) -> str | None:
        """MODEL_INTERVIEW for the interview routes; None means MODEL_MAIN."""
        return self._settings.model_interview or None

    @property
    def coach_model(self) -> str | None:
        """MODEL_COACH for answer evaluation, else MODEL_INTERVIEW; None means MODEL_MAIN."""
        return self._settings.model_coach or self.interview_model

    def parse[T: BaseModel](
        self,
        schema: type[T],
        *,
        route: str,
        prompt: Prompt,
        user_id: uuid.UUID | None,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> Parsed[T]:
        """Structured output validated as `schema`. `model` defaults to MODEL_MAIN.

        Raises an `LLMError` subclass; see `app.llm.errors`.
        """
        model = model or self._settings.model_main
        if not model:
            raise LLMNotConfigured("MODEL_MAIN is not set.")
        request = StructuredRequest(
            model=model,
            system=prompt.system,
            user=prompt.user,
            tool_name=TOOL_NAME,
            tool_description=f"Submit the result as a {schema.__name__} object.",
            json_schema=tool_schema(schema),
            max_tokens=max_tokens or self._settings.llm_max_output_tokens,
            cacheable_prefix=prompt.cacheable_prefix,
        )
        log = _CallLog(self._session_factory, route, model, prompt.version, user_id)
        try:
            result = self._call(lambda: self._backend.complete_structured(request), log)
            try:
                value = schema.model_validate(result.tool_input)
            except ValidationError as first:
                logger.warning("%s: schema validation failed, retrying once", route)
                log.mark_last("schema_error", _summarize(first))
                retry = _with_feedback(request, first)
                result = self._call(lambda: self._backend.complete_structured(retry), log)
                try:
                    value = schema.model_validate(result.tool_input)
                except ValidationError as second:
                    log.mark_last("schema_error", _summarize(second))
                    raise LLMSchemaError(
                        f"{route}: output failed validation twice: {_summarize(second)}"
                    ) from second
        finally:
            log.flush()
        return Parsed(
            value=value,
            model=model,
            usage=log.total_usage,
            cost_usd=log.total_cost,
            latency_ms=log.total_latency_ms,
            attempts=log.attempts,
        )

    def run_tools[T: BaseModel](
        self,
        schema: type[T],
        *,
        tools: Sequence[Tool],
        execute: ToolExecutor,
        route: str,
        prompt: Prompt,
        user_id: uuid.UUID | None,
        model: str | None = None,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        max_tokens: int | None = None,
    ) -> ToolRun[T]:
        """A bounded tool-calling loop that ends with a result validated as `schema`.

        The model sees `tools` plus `submit_result` (input schema = `schema`) with
        `toolChoice` auto, for at most `max_iterations` turns:
        - A valid `submit_result` call ends the loop. Other calls in that same turn are
          ignored (logged).
        - Each other tool call is validated against its argument model and run by `execute`.
          An unknown tool, invalid arguments or a failing tool becomes an error result
          (`is_error`) and the loop goes on. All of a turn's results go back in one message.
        - An invalid `submit_result` gets an error result with the validation messages (never
          the values), like `parse`'s schema retry.
        - A turn without any tool call gets a reminder to submit.
        - The last turn forces `submit_result`, so the loop always asks for a result. Still
          none → `LLMLoopExhausted`.

        Raises an `LLMError` subclass; see `app.llm.errors`.
        """
        model = model or self._settings.model_main
        if not model:
            raise LLMNotConfigured("MODEL_MAIN is not set.")
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        by_name = {t.name: t for t in tools}
        if TOOL_NAME in by_name:
            raise ValueError(f"{TOOL_NAME} is reserved for the final result")
        submit = ToolSpec(
            TOOL_NAME,
            f"Submit your final result as a {schema.__name__} object. Call it exactly once, "
            "when you are done.",
            tool_schema(schema),
        )
        specs = (*(ToolSpec(t.name, t.description, tool_schema(t.args)) for t in tools), submit)
        messages: list[Message] = [UserText(prompt.user)]
        steps: list[ToolStep] = []
        log = _CallLog(self._session_factory, route, model, prompt.version, user_id)
        try:
            for iteration in range(1, max_iterations + 1):
                forced = iteration == max_iterations
                request = ConversationRequest(
                    model=model,
                    system=prompt.system,
                    messages=tuple(messages),
                    tools=specs,
                    tool_choice=TOOL_NAME if forced else None,
                    max_tokens=max_tokens or self._settings.llm_max_output_tokens,
                    cacheable_prefix=prompt.cacheable_prefix,
                )
                turn = self._call(partial(self._backend.complete_turn, request), log)
                messages.append(turn.message)
                if not turn.tool_uses:
                    logger.info("%s: turn %d had no tool call", route, iteration)
                    messages.append(UserText(NO_TOOL_CALL_REMINDER))
                    continue

                value, results = self._handle_turn(
                    schema, turn, by_name, execute, iteration, steps, log
                )
                if value is not None:
                    return ToolRun(
                        value=value,
                        model=model,
                        steps=steps,
                        iterations=iteration,
                        forced=forced,
                        usage=log.total_usage,
                        cost_usd=log.total_cost,
                        latency_ms=log.total_latency_ms,
                        attempts=log.attempts,
                    )
                messages.append(ToolResults(tuple(results)))
            log.mark_last("loop_exhausted", f"no valid {TOOL_NAME} in {max_iterations} turns")
            raise LLMLoopExhausted(
                f"{route}: no valid result after {max_iterations} turns ({len(steps)} tool calls)"
            )
        finally:
            log.flush()

    def _handle_turn[T: BaseModel](
        self,
        schema: type[T],
        turn: TurnResult,
        by_name: dict[str, Tool],
        execute: ToolExecutor,
        iteration: int,
        steps: list[ToolStep],
        log: "_CallLog",
    ) -> tuple[T | None, list[ToolResult]]:
        """The validated result if this turn submitted one, else the results to send back."""
        submits = [u for u in turn.tool_uses if u.name == TOOL_NAME]
        submit_error: str | None = None
        if submits:
            # Nova Lite can split one result over several calls (see `merge_tool_inputs`).
            raw = merge_tool_inputs([u.input for u in submits])
            try:
                value = schema.model_validate(raw)
            except ValidationError as exc:
                submit_error = _summarize(exc)
                log.mark_last("schema_error", submit_error)
                steps.append(
                    ToolStep(iteration, TOOL_NAME, _args(raw), ok=False, error=submit_error)
                )
            else:
                steps.append(ToolStep(iteration, TOOL_NAME, None, ok=True))
                ignored = len(turn.tool_uses) - len(submits)
                if ignored:
                    logger.info(
                        "%s: ignored %d tool calls sent with the result", log.route, ignored
                    )
                return value, []

        results: list[ToolResult] = []
        for use in turn.tool_uses:
            if use.name == TOOL_NAME:
                results.append(
                    ToolResult(
                        use.id,
                        "Your result did not match the required schema. Errors: "
                        f"{submit_error}. Call {TOOL_NAME} again with a corrected result.",
                        is_error=True,
                    )
                )
                continue
            result, step = _run_tool(use, by_name, execute, iteration, log.route)
            results.append(result)
            steps.append(step)
        return None, results

    def _call[R: _Completion](self, send: Callable[[], R], log: "_CallLog") -> R:
        """One logical call: retries transient failures, rejects refusals/truncation."""
        for attempt in range(self._settings.llm_max_retries + 1):
            # Before every attempt, so a retry storm can't run past the cap; earlier attempts
            # are flushed first so they count.
            log.flush()
            check_cost_cap(
                self._session_factory,
                self._settings.daily_cost_cap_usd,
                user_id=log.user_id,
                policy=CapPolicy.from_settings(self._settings),
            )
            started = time.monotonic()
            try:
                result = send()
            except LLMUnavailable as exc:
                log.add(Usage(), started, exc.kind, str(exc))
                if attempt == self._settings.llm_max_retries:
                    raise LLMUnavailable(
                        f"{log.route}: failed after {attempt + 1} tries: {exc}"
                    ) from exc
                delay = _backoff(attempt)
                logger.warning("%s: %s, retrying in %.1fs", log.route, exc, delay)
                self._sleep(delay)
                continue
            except LLMError as exc:
                log.add(Usage(), started, exc.kind, str(exc))
                raise

            log.add(result.usage, started, "ok")
            if result.stop_reason == "refusal":
                log.mark_last("refusal", result.raw_stop_reason)
                raise LLMRefusal(f"{log.route}: model stopped with {result.raw_stop_reason}")
            if result.stop_reason == "max_tokens":
                log.mark_last("truncated", result.raw_stop_reason)
                raise LLMTruncated(f"{log.route}: output hit the max-token limit")
            return result
        raise AssertionError("unreachable")


class _CallLog:
    """Buffers this call's attempt rows so a status can be corrected after validation, and
    writes them to `llm_calls` on `flush()` (each row exactly once)."""

    def __init__(
        self,
        session_factory: SessionFactory,
        route: str,
        model: str,
        prompt_version: str,
        user_id: uuid.UUID | None,
    ) -> None:
        self._session_factory = session_factory
        self.route = route
        self._model = model
        self._prompt_version = prompt_version
        self.user_id = user_id
        self._pending: list[dict] = []
        self.attempts = 0
        self.total_usage = Usage()
        self.total_cost = Decimal(0)
        self.total_latency_ms = 0
        # On the request's Sentry scope (no-op without SENTRY_DSN), so a 5xx after an LLM
        # failure shows which route and model; never prompt text.
        sentry_sdk.set_tags({"llm.route": route, "llm.model": model})

    def add(self, usage: Usage, started: float, status: str, error: str | None = None) -> None:
        latency_ms = round((time.monotonic() - started) * 1000)
        cost = cost_usd(self._model, usage)
        self.attempts += 1
        self.total_usage = Usage(
            self.total_usage.input_tokens + usage.input_tokens,
            self.total_usage.output_tokens + usage.output_tokens,
            self.total_usage.cache_read_tokens + usage.cache_read_tokens,
            self.total_usage.cache_write_tokens + usage.cache_write_tokens,
        )
        self.total_cost += cost
        self.total_latency_ms += latency_ms
        if status != "ok":
            sentry_sdk.set_tag("llm.status", status)
        self._pending.append(
            {
                "usage": usage,
                "cost": cost,
                "latency_ms": latency_ms,
                "status": status,
                "error": error,
            }
        )

    def mark_last(self, status: str, error: str | None) -> None:
        """Correct the newest row: the API call succeeded but its output was unusable.
        Always called before the next attempt flushes it."""
        self._pending[-1].update(status=status, error=error)

    def flush(self) -> None:
        for row in self._pending:
            record_call(
                self._session_factory,
                route=self.route,
                model=self._model,
                prompt_version=self._prompt_version,
                user_id=self.user_id,
                **row,
            )
        self._pending.clear()


def _args(raw: Any) -> dict[str, Any] | None:
    return raw if isinstance(raw, dict) else None


def _run_tool(
    use: ToolUse, by_name: dict[str, Tool], execute: ToolExecutor, iteration: int, route: str
) -> tuple[ToolResult, ToolStep]:
    """Run one tool call; every failure becomes an error result the model can react to."""
    tool = by_name.get(use.name)
    error: str
    if tool is None:
        error = f"Unknown tool {use.name[:40]!r}. Available: {', '.join(by_name)}, {TOOL_NAME}."
    else:
        try:
            args = tool.args.model_validate(use.input)
        except ValidationError as exc:
            error = f"Invalid arguments: {_summarize(exc)}"
        else:
            try:
                output = execute(tool.name, args)
            except ToolError as exc:
                error = str(exc)
            except Exception:
                # Details stay in the server log; the model only learns that the tool failed.
                logger.exception("%s: tool %s failed", route, tool.name)
                error = f"{tool.name} failed with an internal error. Continue without it."
            else:
                return (
                    ToolResult(use.id, output.text),
                    ToolStep(iteration, use.name, _args(use.input), ok=True, data=output.data),
                )
    logger.info("%s: tool call %s → error: %s", route, use.name[:40], error)
    return (
        ToolResult(use.id, f"Error: {error}", is_error=True),
        ToolStep(iteration, use.name[:40], _args(use.input), ok=False, error=error),
    )


def _backoff(attempt: int) -> float:
    return min(BACKOFF_MAX_S, BACKOFF_BASE_S * 2**attempt) * random.uniform(0.5, 1.0)


def _summarize(error: ValidationError) -> str:
    """`loc: msg` lines without input values (they can quote the JD or résumé)."""
    lines = [
        f"{'.'.join(str(part) for part in item['loc']) or '(root)'}: {item['msg']}"
        for item in error.errors(include_input=False, include_url=False)[:MAX_ERRORS_FED_BACK]
    ]
    return "; ".join(lines)


def _with_feedback(request: StructuredRequest, error: ValidationError) -> StructuredRequest:
    feedback = (
        "\n\nYour previous output did not match the required schema. Errors:\n"
        f"{_summarize(error)}\n"
        f"Call {request.tool_name} again with output that matches the schema exactly."
    )
    return StructuredRequest(
        **{**request.__dict__, "user": request.user + feedback},
    )


def build_llm(settings: Settings, session_factory: SessionFactory | None = None) -> LLM:
    if not settings.model_main:
        raise LLMNotConfigured("MODEL_MAIN is not set.")
    # An unpriced model would log cost 0 and the daily cap would never trip.
    for model in filter(
        None,
        (
            settings.model_main,
            settings.model_judge,
            settings.model_interview,
            settings.model_coach,
        ),
    ):
        if not is_priced(model) and settings.env != "local":
            raise LLMNotConfigured(f"No price entry for {model} in app/llm/pricing.py.")
    backend = ConverseBackend(converse_client(settings.aws_region, settings.llm_timeout_s))
    return LLM(backend, settings, session_factory or get_sessionmaker())


def get_llm(settings: Annotated[Settings, Depends(get_settings)]) -> Iterator[LLM | None]:
    """FastAPI dependency: `None` when no model is configured, so routes answer 503."""
    try:
        llm = build_llm(settings)
    except LLMNotConfigured as exc:
        if settings.model_main:
            logger.error("LLM disabled: %s", exc)
        yield None
        return
    yield llm
