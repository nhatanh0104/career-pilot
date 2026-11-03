"""`LLM.parse`: the one function pipelines call to get validated structured output.

Flow per call: model set? → cost cap → backend call (retrying throttling/5xx/timeouts with
backoff) → refusal / truncation checks → Pydantic validation (one retry with the errors fed
back) → `Parsed`. Every API attempt is recorded in `llm_calls`, failed ones included.
"""

import logging
import random
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from decimal import Decimal
from typing import Annotated

from fastapi import Depends
from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings
from app.db import get_sessionmaker
from app.llm.backend import LLMBackend, RawResult, StructuredRequest
from app.llm.bedrock_converse import ConverseBackend, converse_client
from app.llm.errors import (
    LLMError,
    LLMNotConfigured,
    LLMRefusal,
    LLMSchemaError,
    LLMTruncated,
    LLMUnavailable,
)
from app.llm.pricing import Usage, cost_usd, is_priced
from app.llm.schema import tool_schema
from app.llm.usage import SessionFactory, check_cost_cap, record_call

logger = logging.getLogger(__name__)

BACKOFF_BASE_S = 1.0
BACKOFF_MAX_S = 16.0
TOOL_NAME = "submit_result"
# Validation messages only, never the offending values: those can quote the JD or résumé.
MAX_ERRORS_FED_BACK = 10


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
            result = self._call(request, log)
            try:
                value = schema.model_validate(result.tool_input)
            except ValidationError as first:
                logger.warning("%s: schema validation failed, retrying once", route)
                log.mark_last("schema_error", _summarize(first))
                result = self._call(_with_feedback(request, first), log)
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

    def _call(self, request: StructuredRequest, log: "_CallLog") -> RawResult:
        """One logical call: retries transient failures, rejects refusals/truncation."""
        for attempt in range(self._settings.llm_max_retries + 1):
            # Before every attempt, so a retry storm can't run past the cap; earlier attempts
            # are flushed first so they count.
            log.flush()
            check_cost_cap(self._session_factory, self._settings.daily_cost_cap_usd)
            started = time.monotonic()
            try:
                result = self._backend.complete_structured(request)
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
                raise LLMTruncated(f"{log.route}: output hit the {request.max_tokens}-token limit")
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
        self._user_id = user_id
        self._pending: list[dict] = []
        self.attempts = 0
        self.total_usage = Usage()
        self.total_cost = Decimal(0)
        self.total_latency_ms = 0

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
                user_id=self._user_id,
                **row,
            )
        self._pending.clear()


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
        None, (settings.model_main, settings.model_judge, settings.model_interview)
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
