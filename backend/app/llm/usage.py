"""`llm_calls` bookkeeping: one row per API attempt, and the daily cost cap read from it.

Both use their own short-lived session, separate from the request's. Rows are committed even
when the request later rolls back, and failed attempts are counted too.
"""

import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.llm.errors import CostCapExceeded
from app.llm.pricing import Usage
from app.models import LlmCall

SessionFactory = Callable[[], Session]


def record_call(
    session_factory: SessionFactory,
    *,
    route: str,
    model: str,
    prompt_version: str,
    user_id: uuid.UUID | None,
    usage: Usage,
    cost: Decimal,
    latency_ms: int,
    status: str,
    error: str | None = None,
) -> None:
    """Never pass prompt text: `error` is an error class / provider code, nothing more."""
    with session_factory() as session:
        session.add(
            LlmCall(
                user_id=user_id,
                route=route,
                model=model,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                cost_usd=cost,
                latency_ms=latency_ms,
                status=status,
                error=error,
                prompt_version=prompt_version,
            )
        )
        session.commit()


def spent_today(session: Session, now: datetime | None = None) -> Decimal:
    """Spend since 00:00 UTC across all users (the cap protects the AWS bill, not a user)."""
    now = now or datetime.now(UTC)
    start = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    total = session.scalar(
        select(func.coalesce(func.sum(LlmCall.cost_usd), 0)).where(LlmCall.created_at >= start)
    )
    return Decimal(total)


def check_cost_cap(session_factory: SessionFactory, cap_usd: float) -> None:
    with session_factory() as session:
        spent = spent_today(session)
    if spent >= Decimal(str(cap_usd)):
        raise CostCapExceeded(f"Daily LLM cost cap reached (${spent} of ${cap_usd}).")
