"""`llm_calls` bookkeeping: one row per API attempt, and the daily cost cap read from it.

Both use their own short-lived session, separate from the request's. Rows are committed even
when the request later rolls back, and failed attempts are counted too.
"""

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Literal

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.llm.errors import CostCapExceeded, PublicCostCapExceeded, UserCostCapExceeded
from app.llm.pricing import Usage
from app.models import AppUser, LlmCall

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


def _day_start(now: datetime | None) -> datetime:
    now = now or datetime.now(UTC)
    return now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


def spent_today(
    session: Session, now: datetime | None = None, user_id: uuid.UUID | None = None
) -> Decimal:
    """Spend since 00:00 UTC, across all users (the global cap protects the AWS bill) or for
    one user (so one account can't use up everyone's budget)."""
    query = select(func.coalesce(func.sum(LlmCall.cost_usd), 0)).where(
        LlmCall.created_at >= _day_start(now)
    )
    if user_id is not None:
        query = query.where(LlmCall.user_id == user_id)
    return Decimal(session.scalar(query))


Tier = Literal["trusted", "new", "regular"]


@dataclass(frozen=True)
class CapPolicy:
    """The per-user caps (from settings). `None` turns a cap off.

    - `user_cap_usd`: every signed-in user, per UTC day.
    - `new_user_cap_usd`: replaces it while the account (`app_users.created_at`) is younger
      than `new_user_days`. Trusted users and users without an `app_users` row (scripts,
      tests: the API registers everyone) are never new.
    - `public_cap_usd`: today's spend of all users outside `trusted`, checked for untrusted
      users only, so self-serve accounts can't lock out the owner and the demo account.
    """

    user_cap_usd: float | None = None
    new_user_cap_usd: float | None = None
    new_user_days: int = 7
    public_cap_usd: float | None = None
    trusted: frozenset[uuid.UUID] = field(default_factory=frozenset)

    @classmethod
    def from_settings(cls, settings: Settings) -> "CapPolicy":
        return cls(
            user_cap_usd=settings.user_daily_cost_cap_usd,
            new_user_cap_usd=settings.new_user_daily_cost_cap_usd,
            new_user_days=settings.new_user_days,
            public_cap_usd=settings.public_daily_cost_cap_usd,
            trusted=frozenset(settings.trusted_user_ids),
        )

    def cap_for(self, tier: Tier) -> float | None:
        if tier == "new" and self.new_user_cap_usd is not None:
            if self.user_cap_usd is None:
                return self.new_user_cap_usd
            return min(self.new_user_cap_usd, self.user_cap_usd)
        return self.user_cap_usd


def user_tier(
    session: Session, user_id: uuid.UUID, policy: CapPolicy, now: datetime | None = None
) -> Tier:
    if user_id in policy.trusted:
        return "trusted"
    created_at = session.scalar(select(AppUser.created_at).where(AppUser.user_id == user_id))
    now = now or datetime.now(UTC)
    if created_at is not None and now - created_at < timedelta(days=policy.new_user_days):
        return "new"
    return "regular"


def public_spent_today(
    session: Session, trusted: frozenset[uuid.UUID], now: datetime | None = None
) -> Decimal:
    """Today's spend of signed-in users outside `trusted` (calls without a user don't count)."""
    query = select(func.coalesce(func.sum(LlmCall.cost_usd), 0)).where(
        LlmCall.created_at >= _day_start(now), LlmCall.user_id.is_not(None)
    )
    if trusted:
        query = query.where(LlmCall.user_id.not_in(trusted))
    return Decimal(session.scalar(query))


def check_cost_cap(
    session_factory: SessionFactory,
    cap_usd: float,
    user_id: uuid.UUID | None = None,
    user_cap_usd: float | None = None,
    policy: CapPolicy | None = None,
) -> None:
    """Raise before a call when today's spend reached a cap: the global one, then (for a
    signed-in user) the public pool and the user's own. `policy` supersedes `user_cap_usd`.
    Calls without a user (evals, scripts) only count against the global cap."""
    policy = policy or CapPolicy(user_cap_usd=user_cap_usd)
    with session_factory() as session:
        spent = spent_today(session)
        if spent >= Decimal(str(cap_usd)):
            raise CostCapExceeded(f"Daily LLM cost cap reached (${spent} of ${cap_usd}).")
        if user_id is None:
            return
        tier = user_tier(session, user_id, policy)
        if tier != "trusted" and policy.public_cap_usd is not None:
            public = public_spent_today(session, policy.trusted)
            if public >= Decimal(str(policy.public_cap_usd)):
                raise PublicCostCapExceeded(
                    f"Public daily LLM cost cap reached (${public} of ${policy.public_cap_usd})."
                )
        user_cap = policy.cap_for(tier)
        if user_cap is None:
            return
        user_spent = spent_today(session, user_id=user_id)
    if user_spent >= Decimal(str(user_cap)):
        raise UserCostCapExceeded(
            f"Daily per-user LLM cost cap reached (${user_spent} of ${user_cap}, {tier} account)."
        )
