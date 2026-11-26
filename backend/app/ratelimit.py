"""Per-user rate limits, as FastAPI dependencies keyed on the verified user id.

    @router.post("/x", dependencies=[Depends(LLM_LIMIT)])

`limits` (the library under slowapi) with in-memory storage: Render runs one instance, so
counters needn't be shared, and they reset on restart, which is fine for burst protection. The
daily spend limits that must survive restarts are the cost caps, read from `llm_calls`
(`app/llm/usage.py`). slowapi's decorator is not used: it keys on the client IP and needs a
`request` parameter on every route, while a dependency can use the user id from
`get_current_user_id`.

The storage lives on `app.state`, so every app (and every test client) starts empty.
"""

import math
import time
import uuid
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from limits import RateLimitItem, parse_many
from limits.storage import MemoryStorage
from limits.strategies import MovingWindowRateLimiter

from app.config import Settings, get_settings
from app.deps import get_current_user_id


def new_limiter() -> MovingWindowRateLimiter:
    return MovingWindowRateLimiter(MemoryStorage())


class RateLimit:
    """A named limit, e.g. `RateLimit("llm", "10/minute;60/hour")`: every window must have
    room for the request to count against any of them."""

    def __init__(self, name: str, spec: str) -> None:
        self.name = name
        self.spec = spec
        self.items: list[RateLimitItem] = parse_many(spec)

    def __call__(
        self,
        request: Request,
        user_id: Annotated[uuid.UUID, Depends(get_current_user_id)],
        settings: Annotated[Settings, Depends(get_settings)],
    ) -> None:
        if not settings.rate_limits_enabled:
            return
        limiter: MovingWindowRateLimiter = request.app.state.limiter
        key = str(user_id)
        full = [item for item in self.items if not limiter.test(item, self.name, key)]
        if full:
            reset = max(limiter.get_window_stats(i, self.name, key).reset_time for i in full)
            retry_after = max(1, math.ceil(reset - time.time()))
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                f"Too many requests. Try again in {_duration(retry_after)}.",
                headers={"Retry-After": str(retry_after)},
            )
        for item in self.items:
            limiter.hit(item, self.name, key)


def _duration(seconds: int) -> str:
    if seconds < 90:
        return f"{seconds} seconds"
    minutes = math.ceil(seconds / 60)
    return f"{minutes} minutes"


# Routes that call an LLM (each run costs money and takes seconds).
LLM_LIMIT = RateLimit("llm", "10/minute;60/hour")
# Uploads parse files and call Voyage.
UPLOAD_LIMIT = RateLimit("upload", "20/hour")
SEARCH_LIMIT = RateLimit("search", "60/minute")
# Account deletion calls the Supabase admin API.
ACCOUNT_LIMIT = RateLimit("account", "5/hour")
