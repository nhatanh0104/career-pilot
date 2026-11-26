import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class AccountOut(BaseModel):
    """What the API knows about the signed-in account (identity details live in Supabase)."""

    user_id: uuid.UUID
    # When the API first saw the account; null only for users registered outside the API.
    created_at: datetime | None
    # `new`: younger than `new_user_days`, with the lower daily cap. `trusted`: owner/demo.
    tier: Literal["trusted", "new", "regular"]
    # AI spend since 00:00 UTC and this account's cap (null = no per-account cap).
    spent_today_usd: float
    daily_cap_usd: float | None
    documents: int
    max_documents: int
    jobs: int
    max_jobs: int
