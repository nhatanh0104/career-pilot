"""Account registration: an `app_users` row on the first authenticated request.

Sign-up itself happens in Supabase Auth; the API only learns about an account when its first
token arrives. Registering then gives the cost caps an account age (`app/llm/usage.py`) and
lets the API limit how many new accounts start per day, which is what keeps an open sign-up
from turning into an open bill.
"""

import logging
import uuid
from datetime import UTC, datetime, timedelta

from fastapi import HTTPException, status
from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.config import Settings
from app.db import Base
from app.models import AppUser, LlmCall

logger = logging.getLogger(__name__)

SIGNUPS_PAUSED = "New accounts are paused for today. Try again tomorrow."


def ensure_registered(
    db: Session, user_id: uuid.UUID, settings: Settings, known: set[uuid.UUID]
) -> None:
    """Insert the user's row unless it exists. `known` is a per-process cache, so after the
    first request a user costs no query.

    A new account is refused (403, nothing written) when `max_new_users_per_day` accounts
    registered in the last 24 h; it can try again later. Trusted users skip the limit.
    Concurrent first requests can overshoot the limit by a few: this is abuse protection,
    not a quota, so the count isn't locked.
    """
    if user_id in known:
        return
    exists = db.scalar(select(AppUser.user_id).where(AppUser.user_id == user_id))
    if exists is None:
        if user_id not in settings.trusted_user_ids:
            since = datetime.now(UTC) - timedelta(days=1)
            recent = db.scalar(
                select(func.count()).select_from(AppUser).where(AppUser.created_at >= since)
            )
            if recent >= settings.max_new_users_per_day:
                logger.warning("new account refused: %d registered in 24 h", recent)
                raise HTTPException(status.HTTP_403_FORBIDDEN, SIGNUPS_PAUSED)
        db.execute(insert(AppUser).values(user_id=user_id).on_conflict_do_nothing())
        db.commit()
    known.add(user_id)


def delete_account_data(db: Session, user_id: uuid.UUID) -> dict[str, int]:
    """Delete every row of the user, without committing: each table with a `user_id` column,
    dependents first (`requirements` / `requirement_matches` go with their jobs by cascade).
    `llm_calls` rows are kept for the cost history, with the user id removed.

    The tables come from `Base.metadata`, so a new table with a `user_id` is covered without
    a change here (and `test_account_api` checks that nothing is left)."""
    deleted: dict[str, int] = {}
    for table in reversed(Base.metadata.sorted_tables):
        if "user_id" not in table.c:
            continue
        if table.name == LlmCall.__tablename__:
            result = db.execute(
                update(table).where(table.c.user_id == user_id).values(user_id=None)
            )
        else:
            result = db.execute(delete(table).where(table.c.user_id == user_id))
        deleted[table.name] = result.rowcount
    return deleted
