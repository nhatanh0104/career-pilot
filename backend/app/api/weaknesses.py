import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.coach.stats import weakness_dashboard
from app.db import get_db
from app.deps import get_current_user_id
from app.schemas.weaknesses import (
    DEFAULT_RECENT_SESSIONS,
    MAX_RECENT_SESSIONS,
    WeaknessDashboard,
)

router = APIRouter(tags=["interviews"])

DbSession = Annotated[Session, Depends(get_db)]
UserId = Annotated[uuid.UUID, Depends(get_current_user_id)]


@router.get("/weaknesses")
def get_weaknesses(
    session: DbSession,
    user_id: UserId,
    sessions: Annotated[int, Query(ge=1, le=MAX_RECENT_SESSIONS)] = DEFAULT_RECENT_SESSIONS,
) -> WeaknessDashboard:
    """Weakness-tag counts and average rubric scores over every evaluated answer, plus a
    per-session trend over the last `sessions` interview sessions with an evaluated answer.
    A user with no evaluated answers gets zeros and an empty trend."""
    return weakness_dashboard(session, user_id, sessions)
