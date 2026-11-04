from datetime import datetime

from pydantic import BaseModel

from app.coach.taxonomy import WeaknessTag

DEFAULT_RECENT_SESSIONS = 5
MAX_RECENT_SESSIONS = 20


class WeaknessTagStat(BaseModel):
    tag: WeaknessTag
    label: str
    # Evaluated answers tagged with it, across all sessions.
    count: int
    sessions_with_tag: int
    # The same count within the `recent_sessions` most recent sessions (the trend).
    recent_count: int


class DimensionAverages(BaseModel):
    """Mean 1-5 rubric scores over all evaluated answers; null before the first one."""

    structure: float | None
    relevance: float | None
    specificity: float | None
    evidence: float | None
    overall: float | None


class SessionTrend(BaseModel):
    session_id: int
    job_id: int
    job_title: str
    created_at: datetime
    evaluated_count: int
    average_score: float | None
    # Only tags that occurred in the session.
    tag_counts: dict[WeaknessTag, int]


class WeaknessDashboard(BaseModel):
    """`GET /weaknesses`: weakness tags and scores across the user's interview sessions.
    Only evaluated answers count; a session without one isn't in the trend."""

    evaluated_answers: int
    session_count: int
    # N, as requested: the trend covers at most this many sessions.
    recent_sessions: int
    # Every taxonomy tag, in taxonomy order, zeros included.
    tags: list[WeaknessTagStat]
    dimensions: DimensionAverages
    # The last N sessions with an evaluated answer, oldest first.
    trend: list[SessionTrend]
