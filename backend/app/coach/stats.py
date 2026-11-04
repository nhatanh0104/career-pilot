"""Weakness aggregates across a user's interview sessions (`GET /weaknesses`). Read-only SQL
over the evaluated turns; nothing here is stored, so it's always in step with the turns
(deleting a job or session, or re-answering a question, changes the numbers right away)."""

import uuid
from collections import Counter, defaultdict
from collections.abc import Iterable
from decimal import ROUND_HALF_UP, Decimal

from sqlalchemy import ColumnElement, Numeric, distinct, func, select
from sqlalchemy.orm import Session

from app.coach.taxonomy import TAXONOMY, WEAKNESS_TAGS
from app.models import InterviewSession, InterviewTurn, Job
from app.schemas.interviews import AnswerScores
from app.schemas.weaknesses import (
    DimensionAverages,
    SessionTrend,
    WeaknessDashboard,
    WeaknessTagStat,
)

DIMENSIONS = tuple(AnswerScores.model_fields)


def weakness_dashboard(session: Session, user_id: uuid.UUID, recent: int) -> WeaknessDashboard:
    evaluated = _evaluated(user_id)
    totals = session.execute(
        select(
            func.count(InterviewTurn.id).label("answers"),
            func.count(distinct(InterviewTurn.session_id)).label("sessions"),
            func.avg(InterviewTurn.overall_score).label("overall"),
            *(
                func.avg(InterviewTurn.scores[name].astext.cast(Numeric)).label(name)
                for name in DIMENSIONS
            ),
        ).where(*evaluated)
    ).one()

    trend = _recent_sessions(session, user_id, recent)
    recent_counts: Counter[str] = Counter()
    for item in trend:
        recent_counts.update(item.tag_counts)

    tags = _tags_subquery(user_id)
    all_time = {
        row.tag: row
        for row in session.execute(
            select(
                tags.c.tag,
                func.count().label("count"),
                func.count(distinct(tags.c.session_id)).label("sessions"),
            ).group_by(tags.c.tag)
        )
    }

    return WeaknessDashboard(
        evaluated_answers=totals.answers,
        session_count=totals.sessions,
        recent_sessions=recent,
        tags=[
            WeaknessTagStat(
                tag=tag,
                label=TAXONOMY[tag].label,
                count=all_time[tag].count if tag in all_time else 0,
                sessions_with_tag=all_time[tag].sessions if tag in all_time else 0,
                recent_count=recent_counts[tag],
            )
            for tag in WEAKNESS_TAGS
        ],
        dimensions=DimensionAverages(
            overall=round_score(totals.overall),
            **{name: round_score(getattr(totals, name)) for name in DIMENSIONS},
        ),
        trend=trend,
    )


def _evaluated(user_id: uuid.UUID) -> list[ColumnElement[bool]]:
    return [InterviewTurn.user_id == user_id, InterviewTurn.evaluated_at.is_not(None)]


def _tags_subquery(user_id: uuid.UUID, session_ids: Iterable[int] | None = None):
    """One row per (evaluated turn, tag). Postgres doesn't allow grouping by a set-returning
    function directly, hence the subquery."""
    query = select(
        InterviewTurn.session_id,
        func.unnest(InterviewTurn.weakness_tags).label("tag"),
    ).where(*_evaluated(user_id))
    if session_ids is not None:
        query = query.where(InterviewTurn.session_id.in_(list(session_ids)))
    return query.subquery()


def _recent_sessions(session: Session, user_id: uuid.UUID, limit: int) -> list[SessionTrend]:
    rows = session.execute(
        select(
            InterviewSession.id,
            InterviewSession.job_id,
            InterviewSession.created_at,
            Job.title,
            func.count(InterviewTurn.id).label("evaluated"),
            func.avg(InterviewTurn.overall_score).label("average"),
        )
        .join(InterviewTurn, InterviewTurn.session_id == InterviewSession.id)
        .join(Job, Job.id == InterviewSession.job_id)
        .where(InterviewSession.user_id == user_id, *_evaluated(user_id))
        .group_by(InterviewSession.id, Job.title)
        .order_by(InterviewSession.created_at.desc(), InterviewSession.id.desc())
        .limit(limit)
    ).all()
    if not rows:
        return []

    counts: dict[int, dict[str, int]] = defaultdict(dict)
    tags = _tags_subquery(user_id, (r.id for r in rows))
    for session_id, tag, n in session.execute(
        select(tags.c.session_id, tags.c.tag, func.count()).group_by(tags.c.session_id, tags.c.tag)
    ):
        counts[session_id][tag] = n

    return [
        SessionTrend(
            session_id=r.id,
            job_id=r.job_id,
            job_title=r.title,
            created_at=r.created_at,
            evaluated_count=r.evaluated,
            average_score=round_score(r.average),
            # Taxonomy order, so the JSON is stable.
            tag_counts={t: counts[r.id][t] for t in WEAKNESS_TAGS if t in counts[r.id]},
        )
        for r in reversed(rows)
    ]


def round_score(value: Decimal | float | None) -> float | None:
    """A mean score for display: one decimal, half up on the exact value (Postgres `avg`
    returns a Decimal), like the per-answer overall score in `coach.evaluate`."""
    if value is None:
        return None
    return float(Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
