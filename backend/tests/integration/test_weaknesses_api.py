"""`GET /weaknesses`: aggregates over evaluated interview turns, inserted directly (no LLM)."""

import uuid
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.coach.taxonomy import WEAKNESS_TAGS
from app.models import InterviewSession, InterviewTurn, Job, Requirement
from tests.auth_fakes import make_verifier
from tests.integration.helpers import make_client

pytestmark = pytest.mark.integration

T0 = datetime(2026, 11, 1, 9, tzinfo=UTC)


def _job(db: Session, user_id: uuid.UUID, title: str = "ML Engineer") -> Job:
    job = Job(
        user_id=user_id,
        company="Cartwheel Retail",
        title=title,
        jd_text="We build ML for retail.",
        requirements=[
            Requirement(text=f"Requirement {i}", priority="must", category="skill", ordinal=i)
            for i in range(3)
        ],
    )
    db.add(job)
    db.commit()
    return job


# (scores, tags) per evaluated turn; None = answered but not evaluated.
Turn = tuple[tuple[int, int, int, int], list[str]] | None


def _session(db: Session, job: Job, *turns: Turn, created: datetime = T0) -> InterviewSession:
    interview = InterviewSession(
        job_id=job.id,
        user_id=job.user_id,
        model="test-model",
        prompt_version="test.v1",
        created_at=created,
    )
    for i, turn in enumerate(turns):
        row = InterviewTurn(
            user_id=job.user_id,
            requirement_id=job.requirements[i % len(job.requirements)].id,
            ordinal=i,
            kind="technical",
            question=f"Question {i}?",
            answer="An answer.",
            answered_at=created,
        )
        if turn is not None:
            (structure, relevance, specificity, evidence), tags = turn
            scores = {
                "structure": structure,
                "relevance": relevance,
                "specificity": specificity,
                "evidence": evidence,
            }
            row.scores = scores
            # One decimal, half up, as the coach stores it (3.25 → 3.3).
            row.overall_score = (Decimal(sum(scores.values())) / 4).quantize(
                Decimal("0.1"), ROUND_HALF_UP
            )
            row.weakness_tags = tags
            row.feedback = "Feedback."
            row.evaluated_at = created
        interview.turns.append(row)
    db.add(interview)
    db.commit()
    return interview


def _tags(body: dict) -> dict[str, dict]:
    return {t["tag"]: t for t in body["tags"]}


def test_empty_user_gets_zeros(engine: Engine, user_id: uuid.UUID) -> None:
    body = make_client(engine, user_id).get("/weaknesses").json()

    assert body["evaluated_answers"] == 0
    assert body["session_count"] == 0
    assert body["recent_sessions"] == 5
    assert [t["tag"] for t in body["tags"]] == list(WEAKNESS_TAGS)
    assert all(t["count"] == t["recent_count"] == t["sessions_with_tag"] == 0 for t in body["tags"])
    assert set(body["dimensions"].values()) == {None}
    assert body["trend"] == []


def test_counts_and_averages_across_sessions(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    first = _session(
        db,
        _job(db, user_id, "Data Engineer"),
        ((3, 4, 2, 4), ["no_metrics", "vague_role"]),
        ((5, 5, 5, 5), []),
        None,  # answered, not evaluated: ignored
    )
    second = _session(
        db,
        _job(db, user_id, "ML Engineer"),
        ((2, 2, 1, 1), ["no_metrics", "rambling"]),
        created=T0 + timedelta(days=1),
    )
    # A session whose answers were never evaluated isn't counted or in the trend.
    _session(db, _job(db, user_id), None, created=T0 + timedelta(days=2))

    body = make_client(engine, user_id).get("/weaknesses").json()

    assert body["evaluated_answers"] == 3
    assert body["session_count"] == 2
    tags = _tags(body)
    assert tags["no_metrics"] == {
        "tag": "no_metrics",
        "label": "No metrics",
        "count": 2,
        "sessions_with_tag": 2,
        "recent_count": 2,
    }
    assert tags["vague_role"]["count"] == 1
    assert tags["rambling"]["count"] == 1
    assert tags["off_topic"]["count"] == 0
    assert body["dimensions"] == {
        "structure": 3.3,  # (3 + 5 + 2) / 3
        "relevance": 3.7,
        "specificity": 2.7,
        "evidence": 3.3,
        "overall": 3.3,  # mean of the stored 3.3, 5.0, 1.5
    }
    assert [t["session_id"] for t in body["trend"]] == [first.id, second.id]  # oldest first
    old, new = body["trend"]
    assert old["job_title"] == "Data Engineer"
    assert old["evaluated_count"] == 2
    assert old["average_score"] == 4.2  # (3.3 + 5.0) / 2
    assert old["tag_counts"] == {"no_metrics": 1, "vague_role": 1}
    assert new["tag_counts"] == {"no_metrics": 1, "rambling": 1}


def test_recent_sessions_limit_the_trend_not_the_totals(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    job = _job(db, user_id)
    _session(db, job, ((3, 3, 3, 3), ["vague_role"]))
    latest = _session(db, job, ((3, 3, 3, 3), ["no_metrics"]), created=T0 + timedelta(days=1))

    body = make_client(engine, user_id).get("/weaknesses", params={"sessions": 1}).json()

    assert body["recent_sessions"] == 1
    assert [t["session_id"] for t in body["trend"]] == [latest.id]
    tags = _tags(body)
    assert (tags["vague_role"]["count"], tags["vague_role"]["recent_count"]) == (1, 0)
    assert (tags["no_metrics"]["count"], tags["no_metrics"]["recent_count"]) == (1, 1)


@pytest.mark.parametrize("sessions", [0, 21, "x"])
def test_invalid_session_count_is_422(engine: Engine, user_id: uuid.UUID, sessions) -> None:
    response = make_client(engine, user_id).get("/weaknesses", params={"sessions": sessions})

    assert response.status_code == 422


def test_other_users_answers_are_not_counted(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    _session(db, _job(db, uuid.uuid4()), ((1, 1, 1, 1), ["off_topic"]))

    body = make_client(engine, user_id).get("/weaknesses").json()

    assert body["evaluated_answers"] == 0
    assert _tags(body)["off_topic"]["count"] == 0
    assert body["trend"] == []


def test_deleting_a_job_drops_its_answers(engine: Engine, db: Session, user_id: uuid.UUID) -> None:
    job = _job(db, user_id)
    _session(db, job, ((3, 3, 3, 3), ["too_generic"]))
    api = make_client(engine, user_id)
    assert api.get("/weaknesses").json()["evaluated_answers"] == 1

    assert api.delete(f"/jobs/{job.id}").status_code == 204

    body = api.get("/weaknesses").json()
    assert body["evaluated_answers"] == 0
    assert _tags(body)["too_generic"]["count"] == 0


def test_requires_a_token(engine: Engine) -> None:
    api = make_client(engine, uuid.uuid4(), verifier=make_verifier(), env="production")

    assert api.get("/weaknesses").status_code == 401
