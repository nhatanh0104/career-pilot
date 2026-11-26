"""Account routes and registration: `GET /me`, `DELETE /me`, the new-account limit."""

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import Engine, delete, func, select
from sqlalchemy.orm import Session

from app.db import Base
from app.models import (
    AppUser,
    FitAnalysis,
    GeneratedDoc,
    InterviewSession,
    InterviewTurn,
    Job,
    LlmCall,
    Requirement,
    RequirementMatch,
)
from app.supabase_admin import AdminError
from tests.auth_fakes import make_token, make_verifier
from tests.integration.helpers import make_client, upload

pytestmark = pytest.mark.integration

RESUME = b"# Sam Rivera\n\n## Experience\n\n### Data Analyst, Acme\n\n- Built dashboards in SQL.\n"


class FakeAdmin:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.deleted: list[uuid.UUID] = []

    def delete_user(self, user_id: uuid.UUID) -> None:
        if self.fail:
            raise AdminError("Supabase admin API returned 500")
        self.deleted.append(user_id)


def _bearer(user_id: uuid.UUID) -> dict[str, str]:
    return {"Authorization": f"Bearer {make_token(user_id)}"}


def _seed_everything(engine: Engine, user_id: uuid.UUID) -> None:
    """One row of the user in every table that has a `user_id` (plus the cascaded ones)."""
    assert upload(make_client(engine, user_id), "resume.md", RESUME).status_code == 201
    with Session(engine) as db:
        requirement = Requirement(text="SQL", priority="must", category="skill", ordinal=0)
        job = Job(user_id=user_id, company="Acme", title="Analyst", jd_text="SQL.")
        job.requirements = [requirement]
        db.add(job)
        db.flush()
        analysis = FitAnalysis(
            job_id=job.id, user_id=user_id, overall_score=50, model="m", prompt_version="p"
        )
        db.add(analysis)
        db.flush()
        db.add(
            RequirementMatch(
                analysis_id=analysis.id,
                requirement_id=requirement.id,
                level="partial",
                rationale="Some SQL.",
                evidence_chunk_ids=[],
            )
        )
        db.add(
            GeneratedDoc(
                job_id=job.id,
                user_id=user_id,
                kind="cover_letter",
                content={"claims": []},
                model="m",
                prompt_version="p",
                verifier_model="m",
                verifier_prompt_version="p",
            )
        )
        interview = InterviewSession(job_id=job.id, user_id=user_id, model="m", prompt_version="p")
        interview.turns.append(
            InterviewTurn(
                user_id=user_id,
                requirement_id=requirement.id,
                ordinal=0,
                kind="technical",
                question="Q?",
            )
        )
        db.add(interview)
        db.add(
            LlmCall(
                user_id=user_id,
                route="seed",
                model="m",
                cost_usd=Decimal("0.01"),
                latency_ms=1,
                status="ok",
                prompt_version="p",
            )
        )
        db.merge(AppUser(user_id=user_id))
        db.commit()


def _rows_left(engine: Engine, user_id: uuid.UUID) -> dict[str, int]:
    with Session(engine) as db:
        return {
            table.name: db.scalar(
                select(func.count()).select_from(table).where(table.c.user_id == user_id)
            )
            for table in Base.metadata.sorted_tables
            if "user_id" in table.c
        }


def test_first_request_registers_the_account(engine: Engine) -> None:
    user = uuid.uuid4()
    api = make_client(engine, user, verifier=make_verifier(), env="production")

    assert api.get("/jobs", headers=_bearer(user)).status_code == 200
    assert api.get("/jobs", headers=_bearer(user)).status_code == 200
    with Session(engine) as db:
        assert db.scalar(select(func.count()).where(AppUser.user_id == user)) == 1


def test_new_accounts_pause_at_the_daily_limit(engine: Engine) -> None:
    with Session(engine) as db:
        db.execute(delete(AppUser).where(AppUser.created_at >= datetime.now(UTC) - timedelta(1)))
        db.add_all([AppUser(user_id=uuid.uuid4()) for _ in range(2)])
        db.commit()
    trusted, stranger = uuid.uuid4(), uuid.uuid4()
    api = make_client(
        engine,
        stranger,
        verifier=make_verifier(),
        env="production",
        max_new_users_per_day=2,
        trusted_user_ids=[trusted],
    )

    refused = api.get("/jobs", headers=_bearer(stranger))
    assert refused.status_code == 403
    assert "paused" in refused.json()["detail"]
    assert api.get("/jobs", headers=_bearer(trusted)).status_code == 200
    with Session(engine) as db:
        assert db.get(AppUser, stranger) is None  # can try again on a later day


def test_me_reports_tier_spend_and_counts(engine: Engine, user_id: uuid.UUID) -> None:
    _seed_everything(engine, user_id)
    api = make_client(engine, user_id)

    body = api.get("/me").json()

    assert body["user_id"] == str(user_id)
    assert body["tier"] == "new"
    assert body["daily_cap_usd"] == 0.10
    assert body["spent_today_usd"] == 0.01
    assert (body["documents"], body["jobs"]) == (1, 1)
    assert body["max_documents"] == 20


def test_me_for_a_trusted_user(engine: Engine, user_id: uuid.UUID) -> None:
    api = make_client(engine, user_id, trusted_user_ids=[user_id])

    body = api.get("/me").json()

    assert body["tier"] == "trusted"
    assert body["daily_cap_usd"] == 0.25


def test_delete_account_removes_every_row(engine: Engine, user_id: uuid.UUID) -> None:
    other = uuid.uuid4()
    _seed_everything(engine, user_id)
    _seed_everything(engine, other)
    admin = FakeAdmin()
    api = make_client(engine, user_id, auth_admin=admin, env="production")

    assert api.delete("/me").status_code == 204

    assert admin.deleted == [user_id]
    assert set(_rows_left(engine, user_id).values()) == {0}
    assert set(_rows_left(engine, other).values()) == {1}
    with Session(engine) as db:
        # Cost history stays, without the user id; cascaded tables are empty for the user.
        assert db.scalar(select(func.count()).where(LlmCall.route == "seed")) >= 1
        assert db.scalar(select(func.count()).select_from(Requirement)) >= 1  # other's job


def test_failed_auth_deletion_keeps_all_data(engine: Engine, user_id: uuid.UUID) -> None:
    _seed_everything(engine, user_id)
    api = make_client(engine, user_id, auth_admin=FakeAdmin(fail=True), env="production")

    assert api.delete("/me").status_code == 502

    assert all(count >= 1 for count in _rows_left(engine, user_id).values())


def test_delete_without_secret_key_is_503_outside_local(engine: Engine, user_id) -> None:
    _seed_everything(engine, user_id)

    assert make_client(engine, user_id, env="production").delete("/me").status_code == 503
    assert _rows_left(engine, user_id)["jobs"] == 1
    # Locally (no Supabase project), only the app data goes.
    assert make_client(engine, user_id, env="local").delete("/me").status_code == 204
    assert _rows_left(engine, user_id)["jobs"] == 0
