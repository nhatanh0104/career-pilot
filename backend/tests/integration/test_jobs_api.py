import uuid
from datetime import UTC, datetime, timedelta

import pytest
from botocore.exceptions import NoCredentialsError
from fastapi.testclient import TestClient
from sqlalchemy import Engine, delete, func, select
from sqlalchemy.orm import Session, sessionmaker

from app.models import FitAnalysis, Job, LlmCall, Requirement
from tests.integration.helpers import make_client
from tests.llm_fakes import (
    FakeConverseClient,
    client_error,
    extraction_response,
    invalid_extraction,
    make_llm,
    with_stop_reason,
)

pytestmark = pytest.mark.integration

JOB = {
    "company": "Cartwheel Retail",
    "title": "Machine Learning Engineer (Junior)",
    "jd_text": "We need Python and SQL. Bonus: PyTorch.",
    "url": "https://example.com/jobs/1",
}


@pytest.fixture(autouse=True)
def empty_llm_calls(engine: Engine) -> None:
    with Session(engine) as session:
        session.execute(delete(LlmCall))
        session.commit()


def _api(engine: Engine, user_id: uuid.UUID, *responses, **settings) -> TestClient:
    llm, _ = make_llm(
        FakeConverseClient(*responses), sessionmaker(engine, expire_on_commit=False), **settings
    )
    return make_client(engine, user_id, llm=llm, **settings)


def _add_analysis(
    db: Session, job_id: int, user_id: uuid.UUID, score: int, minutes_ago: int, **fields
) -> int:
    analysis = FitAnalysis(
        job_id=job_id,
        user_id=user_id,
        overall_score=score,
        model="test-model",
        prompt_version="test.v1",
        created_at=datetime.now(UTC) - timedelta(minutes=minutes_ago),
        **fields,
    )
    db.add(analysis)
    db.commit()
    return analysis.id


def _job_count(db: Session, user_id: uuid.UUID) -> int:
    return db.scalar(select(func.count()).select_from(Job).where(Job.user_id == user_id))


def test_create_job_stores_extracted_requirements(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    api = _api(engine, user_id, extraction_response("jd01"))

    response = api.post("/jobs", json=JOB)

    assert response.status_code == 201
    body = response.json()
    assert body["company"] == JOB["company"]
    assert body["status"] == "saved"
    assert body["url"] == JOB["url"]
    reqs = body["requirements"]
    assert len(reqs) == 8
    assert [r["ordinal"] for r in reqs] == list(range(8))
    assert reqs[0]["priority"] == "must"
    stored = db.scalars(
        select(Requirement).where(Requirement.job_id == body["id"]).order_by(Requirement.ordinal)
    ).all()
    assert [r.text for r in stored] == [r["text"] for r in reqs]
    call = db.scalars(select(LlmCall).where(LlmCall.user_id == user_id)).one()
    assert call.route == "extract_requirements"
    assert call.status == "ok"


def test_get_job_and_list(engine: Engine, user_id: uuid.UUID) -> None:
    api = _api(engine, user_id, extraction_response("jd01"), extraction_response("jd05"))
    first = api.post("/jobs", json=JOB).json()
    second = api.post("/jobs", json={**JOB, "title": "Senior iOS Engineer"}).json()

    detail = api.get(f"/jobs/{first['id']}")
    listing = api.get("/jobs")

    assert detail.status_code == 200
    assert detail.json() == first
    assert [j["id"] for j in listing.json()] == [second["id"], first["id"]]
    assert listing.json()[1]["requirement_count"] == 8
    assert detail.json()["updated_at"] == first["updated_at"]


def test_list_without_analyses(engine: Engine, user_id: uuid.UUID) -> None:
    api = _api(engine, user_id, extraction_response("jd01"))
    job = api.post("/jobs", json=JOB).json()

    [row] = api.get("/jobs").json()

    assert row["analysis_count"] == 0
    assert row["latest_analysis"] is None
    assert row["updated_at"] == job["updated_at"]


def test_list_shows_each_jobs_latest_analysis(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    api = _api(engine, user_id, extraction_response("jd01"), extraction_response("jd05"))
    first = api.post("/jobs", json=JOB).json()["id"]
    second = api.post("/jobs", json={**JOB, "title": "Senior iOS Engineer"}).json()["id"]
    _add_analysis(db, first, user_id, 40, minutes_ago=30)
    newest = _add_analysis(db, first, user_id, 75, minutes_ago=5, degraded=True)
    only = _add_analysis(db, second, user_id, 20, minutes_ago=60)

    rows = {row["id"]: row for row in api.get("/jobs").json()}

    assert rows[first]["analysis_count"] == 2
    latest = rows[first]["latest_analysis"]
    assert (latest["id"], latest["overall_score"], latest["degraded"]) == (newest, 75, True)
    assert rows[second]["analysis_count"] == 1
    assert rows[second]["latest_analysis"]["id"] == only


def test_other_users_analyses_are_ignored(engine: Engine, db: Session, user_id: uuid.UUID) -> None:
    api = _api(engine, user_id, extraction_response("jd01"))
    job_id = api.post("/jobs", json=JOB).json()["id"]
    # Can't happen through the API (analyses copy the job's user_id); the list filters anyway.
    _add_analysis(db, job_id, uuid.uuid4(), 99, minutes_ago=1)

    [row] = api.get("/jobs").json()

    assert row["analysis_count"] == 0
    assert row["latest_analysis"] is None


def test_other_users_job_is_not_found(engine: Engine, user_id: uuid.UUID) -> None:
    job = _api(engine, user_id, extraction_response()).post("/jobs", json=JOB).json()
    other = make_client(engine, uuid.uuid4())

    assert other.get(f"/jobs/{job['id']}").status_code == 404
    assert other.get("/jobs").json() == []


def test_no_llm_configured_is_503(engine: Engine, db: Session, user_id: uuid.UUID) -> None:
    api = make_client(engine, user_id)

    response = api.post("/jobs", json=JOB)

    assert response.status_code == 503
    assert _job_count(db, user_id) == 0


@pytest.mark.parametrize(
    ("responses", "status"),
    [
        ((invalid_extraction(), invalid_extraction()), 502),
        ((with_stop_reason(extraction_response(), "max_tokens"),), 502),
        ((client_error("ValidationException", 400),), 502),
        ((client_error("AccessDeniedException", 403),), 503),
        ((NoCredentialsError(),), 503),
        ((with_stop_reason(extraction_response(), "guardrail_intervened"),), 422),
        ((client_error("ThrottlingException", 429),) * 4, 503),
    ],
    ids=[
        "schema",
        "truncated",
        "rejected",
        "access-denied",
        "no-credentials",
        "refusal",
        "throttled",
    ],
)
def test_llm_failures_store_nothing(
    engine: Engine, db: Session, user_id: uuid.UUID, responses, status: int
) -> None:
    api = _api(engine, user_id, *responses)

    response = api.post("/jobs", json=JOB)

    assert response.status_code == status
    # User-facing message only: no AWS codes or validation details.
    assert "Exception" not in response.json()["detail"]
    assert _job_count(db, user_id) == 0


def test_cost_cap_is_429(engine: Engine, db: Session, user_id: uuid.UUID) -> None:
    api = _api(engine, user_id, extraction_response(), daily_cost_cap_usd=0)

    response = api.post("/jobs", json=JOB)

    assert response.status_code == 429
    assert _job_count(db, user_id) == 0


@pytest.mark.parametrize("jd_text", ["", "   ", "x" * 101])
def test_jd_length_is_validated(engine: Engine, user_id: uuid.UUID, jd_text: str) -> None:
    api = _api(engine, user_id, max_jd_chars=100)

    assert api.post("/jobs", json={**JOB, "jd_text": jd_text}).status_code == 422


def test_delete_job_removes_it_and_its_requirements(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    api = _api(engine, user_id, extraction_response("jd01"))
    job_id = api.post("/jobs", json=JOB).json()["id"]

    response = api.delete(f"/jobs/{job_id}")

    assert response.status_code == 204
    assert _job_count(db, user_id) == 0
    assert (
        db.scalar(select(func.count()).select_from(Requirement).where(Requirement.job_id == job_id))
        == 0
    )
    assert api.get(f"/jobs/{job_id}").status_code == 404
    assert api.delete(f"/jobs/{job_id}").status_code == 404


def test_other_users_job_cannot_be_deleted(engine: Engine, db: Session, user_id: uuid.UUID) -> None:
    api = _api(engine, user_id, extraction_response("jd01"))
    job_id = api.post("/jobs", json=JOB).json()["id"]
    other = make_client(engine, uuid.uuid4())

    assert other.delete(f"/jobs/{job_id}").status_code == 404
    assert _job_count(db, user_id) == 1


def test_update_job_status(engine: Engine, db: Session, user_id: uuid.UUID) -> None:
    api = _api(engine, user_id, extraction_response("jd01"))
    job_id = api.post("/jobs", json=JOB).json()["id"]
    created = db.get(Job, job_id)
    assert created is not None
    updated_at = created.updated_at

    response = api.patch(f"/jobs/{job_id}", json={"status": "applied"})

    assert response.status_code == 200
    assert response.json()["status"] == "applied"
    assert response.json()["requirement_count"] == 8
    assert api.get(f"/jobs/{job_id}").json()["status"] == "applied"
    db.expire_all()
    assert db.get(Job, job_id).updated_at > updated_at


def test_update_returns_a_tracker_row(engine: Engine, db: Session, user_id: uuid.UUID) -> None:
    api = _api(engine, user_id, extraction_response("jd01"))
    job_id = api.post("/jobs", json=JOB).json()["id"]
    analysis_id = _add_analysis(db, job_id, user_id, 60, minutes_ago=1)

    response = api.patch(f"/jobs/{job_id}", json={"status": "interviewing"})

    [row] = api.get("/jobs").json()
    assert response.json() == row
    assert row["latest_analysis"]["id"] == analysis_id


def test_same_status_keeps_updated_at(engine: Engine, user_id: uuid.UUID) -> None:
    api = _api(engine, user_id, extraction_response("jd01"))
    job = api.post("/jobs", json=JOB).json()

    response = api.patch(f"/jobs/{job['id']}", json={"status": "saved"})

    assert response.status_code == 200
    assert response.json()["updated_at"] == job["updated_at"]


@pytest.mark.parametrize(
    "body",
    [{"status": "hired"}, {}, {"status": "applied", "title": "Renamed"}],
    ids=["unknown-status", "empty", "extra-field"],
)
def test_update_job_validates_the_body(engine: Engine, user_id: uuid.UUID, body: dict) -> None:
    api = _api(engine, user_id, extraction_response("jd01"))
    job_id = api.post("/jobs", json=JOB).json()["id"]

    assert api.patch(f"/jobs/{job_id}", json=body).status_code == 422
    assert api.get(f"/jobs/{job_id}").json()["status"] == "saved"


def test_other_users_job_cannot_be_updated(engine: Engine, user_id: uuid.UUID) -> None:
    api = _api(engine, user_id, extraction_response("jd01"))
    job_id = api.post("/jobs", json=JOB).json()["id"]
    other = make_client(engine, uuid.uuid4())

    assert other.patch(f"/jobs/{job_id}", json={"status": "offer"}).status_code == 404
    assert api.get(f"/jobs/{job_id}").json()["status"] == "saved"


def test_job_count_is_capped_per_user(engine: Engine, db: Session, user_id: uuid.UUID) -> None:
    api = _api(engine, user_id, extraction_response(), max_jobs_per_user=1)
    assert api.post("/jobs", json=JOB).status_code == 201

    blocked = api.post("/jobs", json=JOB)

    assert blocked.status_code == 409
    assert "up to 1 jobs" in blocked.json()["detail"]
    assert _job_count(db, user_id) == 1
