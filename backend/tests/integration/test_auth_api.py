import uuid

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.models import Job
from tests.auth_fakes import make_token, make_verifier
from tests.integration.helpers import make_client

pytestmark = pytest.mark.integration


def _add_job(engine: Engine, user_id: uuid.UUID) -> int:
    with Session(engine) as session:
        job = Job(user_id=user_id, company="Acme", title="Engineer", jd_text="Python.")
        session.add(job)
        session.commit()
        return job.id


@pytest.fixture
def api(engine: Engine):
    return make_client(engine, uuid.uuid4(), verifier=make_verifier(), env="production")


def test_requests_without_a_token_are_401(api) -> None:
    response = api.get("/jobs")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json()["detail"] == "Sign in to continue."


def test_invalid_token_is_401(api) -> None:
    expired = make_token(uuid.uuid4(), exp=1)

    assert api.get("/jobs", headers={"Authorization": f"Bearer {expired}"}).status_code == 401
    assert api.get("/jobs", headers={"Authorization": "Bearer junk"}).status_code == 401


def test_token_scopes_requests_to_its_user(engine: Engine, api) -> None:
    alice, bob = uuid.uuid4(), uuid.uuid4()
    job_id = _add_job(engine, alice)
    as_alice = {"Authorization": f"Bearer {make_token(alice)}"}
    as_bob = {"Authorization": f"Bearer {make_token(bob)}"}

    assert [j["id"] for j in api.get("/jobs", headers=as_alice).json()] == [job_id]
    assert api.get(f"/jobs/{job_id}", headers=as_alice).status_code == 200
    assert api.get("/jobs", headers=as_bob).json() == []
    assert api.get(f"/jobs/{job_id}", headers=as_bob).status_code == 404


def test_health_needs_no_token(api) -> None:
    assert api.get("/health").status_code == 200
