import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session, sessionmaker

from app.llm import (
    CostCapExceeded,
    LLMSchemaError,
    Prompt,
    PublicCostCapExceeded,
    UserCostCapExceeded,
)
from app.llm.usage import CapPolicy, check_cost_cap, public_spent_today, spent_today, user_tier
from app.models import AppUser, LlmCall
from app.schemas.jobs import RequirementExtraction
from tests.llm_fakes import (
    TEST_MODEL,
    FakeConverseClient,
    client_error,
    extraction_response,
    invalid_extraction,
    make_llm,
)

pytestmark = pytest.mark.integration

SECRET_JD = "Confidential: Project Nightjar needs Rust."
PROMPT = Prompt(version="usage-test.v1", system="Extract.", user=SECRET_JD)


@pytest.fixture
def make_session(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(engine, expire_on_commit=False)


@pytest.fixture(autouse=True)
def empty_llm_calls(engine: Engine) -> None:
    # The cost cap sums every row of the day, so each test starts from an empty table.
    with Session(engine) as session:
        session.execute(delete(LlmCall))
        session.commit()


def _rows(db: Session, user_id: uuid.UUID) -> list[LlmCall]:
    return list(db.scalars(select(LlmCall).where(LlmCall.user_id == user_id).order_by(LlmCall.id)))


def test_one_row_per_attempt(db: Session, make_session, user_id: uuid.UUID) -> None:
    fake = FakeConverseClient(
        client_error("ThrottlingException", 429), invalid_extraction(), extraction_response()
    )
    llm, _ = make_llm(fake, make_session)

    parsed = llm.parse(RequirementExtraction, route="usage_test", prompt=PROMPT, user_id=user_id)

    rows = _rows(db, user_id)
    assert [r.status for r in rows] == ["unavailable", "schema_error", "ok"]
    assert all(r.model == TEST_MODEL and r.prompt_version == "usage-test.v1" for r in rows)
    assert rows[0].input_tokens == 0 and rows[0].cost_usd == 0
    assert rows[2].input_tokens > 0 and rows[2].cost_usd > 0
    assert sum(r.cost_usd for r in rows) == parsed.cost_usd


def test_failed_calls_are_logged_without_prompt_text(
    db: Session, make_session, user_id: uuid.UUID
) -> None:
    fake = FakeConverseClient(invalid_extraction(), invalid_extraction())
    llm, _ = make_llm(fake, make_session)

    with pytest.raises(LLMSchemaError):
        llm.parse(RequirementExtraction, route="usage_test", prompt=PROMPT, user_id=user_id)

    rows = _rows(db, user_id)
    assert [r.status for r in rows] == ["schema_error", "schema_error"]
    for row in rows:
        assert "Nightjar" not in " ".join(str(v) for v in row.__dict__.values())
        assert "required" not in (row.error or "")  # the invalid value itself isn't stored


def test_rows_survive_a_rolled_back_request(engine: Engine, make_session, user_id) -> None:
    llm, _ = make_llm(FakeConverseClient(extraction_response()), make_session)

    with Session(engine) as request_session:
        llm.parse(RequirementExtraction, route="usage_test", prompt=PROMPT, user_id=user_id)
        request_session.rollback()

    with Session(engine) as db:
        assert len(_rows(db, user_id)) == 1


def test_cost_cap_counts_only_today(db: Session, make_session) -> None:
    now = datetime.now(UTC)
    db.add_all(
        [
            _row(Decimal("4.0"), now - timedelta(days=1)),
            _row(Decimal("0.75"), now),
        ]
    )
    db.commit()

    assert spent_today(db) == Decimal("0.75")
    check_cost_cap(make_session, cap_usd=1.0)
    with pytest.raises(CostCapExceeded):
        check_cost_cap(make_session, cap_usd=0.75)


def test_per_user_cap_counts_only_that_user(db: Session, make_session, user_id) -> None:
    other = uuid.uuid4()
    now = datetime.now(UTC)
    db.add_all([_row(Decimal("0.20"), now, user_id), _row(Decimal("0.30"), now, other)])
    db.commit()

    assert spent_today(db, user_id=user_id) == Decimal("0.20")
    check_cost_cap(make_session, cap_usd=5.0, user_id=user_id, user_cap_usd=0.25)
    with pytest.raises(UserCostCapExceeded):
        check_cost_cap(make_session, cap_usd=5.0, user_id=other, user_cap_usd=0.25)
    # Calls without a user (evals, scripts) only count against the global cap.
    check_cost_cap(make_session, cap_usd=5.0, user_id=None, user_cap_usd=0.0)


def test_per_user_cap_blocks_the_call(db: Session, make_session, user_id) -> None:
    db.add(_row(Decimal("0.30"), datetime.now(UTC), user_id))
    db.commit()
    fake = FakeConverseClient(extraction_response())
    llm, _ = make_llm(fake, make_session, user_daily_cost_cap_usd=0.25)

    with pytest.raises(UserCostCapExceeded):
        llm.parse(RequirementExtraction, route="usage_test", prompt=PROMPT, user_id=user_id)
    assert fake.requests == []


def test_cost_cap_blocks_the_call(make_session) -> None:
    fake = FakeConverseClient(extraction_response())
    llm, _ = make_llm(fake, make_session, daily_cost_cap_usd=0)

    with pytest.raises(CostCapExceeded):
        llm.parse(RequirementExtraction, route="usage_test", prompt=PROMPT, user_id=None)

    assert fake.requests == []


def _row(cost: Decimal, created_at: datetime, user_id: uuid.UUID | None = None) -> LlmCall:
    return LlmCall(
        user_id=user_id,
        route="seed",
        model=TEST_MODEL,
        cost_usd=cost,
        latency_ms=1,
        status="ok",
        prompt_version="seed",
        created_at=created_at,
    )


def _register(db: Session, user_id: uuid.UUID, age: timedelta) -> None:
    db.add(AppUser(user_id=user_id, created_at=datetime.now(UTC) - age))
    db.commit()


POLICY = CapPolicy(user_cap_usd=0.25, new_user_cap_usd=0.10, new_user_days=7)


def test_new_accounts_get_the_lower_cap(db: Session, make_session) -> None:
    new, old, unregistered = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    _register(db, new, timedelta(days=1))
    _register(db, old, timedelta(days=8))
    now = datetime.now(UTC)
    db.add_all([_row(Decimal("0.15"), now, user) for user in (new, old, unregistered)])
    db.commit()

    assert user_tier(db, new, POLICY) == "new"
    assert user_tier(db, old, POLICY) == "regular"
    # No row: registered outside the API (scripts, tests), never treated as new.
    assert user_tier(db, unregistered, POLICY) == "regular"
    with pytest.raises(UserCostCapExceeded):
        check_cost_cap(make_session, cap_usd=5.0, user_id=new, policy=POLICY)
    check_cost_cap(make_session, cap_usd=5.0, user_id=old, policy=POLICY)
    check_cost_cap(make_session, cap_usd=5.0, user_id=unregistered, policy=POLICY)


def test_trusted_users_skip_the_new_tier_but_keep_their_cap(db: Session, make_session) -> None:
    trusted = uuid.uuid4()
    _register(db, trusted, timedelta(hours=1))
    policy = CapPolicy(user_cap_usd=0.25, new_user_cap_usd=0.10, trusted=frozenset({trusted}))
    db.add(_row(Decimal("0.15"), datetime.now(UTC), trusted))
    db.commit()

    assert user_tier(db, trusted, policy) == "trusted"
    check_cost_cap(make_session, cap_usd=5.0, user_id=trusted, policy=policy)
    db.add(_row(Decimal("0.10"), datetime.now(UTC), trusted))
    db.commit()
    with pytest.raises(UserCostCapExceeded):
        check_cost_cap(make_session, cap_usd=5.0, user_id=trusted, policy=policy)


def test_public_pool_excludes_trusted_and_userless_spend(db: Session, make_session) -> None:
    trusted, stranger, other = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    policy = CapPolicy(public_cap_usd=1.0, trusted=frozenset({trusted}))
    now = datetime.now(UTC)
    db.add_all(
        [
            _row(Decimal("2.0"), now, trusted),
            _row(Decimal("2.0"), now),  # evals / scripts
            _row(Decimal("0.6"), now, stranger),
        ]
    )
    db.commit()

    assert public_spent_today(db, policy.trusted) == Decimal("0.6")
    check_cost_cap(make_session, cap_usd=10.0, user_id=other, policy=policy)
    db.add(_row(Decimal("0.4"), now, stranger))
    db.commit()
    with pytest.raises(PublicCostCapExceeded):
        check_cost_cap(make_session, cap_usd=10.0, user_id=other, policy=policy)
    # The pool never blocks trusted users or calls without a user.
    check_cost_cap(make_session, cap_usd=10.0, user_id=trusted, policy=policy)
    check_cost_cap(make_session, cap_usd=10.0, user_id=None, policy=policy)
