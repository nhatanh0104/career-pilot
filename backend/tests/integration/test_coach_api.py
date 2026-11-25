"""`POST /interviews/{id}/turns/{turn_id}/evaluate`: the coach's tool loop against the test
database, on scripted Converse turns."""

import uuid

import pytest
from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session

from app.llm.prompts import evaluate_answer
from app.models import Chunk, FitAnalysis, InterviewTurn, LlmCall, Requirement, RequirementMatch
from tests.integration.helpers import make_client
from tests.integration.test_interview_api import _api, _job, _profile, _start
from tests.llm_fakes import (
    FakeConverseClient,
    client_error,
    coach_conversation,
    coach_result,
    interview_questions,
    tool_result_texts,
    tool_results,
    tool_turn,
)

pytestmark = pytest.mark.integration

ANSWER = "At Acme we built an Airflow pipeline. It went well."
LOOKUPS = tool_turn(
    ("search_experience", {"query": "Airflow pipeline"}),
    ("get_requirement", {"requirement": "R1"}),
    ("get_weakness_history", {"limit": 5}),
)


@pytest.fixture(autouse=True)
def empty_llm_calls(engine: Engine) -> None:
    with Session(engine) as session:
        session.execute(delete(LlmCall))
        session.commit()


def _interview(engine: Engine, db: Session, user_id: uuid.UUID, *coach_turns, **settings):
    """A started interview with its first turn answered; returns (api, fake client, interview,
    evaluate url of the first turn)."""
    _profile(engine, user_id)
    job_id = _job(db, user_id)
    api, client = _api(engine, user_id, interview_questions(), *coach_turns, **settings)
    interview = _start(api, job_id).json()
    turn = interview["turns"][0]
    url = f"/interviews/{interview['id']}/turns/{turn['id']}"
    assert api.patch(url, json={"answer": ANSWER}).status_code == 200
    return api, client, interview, f"{url}/evaluate"


def _coach_requests(client: FakeConverseClient) -> list[dict]:
    # The first request wrote the questions.
    return client.requests[1:]


def _stored(db: Session, turn_id: int) -> InterviewTurn:
    db.expire_all()
    return db.get(InterviewTurn, turn_id)


def test_answer_is_evaluated_with_tools_and_stored(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    api, client, interview, url = _interview(
        engine,
        db,
        user_id,
        LOOKUPS,
        coach_result(lambda r: {**r, "evidence_chunk_ids": [*r["evidence_chunk_ids"], "C999999"]}),
    )

    response = api.post(url)

    assert response.status_code == 200
    turn = response.json()
    evaluation = turn["evaluation"]
    assert evaluation["scores"] == {"structure": 3, "relevance": 4, "specificity": 2, "evidence": 4}
    assert evaluation["overall"] == 3.3
    assert evaluation["weakness_tags"] == ["no_metrics", "vague_role"]
    assert evaluation["prompt_version"] == evaluate_answer.VERSION
    assert evaluation["flags"] == ["invalid_citation:C999999"]
    [cited] = evaluation["evidence"]
    assert [s["tool"] for s in evaluation["steps"]] == [
        "search_experience",
        "get_requirement",
        "get_weakness_history",
    ]
    assert [s["detail"] for s in evaluation["steps"]] == [
        "Airflow pipeline",
        "R1",
        "last 5 answers",
    ]

    first, second = _coach_requests(client)
    assert first["toolConfig"]["toolChoice"] == {"auto": {}}
    user = first["messages"][0]["content"][0]["text"]
    assert ANSWER in user and "<candidate_answer>" in user
    search, requirement, history = tool_result_texts(second)
    assert f"[C{cited['chunk_id']}]" in search
    assert requirement.startswith(
        "<requirement>\n"
        f"R1 [must] (experience_years) {interview['turns'][0]['requirement']['text']}"
    )
    assert "No fit analysis" in requirement
    assert history == "No earlier evaluated answers."

    stored = _stored(db, interview["turns"][0]["id"])
    assert stored.evaluation_chunk_ids == [cited["chunk_id"]]
    assert [s["tool"] for s in stored.coach_steps] == [
        "search_experience",
        "get_requirement",
        "get_weakness_history",
        "submit_result",
    ]
    assert stored.coach_steps[0]["chunk_ids"]
    assert stored.evaluation_cost_usd > 0
    calls = db.scalars(select(LlmCall).where(LlmCall.route == "evaluate_answer")).all()
    assert len(calls) == 2 and {c.status for c in calls} == {"ok"}

    detail = api.get(f"/interviews/{interview['id']}").json()
    assert (detail["evaluated_count"], detail["average_score"]) == (1, 3.3)
    [summary] = api.get(f"/jobs/{interview['job_id']}/interviews").json()
    assert (summary["evaluated_count"], summary["average_score"]) == (1, 3.3)


def test_requirement_tool_reads_the_latest_fit_analysis(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    api, client, interview, url = _interview(
        engine, db, user_id, tool_turn(("get_requirement", {"requirement": "r1"})), coach_result()
    )
    req_id = interview["turns"][0]["requirement"]["id"]
    chunk_id = db.scalar(select(Chunk.id).where(Chunk.user_id == user_id).limit(1))
    reqs = db.scalars(select(Requirement).where(Requirement.job_id == interview["job_id"])).all()
    db.add(
        FitAnalysis(
            job_id=interview["job_id"],
            user_id=user_id,
            overall_score=50,
            model="m",
            prompt_version="v",
            matches=[
                RequirementMatch(
                    requirement_id=r.id,
                    level="partial" if r.id == req_id else "none",
                    rationale="Python shown, SQL not.",
                    evidence_chunk_ids=[chunk_id] if r.id == req_id else [],
                )
                for r in reqs
            ],
        )
    )
    db.commit()

    turn = api.post(url).json()

    [text] = tool_result_texts(_coach_requests(client)[1])
    assert "Latest fit analysis: partial. Python shown, SQL not." in text
    assert f"[C{chunk_id}]" in text
    # A chunk the requirement tool returned may be cited.
    assert [e["chunk_id"] for e in turn["evaluation"]["evidence"]] == [chunk_id]


def test_weakness_history_sees_only_this_users_other_answers(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    history = tool_turn(("get_weakness_history", {"limit": 10}))
    api, client, interview, url = _interview(
        engine, db, user_id, coach_result(), history, coach_result()
    )
    assert api.post(url).status_code == 200
    # Another user with an evaluated "rambling" answer.
    other_id = uuid.uuid4()
    other, _, _, other_url = _interview(
        engine, db, other_id, coach_result(lambda r: {**r, "weakness_tags": ["rambling"]})
    )
    assert other.post(other_url).status_code == 200

    second = interview["turns"][1]
    second_url = f"/interviews/{interview['id']}/turns/{second['id']}"
    assert api.patch(second_url, json={"answer": "Another answer."}).status_code == 200
    assert api.post(f"{second_url}/evaluate").status_code == 200

    [text] = tool_result_texts(client.requests[-1])
    assert text.startswith("The 1 most recent earlier evaluated answers")
    assert "no_metrics, vague_role" in text
    assert "Tag counts: no_metrics: 1, vague_role: 1" in text
    assert "rambling" not in text


def test_tool_errors_go_back_to_the_model(engine: Engine, db: Session, user_id: uuid.UUID) -> None:
    api, client, _, url = _interview(
        engine,
        db,
        user_id,
        tool_turn(("get_requirement", {"requirement": "R99"}), ("search_experience", {"q": "x"})),
        coach_result(),
    )

    assert api.post(url).status_code == 200

    unknown, invalid = tool_results(client.requests[-1])
    assert unknown["status"] == invalid["status"] == "error"
    assert "Unknown requirement 'R99': this job has R1-R8." in unknown["content"][0]["text"]
    assert "Invalid arguments" in invalid["content"][0]["text"]


def test_loop_exhausted_is_502_and_stores_nothing(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    search = tool_turn(("search_experience", {"query": "Airflow"}))
    api, client, interview, url = _interview(engine, db, user_id, *[search] * 6)

    response = api.post(url)

    assert response.status_code == 502
    coach = _coach_requests(client)
    assert len(coach) == 6
    assert coach[-1]["toolConfig"]["toolChoice"] == {"tool": {"name": "submit_result"}}
    stored = _stored(db, interview["turns"][0]["id"])
    assert stored.evaluated_at is None and stored.scores is None
    statuses = db.scalars(select(LlmCall.status).where(LlmCall.route == "evaluate_answer")).all()
    assert len(statuses) == 6 and "loop_exhausted" in statuses


def test_llm_failure_stores_nothing(engine: Engine, db: Session, user_id: uuid.UUID) -> None:
    api, _, interview, url = _interview(
        engine, db, user_id, client_error("AccessDeniedException", 403)
    )

    assert api.post(url).status_code == 503
    assert _stored(db, interview["turns"][0]["id"]).evaluated_at is None


def test_unanswered_is_409_without_an_llm_call(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    api, client, interview, _ = _interview(engine, db, user_id)
    second = interview["turns"][1]

    response = api.post(f"/interviews/{interview['id']}/turns/{second['id']}/evaluate")

    assert response.status_code == 409
    assert len(client.requests) == 1


def test_other_users_turn_is_not_found(engine: Engine, db: Session, user_id: uuid.UUID) -> None:
    _, _, _, url = _interview(engine, db, user_id)
    other, client = _api(engine, uuid.uuid4())

    assert other.post(url).status_code == 404
    assert client.requests == []


def test_no_llm_configured_is_503(engine: Engine, db: Session, user_id: uuid.UUID) -> None:
    _, _, interview, url = _interview(engine, db, user_id)

    assert make_client(engine, user_id).post(url).status_code == 503
    assert _stored(db, interview["turns"][0]["id"]).evaluated_at is None


def test_model_coach_is_used(engine: Engine, db: Session, user_id: uuid.UUID) -> None:
    api, client, _, url = _interview(
        engine,
        db,
        user_id,
        coach_result(),
        model_interview="us.amazon.nova-lite-v1:0",
        model_coach="global.amazon.nova-2-lite-v1:0",
    )

    turn = api.post(url).json()

    assert client.requests[-1]["modelId"] == "global.amazon.nova-2-lite-v1:0"
    assert turn["evaluation"]["model"] == "global.amazon.nova-2-lite-v1:0"


def test_changing_the_answer_clears_the_evaluation(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    api, _, interview, url = _interview(engine, db, user_id, coach_result(), coach_result())
    answer_url = url.removesuffix("/evaluate")
    assert api.post(url).status_code == 200

    same = api.patch(answer_url, json={"answer": f"  {ANSWER} "}).json()
    assert same["evaluation"] is not None

    changed = api.patch(answer_url, json={"answer": "A different answer."}).json()
    assert changed["evaluation"] is None
    stored = _stored(db, interview["turns"][0]["id"])
    assert stored.weakness_tags is None and stored.coach_steps is None
    assert stored.overall_score is None

    again = api.post(url).json()
    assert again["evaluation"]["overall"] == 3.3


def test_removed_evaluation_source_is_flagged(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    api, _, interview, url = _interview(engine, db, user_id, LOOKUPS, coach_result())
    [cited] = api.post(url).json()["evaluation"]["evidence"]

    assert api.delete(f"/documents/{cited['document_id']}").status_code == 204
    turn = api.get(f"/interviews/{interview['id']}").json()["turns"][0]

    assert turn["evaluation"]["evidence"] == []
    assert "source_removed" in turn["evaluation"]["flags"]
    assert turn["evaluation"]["overall"] == 3.3


def test_recorded_kimi_conversation_replays(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    # evals/coach.py --record, Kimi K2.5 on the made-up Kubernetes claim (answer w3): two
    # searches and get_requirement in parallel, then the weakness history, then the result.
    api, client, _, url = _interview(
        engine,
        db,
        user_id,
        *coach_conversation("kimi-k2.5__coach__w3"),
        model_coach="moonshotai.kimi-k2.5",
    )

    response = api.post(url)

    assert response.status_code == 200
    evaluation = response.json()["evaluation"]
    assert [s["tool"] for s in evaluation["steps"]] == [
        "search_experience",
        "search_experience",
        "get_requirement",
        "get_weakness_history",
    ]
    assert "unsupported_claim" in evaluation["weakness_tags"]
    assert evaluation["scores"]["evidence"] == 1
    assert evaluation["flags"] == []
    _, second, third = _coach_requests(client)
    assert len(tool_results(second)) == 3 and len(tool_results(third)) == 1
    assert all(r["status"] == "success" for r in tool_results(second))
