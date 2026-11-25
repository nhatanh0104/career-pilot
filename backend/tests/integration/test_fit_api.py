import uuid

import pytest
from sqlalchemy import Engine, delete, func, select
from sqlalchemy.orm import Session, sessionmaker

from app.llm.prompts import match_requirements as prompt
from app.models import Chunk, FitAnalysis, Job, LlmCall, Requirement, RequirementMatch
from app.pipelines.fit_analysis import analyze_job
from app.retrieval.search import search_many
from tests.integration.helpers import NOTES, RESUME, FakeEmbedder, make_client, upload
from tests.llm_fakes import (
    FakeConverseClient,
    client_error,
    make_llm,
    match_response,
    remap_citations,
    shown_chunk_ids,
    split_tool_calls,
    with_tool_input,
)

pytestmark = pytest.mark.integration

# Eight requirements, like the recorded jd01 match response. The last two are gaps for the
# résumé fixture.
REQUIREMENTS = [
    ("5+ years of backend development in Python", "must", "experience_years"),
    ("Production experience with Kubernetes", "must", "infra"),
    ("PostgreSQL performance tuning and full-text search", "must", "data"),
    ("Event streaming with Kafka", "must", "data"),
    ("Mentoring other engineers", "must", "soft"),
    ("Infrastructure as code with Terraform", "nice", "infra"),
    ("iOS development in Swift", "nice", "language"),
    ("Training deep learning models in PyTorch", "nice", "ml"),
]


@pytest.fixture(autouse=True)
def empty_llm_calls(engine: Engine) -> None:
    with Session(engine) as session:
        session.execute(delete(LlmCall))
        session.commit()


def _api(engine: Engine, user_id: uuid.UUID, *responses, embedder=None, **settings):
    client = FakeConverseClient(*responses)
    llm, _ = make_llm(client, sessionmaker(engine, expire_on_commit=False), **settings)
    api = make_client(engine, user_id, embedder=embedder or FakeEmbedder(), llm=llm, **settings)
    return api, client


def _profile(engine: Engine, user_id: uuid.UUID) -> None:
    uploader = make_client(engine, user_id, embedder=FakeEmbedder())
    assert upload(uploader, "resume.md", RESUME).status_code == 201
    assert upload(uploader, "notes.md", NOTES, kind="notes").status_code == 201


def _job(db: Session, user_id: uuid.UUID) -> int:
    job = Job(
        user_id=user_id,
        company="Harborline",
        title="Senior Backend Engineer",
        jd_text="(test)",
        requirements=[
            Requirement(text=text, priority=priority, category=category, ordinal=i)
            for i, (text, priority, category) in enumerate(REQUIREMENTS)
        ],
    )
    db.add(job)
    db.commit()
    return job.id


def _user_chunk_ids(db: Session, user_id: uuid.UUID) -> set[int]:
    return set(db.scalars(select(Chunk.id).where(Chunk.user_id == user_id)))


def _analysis_count(db: Session, job_id: int) -> int:
    return db.scalar(
        select(func.count()).select_from(FitAnalysis).where(FitAnalysis.job_id == job_id)
    )


def _answer(*matches: tuple[str, str, list[str]]):
    """A queued item answering with these (label, level, citations) matches."""
    return with_tool_input(
        match_response(),
        {
            "matches": [
                {
                    "requirement": label,
                    "level": level,
                    "rationale": "Test.",
                    "evidence_chunk_ids": ids,
                }
                for label, level, ids in matches
            ]
        },
    )


def _expected_score(matches: list[dict]) -> int:
    weights = {"must": 2, "nice": 1}
    points = {"strong": 1.0, "partial": 0.5, "none": 0.0}
    total = sum(weights[m["priority"]] for m in matches)
    return round(100 * sum(weights[m["priority"]] * points[m["level"]] for m in matches) / total)


def test_analyze_returns_cited_matches_and_persists_them(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    _profile(engine, user_id)
    job_id = _job(db, user_id)
    api, client = _api(engine, user_id, remap_citations(match_response()))

    response = api.post(f"/jobs/{job_id}/analyze")

    assert response.status_code == 201
    body = response.json()
    assert body["job_id"] == job_id
    assert body["degraded"] is False
    assert body["prompt_version"] == prompt.VERSION
    matches = body["matches"]
    assert [m["text"] for m in matches] == [r[0] for r in REQUIREMENTS]
    assert body["overall_score"] == _expected_score(matches)
    user_chunks = _user_chunk_ids(db, user_id)
    shown = set(shown_chunk_ids(client.requests[0]))
    for m in matches:
        cited = {e["chunk_id"] for e in m["evidence"]}
        assert cited <= shown <= user_chunks
        if m["level"] != "none":
            assert cited, m
            assert all(e["text"] and e["filename"] for e in m["evidence"])
    gaps = [m for m in matches if m["level"] == "none"]
    # Must-haves first, then requirement order.
    assert body["gaps"] == [m["requirement_id"] for m in gaps if m["priority"] == "must"] + [
        m["requirement_id"] for m in gaps if m["priority"] == "nice"
    ]

    stored = db.scalars(
        select(RequirementMatch).join(FitAnalysis).where(FitAnalysis.job_id == job_id)
    ).all()
    assert len(stored) == len(REQUIREMENTS)
    assert {(s.requirement_id, s.level) for s in stored} == {
        (m["requirement_id"], m["level"]) for m in matches
    }
    call = db.scalars(select(LlmCall).where(LlmCall.user_id == user_id)).one()
    assert (call.route, call.status, call.prompt_version) == (
        "match_requirements",
        "ok",
        prompt.VERSION,
    )


def test_one_embedding_batch_for_all_requirements(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    _profile(engine, user_id)
    job_id = _job(db, user_id)
    embedder = FakeEmbedder()
    api, _ = _api(engine, user_id, remap_citations(match_response()), embedder=embedder)

    api.post(f"/jobs/{job_id}/analyze")

    assert embedder.calls == [("query", len(REQUIREMENTS))]


def test_an_answer_split_over_tool_calls_assesses_every_requirement(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    # Nova Lite sometimes sends one tool call per requirement; only the first used to count.
    _profile(engine, user_id)
    job_id = _job(db, user_id)
    remapped = remap_citations(match_response())
    api, _ = _api(engine, user_id, lambda request: split_tool_calls(remapped(request)))

    body = api.post(f"/jobs/{job_id}/analyze").json()

    assert len(body["matches"]) == len(REQUIREMENTS)
    assert not any("not_assessed" in m["flags"] for m in body["matches"])


def test_invalid_citations_are_dropped_flagged_and_downgraded(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    _profile(engine, user_id)
    job_id = _job(db, user_id)
    other_users_chunk = 999_999_999
    api, _ = _api(
        engine,
        user_id,
        _answer(
            ("R1", "strong", [f"C{other_users_chunk}"]),
            ("R2", "partial", ["not-a-label"]),
            # R3-R8 missing: retried once ...
        ),
        # ... and skipped again (an unknown label only): not assessed.
        _answer(("R99", "none", [])),
    )

    body = api.post(f"/jobs/{job_id}/analyze").json()

    first, second, third = body["matches"][:3]
    assert first["level"] == "none"
    assert first["evidence"] == []
    assert first["flags"] == [f"invalid_citation:C{other_users_chunk}", "uncited_strong"]
    assert second["flags"] == ["invalid_citation:not-a-label", "uncited_partial"]
    assert third["flags"] == ["not_assessed"]
    assert body["overall_score"] == 0
    stored = db.scalars(
        select(RequirementMatch)
        .join(FitAnalysis)
        .where(
            FitAnalysis.job_id == job_id, RequirementMatch.requirement_id == first["requirement_id"]
        )
    ).one()
    assert stored.level == "none"
    assert stored.evidence_chunk_ids == []
    assert stored.flags == first["flags"]


def test_other_users_chunks_are_never_shown(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    _profile(engine, user_id)
    other = uuid.uuid4()
    upload(
        make_client(engine, other, embedder=FakeEmbedder()),
        "notes.md",
        b"# Secret\n\nKubernetes Kafka PostgreSQL Python Terraform zebrafish.",
        kind="notes",
    )
    job_id = _job(db, user_id)
    api, client = _api(engine, user_id, remap_citations(match_response()))

    assert api.post(f"/jobs/{job_id}/analyze").status_code == 201

    request = client.requests[0]
    assert set(shown_chunk_ids(request)) <= _user_chunk_ids(db, user_id)
    assert "zebrafish" not in str(request)


def test_other_users_job_is_not_found(engine: Engine, db: Session, user_id: uuid.UUID) -> None:
    job_id = _job(db, user_id)
    _profile(engine, user_id)
    # No queued responses: any LLM call would fail the test.
    other, client = _api(engine, uuid.uuid4())

    assert other.post(f"/jobs/{job_id}/analyze").status_code == 404
    assert other.get(f"/jobs/{job_id}/analyses").status_code == 404
    assert client.requests == []


def test_no_documents_is_409_without_an_llm_call(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    job_id = _job(db, user_id)
    api, client = _api(engine, user_id)

    response = api.post(f"/jobs/{job_id}/analyze")

    assert response.status_code == 409
    assert "résumé" in response.json()["detail"]
    assert client.requests == []
    assert _analysis_count(db, job_id) == 0


def test_no_llm_configured_is_503(engine: Engine, db: Session, user_id: uuid.UUID) -> None:
    _profile(engine, user_id)
    job_id = _job(db, user_id)

    response = make_client(engine, user_id, embedder=FakeEmbedder()).post(f"/jobs/{job_id}/analyze")

    assert response.status_code == 503


@pytest.mark.parametrize(
    ("responses", "status"),
    [
        ((client_error("ThrottlingException", 429),) * 4, 503),
        ((_answer(("R1", "excellent", [])),) * 2, 502),
    ],
    ids=["throttled", "schema-twice"],
)
def test_llm_failures_store_nothing(
    engine: Engine, db: Session, user_id: uuid.UUID, responses, status: int
) -> None:
    _profile(engine, user_id)
    job_id = _job(db, user_id)
    api, _ = _api(engine, user_id, *responses)

    response = api.post(f"/jobs/{job_id}/analyze")

    assert response.status_code == status
    assert _analysis_count(db, job_id) == 0


def test_without_query_embeddings_retrieval_degrades_to_keyword(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    _profile(engine, user_id)
    job_id = _job(db, user_id)
    client = FakeConverseClient(remap_citations(match_response()))
    llm, _ = make_llm(client, sessionmaker(engine, expire_on_commit=False))
    api = make_client(engine, user_id, embedder=None, llm=llm)

    body = api.post(f"/jobs/{job_id}/analyze").json()

    assert body["degraded"] is True
    assert shown_chunk_ids(client.requests[0])
    assert db.get(FitAnalysis, body["id"]).degraded is True


def test_list_and_get_analyses(engine: Engine, db: Session, user_id: uuid.UUID) -> None:
    _profile(engine, user_id)
    job_id = _job(db, user_id)
    api, _ = _api(
        engine,
        user_id,
        remap_citations(match_response()),
        remap_citations(match_response()),
    )
    first = api.post(f"/jobs/{job_id}/analyze").json()
    second = api.post(f"/jobs/{job_id}/analyze").json()

    listing = api.get(f"/jobs/{job_id}/analyses")
    detail = api.get(f"/jobs/{job_id}/analyses/{first['id']}")

    assert [a["id"] for a in listing.json()] == [second["id"], first["id"]]
    assert detail.status_code == 200
    assert detail.json() == first
    other = make_client(engine, uuid.uuid4())
    assert other.get(f"/jobs/{job_id}/analyses/{first['id']}").status_code == 404
    assert api.get(f"/jobs/{job_id}/analyses/{first['id'] + 10_000}").status_code == 404


def test_removed_source_is_flagged(engine: Engine, db: Session, user_id: uuid.UUID) -> None:
    _profile(engine, user_id)
    job_id = _job(db, user_id)

    def cite_first_shown(request: dict) -> dict:
        return _answer(("R1", "strong", [f"C{shown_chunk_ids(request)[0]}"]))

    api, _ = _api(engine, user_id, cite_first_shown, _answer(("R99", "none", [])))
    body = api.post(f"/jobs/{job_id}/analyze").json()
    cited = body["matches"][0]["evidence"][0]
    # Deleting (or replacing) a document removes its chunks; the analysis keeps the ids.
    assert api.delete(f"/documents/{cited['document_id']}").status_code == 204

    match = api.get(f"/jobs/{job_id}/analyses/{body['id']}").json()["matches"][0]

    assert match["level"] == "strong"
    assert match["evidence"] == []
    assert match["flags"] == ["source_removed"]


def test_skipped_requirements_are_retried_once(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    _profile(engine, user_id)
    job_id = _job(db, user_id)

    def cite_first_shown(*labels: str):
        def answer(request: dict) -> dict:
            chunk = f"C{shown_chunk_ids(request)[0]}"
            return _answer(*((label, "strong", [chunk]) for label in labels))

        return answer

    api, client = _api(
        engine,
        user_id,
        cite_first_shown("R1", "R2", "R3"),
        cite_first_shown("R4", "R5", "R6", "R7", "R8"),
    )
    body = api.post(f"/jobs/{job_id}/analyze").json()

    assert [m["level"] for m in body["matches"]] == ["strong"] * 8
    assert all(m["flags"] == [] for m in body["matches"])
    assert body["overall_score"] == 100
    # The retry lists only the skipped requirements, under their original labels.
    retry_user = client.requests[1]["messages"][0]["content"][0]["text"]
    assert "R4 [must]" in retry_user and "R8 [nice]" in retry_user
    assert "R1 [must]" not in retry_user
    calls = db.scalars(select(LlmCall).where(LlmCall.user_id == user_id)).all()
    assert len(calls) == 2
    stored = db.get(FitAnalysis, body["id"])
    assert stored is not None
    assert stored.cost_usd == sum(c.cost_usd for c in calls)


def test_a_failed_retry_keeps_the_first_answer(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    _profile(engine, user_id)
    job_id = _job(db, user_id)

    def cite_r1(request: dict) -> dict:
        return _answer(("R1", "strong", [f"C{shown_chunk_ids(request)[0]}"]))

    garbage = with_tool_input(match_response(), {"matches": "nope"})
    api, _ = _api(engine, user_id, cite_r1, garbage, garbage)
    response = api.post(f"/jobs/{job_id}/analyze")

    assert response.status_code == 201
    matches = response.json()["matches"]
    assert matches[0]["level"] == "strong"
    assert all(m["flags"] == ["not_assessed"] for m in matches[1:])


def test_deleting_a_job_deletes_its_analyses(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    _profile(engine, user_id)
    job_id = _job(db, user_id)
    api, _ = _api(engine, user_id, remap_citations(match_response()))
    analysis_id = api.post(f"/jobs/{job_id}/analyze").json()["id"]

    assert api.delete(f"/jobs/{job_id}").status_code == 204

    assert _analysis_count(db, job_id) == 0
    assert (
        db.scalar(
            select(func.count())
            .select_from(RequirementMatch)
            .where(RequirementMatch.analysis_id == analysis_id)
        )
        == 0
    )


def test_injected_retriever_and_no_hints_for_the_eval_baseline(
    engine: Engine, db: Session, user_id: uuid.UUID
) -> None:
    """The eval's full-context ablation: a custom retriever's hits are the evidence, and
    `hints=False` drops the per-requirement lists and tags the prompt version."""
    _profile(engine, user_id)
    job = db.get(Job, _job(db, user_id))
    every_chunk = sorted(_user_chunk_ids(db, user_id))
    queries_seen: list[list[str]] = []

    def retrieve(session, embedder, uid, queries):
        assert uid == user_id
        queries_seen.append(queries)
        hits = search_many(session, embedder, uid, ["python"])[0][0][:1]
        everything = [hits[0].model_copy(update={"chunk_id": cid}) for cid in every_chunk]
        return [everything for _ in queries], False

    client = FakeConverseClient(remap_citations(match_response()))
    llm, _ = make_llm(client, sessionmaker(engine, expire_on_commit=False))

    run = analyze_job(db, llm, FakeEmbedder(), user_id, job, retrieve=retrieve, hints=False)

    assert queries_seen == [[r[0] for r in REQUIREMENTS]]
    assert run.shown_chunk_ids == frozenset(every_chunk)
    assert set(shown_chunk_ids(client.requests[0])) == set(every_chunk)
    request_text = str(client.requests[0]["messages"])
    assert "search first" not in request_text
    assert run.analysis.prompt_version == prompt.VERSION + prompt.FULL_CONTEXT_SUFFIX
    db.rollback()
