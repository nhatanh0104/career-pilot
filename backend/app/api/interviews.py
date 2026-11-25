import uuid
from decimal import Decimal
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.api.evidence import load_evidence, require_job
from app.api.llm_errors import llm_http_error, no_llm
from app.coach.evaluate import NotAnsweredError, evaluate_turn
from app.coach.stats import round_score
from app.db import get_db
from app.deps import get_current_user_id
from app.embeddings.voyage import Embedder, get_embedder
from app.llm import LLM, LLMError, get_llm
from app.models import InterviewSession, InterviewTurn, Job
from app.pipelines.interview import (
    NoProfileError,
    NoQuestionsError,
    NoRequirementsError,
    start_interview,
)
from app.ratelimit import LLM_LIMIT
from app.schemas.fit import EvidenceOut
from app.schemas.interviews import (
    AnswerRequest,
    AnswerScores,
    CoachStepOut,
    InterviewOut,
    InterviewSummary,
    StartInterviewRequest,
    TurnEvaluationOut,
    TurnOut,
    TurnRequirement,
)

router = APIRouter(tags=["interviews"])

DbSession = Annotated[Session, Depends(get_db)]
UserId = Annotated[uuid.UUID, Depends(get_current_user_id)]


@router.post(
    "/jobs/{job_id}/interviews",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(LLM_LIMIT)],
)
def create_interview(
    job_id: int,
    body: StartInterviewRequest,
    session: DbSession,
    user_id: UserId,
    embedder: Annotated[Embedder | None, Depends(get_embedder)],
    llm: Annotated[LLM | None, Depends(get_llm)],
) -> InterviewOut:
    """Start a mock interview: questions for the job's requirements most worth practising
    (must-have gaps first), grounded in the user's documents.

    Synchronous: one LLM call before anything is written, so a failure stores nothing.
    """
    job = session.scalar(
        select(Job)
        .where(Job.id == job_id, Job.user_id == user_id)
        .options(selectinload(Job.requirements))
    )
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found.")
    if llm is None:
        raise no_llm()
    try:
        run = start_interview(session, llm, embedder, user_id, job, body.question_count)
    except (NoProfileError, NoRequirementsError) as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except NoQuestionsError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
    except LLMError as exc:
        raise llm_http_error(exc) from exc
    session.commit()
    return _interview_out(session, user_id, _get_session(session, user_id, run.session.id))


@router.get("/jobs/{job_id}/interviews")
def list_interviews(job_id: int, session: DbSession, user_id: UserId) -> list[InterviewSummary]:
    """Newest first, with progress."""
    require_job(session, user_id, job_id)
    rows = session.execute(
        select(
            InterviewSession,
            func.count(InterviewTurn.id),
            func.count(InterviewTurn.answer),
            func.count(InterviewTurn.evaluated_at),
            func.avg(InterviewTurn.overall_score),
        )
        .outerjoin(InterviewTurn, InterviewTurn.session_id == InterviewSession.id)
        .where(InterviewSession.job_id == job_id, InterviewSession.user_id == user_id)
        .group_by(InterviewSession.id)
        .order_by(InterviewSession.created_at.desc(), InterviewSession.id.desc())
    )
    return [_summary(s, *counts) for s, *counts in rows]


@router.get("/interviews/{session_id}")
def get_interview(session_id: int, session: DbSession, user_id: UserId) -> InterviewOut:
    return _interview_out(session, user_id, _get_session(session, user_id, session_id))


@router.patch("/interviews/{session_id}/turns/{turn_id}")
def answer_turn(
    session_id: int, turn_id: int, body: AnswerRequest, session: DbSession, user_id: UserId
) -> TurnOut:
    """Save (or replace) the answer to one question. A changed answer loses its
    evaluation: a score never sits next to an answer it didn't grade."""
    turn = session.scalar(
        select(InterviewTurn)
        .where(
            InterviewTurn.id == turn_id,
            InterviewTurn.session_id == session_id,
            InterviewTurn.user_id == user_id,
        )
        .options(selectinload(InterviewTurn.requirement))
    )
    if turn is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Question not found.")
    if body.answer != turn.answer:
        turn.clear_evaluation()
    turn.answer = body.answer
    turn.answered_at = func.now()
    session.commit()
    session.refresh(turn)
    return _turn_out(turn, load_evidence(session, user_id, _cited_ids([turn])))


@router.post("/interviews/{session_id}/turns/{turn_id}/evaluate", dependencies=[Depends(LLM_LIMIT)])
def evaluate_answer(
    session_id: int,
    turn_id: int,
    session: DbSession,
    user_id: UserId,
    embedder: Annotated[Embedder | None, Depends(get_embedder)],
    llm: Annotated[LLM | None, Depends(get_llm)],
) -> TurnOut:
    """Score the saved answer (1-5 on structure, relevance, specificity and evidence), tag
    its weaknesses from the fixed taxonomy and suggest a better outline. The coach checks the
    answer against the user's documents with read-only tools, in at most 6 model turns.

    Synchronous; the turn is updated only when the evaluation succeeds. Evaluating again
    replaces the previous evaluation.
    """
    turn = session.scalar(
        select(InterviewTurn)
        .where(
            InterviewTurn.id == turn_id,
            InterviewTurn.session_id == session_id,
            InterviewTurn.user_id == user_id,
        )
        .options(
            selectinload(InterviewTurn.requirement),
            selectinload(InterviewTurn.session)
            .selectinload(InterviewSession.job)
            .selectinload(Job.requirements),
        )
    )
    if turn is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Question not found.")
    if turn.answer is None:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Answer the question before asking for feedback."
        )
    if llm is None:
        raise no_llm()
    try:
        evaluate_turn(session, llm, embedder, user_id, turn)
    except NotAnsweredError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except LLMError as exc:
        raise llm_http_error(exc) from exc
    session.commit()
    session.refresh(turn)
    return _turn_out(turn, load_evidence(session, user_id, _cited_ids([turn])))


@router.delete("/interviews/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_interview(session_id: int, session: DbSession, user_id: UserId) -> Response:
    session.delete(_get_session(session, user_id, session_id))
    session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _get_session(session: Session, user_id: uuid.UUID, session_id: int) -> InterviewSession:
    # Same answer for "doesn't exist" and "someone else's": ids don't leak.
    interview = session.scalar(
        select(InterviewSession)
        .where(InterviewSession.id == session_id, InterviewSession.user_id == user_id)
        .options(
            selectinload(InterviewSession.turns).selectinload(InterviewTurn.requirement),
            selectinload(InterviewSession.job),
        )
    )
    if interview is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Interview not found.")
    return interview


def _summary(
    interview: InterviewSession,
    total: int,
    answered: int,
    evaluated: int,
    average: Decimal | float | None,
) -> InterviewSummary:
    return InterviewSummary(
        id=interview.id,
        job_id=interview.job_id,
        model=interview.model,
        prompt_version=interview.prompt_version,
        degraded=interview.degraded,
        question_count=total,
        answered_count=answered,
        evaluated_count=evaluated,
        average_score=round_score(average),
        created_at=interview.created_at,
    )


def _turn_out(turn: InterviewTurn, evidence: dict[int, EvidenceOut]) -> TurnOut:
    flags = list(turn.flags)
    # A cited chunk disappears when its document is deleted or replaced.
    if any(cid not in evidence for cid in turn.evidence_chunk_ids):
        flags.append("source_removed")
    return TurnOut(
        id=turn.id,
        ordinal=turn.ordinal,
        kind=turn.kind,  # type: ignore[arg-type]  # CHECK constraint
        question=turn.question,
        rubric_hints=list(turn.rubric_hints),
        requirement=TurnRequirement(
            id=turn.requirement.id,
            text=turn.requirement.text,
            priority=turn.requirement.priority,  # type: ignore[arg-type]  # CHECK constraint
        ),
        evidence=[evidence[cid] for cid in turn.evidence_chunk_ids if cid in evidence],
        flags=flags,
        answer=turn.answer,
        answered_at=turn.answered_at,
        evaluation=_evaluation_out(turn, evidence),
    )


def _cited_ids(turns: list[InterviewTurn]) -> list[int]:
    """Chunks the turns' questions and evaluations cite."""
    return [cid for t in turns for cid in (*t.evidence_chunk_ids, *(t.evaluation_chunk_ids or []))]


def _step_detail(step: dict[str, Any]) -> str:
    args = step.get("args") or {}
    match step.get("tool"):
        case "search_experience":
            return str(args.get("query", ""))
        case "get_requirement":
            return str(args.get("requirement", ""))
        case "get_weakness_history":
            return f"last {args.get('limit', 5)} answers"
        case "submit_result":
            return "result rejected by the schema check"
    return ""


def _evaluation_out(
    turn: InterviewTurn, evidence: dict[int, EvidenceOut]
) -> TurnEvaluationOut | None:
    if turn.evaluated_at is None or turn.scores is None or turn.overall_score is None:
        return None
    chunk_ids = turn.evaluation_chunk_ids or []
    flags = list(turn.evaluation_flags or [])
    if any(cid not in evidence for cid in chunk_ids):
        flags.append("source_removed")
    return TurnEvaluationOut(
        scores=AnswerScores.model_validate(turn.scores),
        overall=float(turn.overall_score),
        weakness_tags=turn.weakness_tags or [],  # type: ignore[arg-type]  # CHECK constraint
        feedback=turn.feedback or "",
        improved_answer_outline=list(turn.improved_answer_outline or []),
        evidence=[evidence[cid] for cid in chunk_ids if cid in evidence],
        flags=flags,
        model=turn.evaluation_model or "",
        prompt_version=turn.evaluation_prompt_version or "",
        evaluated_at=turn.evaluated_at,
        # The accepted result isn't a lookup; a rejected one is shown.
        steps=[
            CoachStepOut(tool=st["tool"], detail=_step_detail(st), ok=bool(st.get("ok")))
            for st in turn.coach_steps or []
            if not (st.get("tool") == "submit_result" and st.get("ok"))
        ],
    )


def _interview_out(
    session: Session, user_id: uuid.UUID, interview: InterviewSession
) -> InterviewOut:
    turns = interview.turns
    evidence = load_evidence(session, user_id, _cited_ids(turns))
    answered = sum(t.answer is not None for t in turns)
    scored = [t.overall_score for t in turns if t.evaluated_at and t.overall_score is not None]
    average = sum(scored) / len(scored) if scored else None
    return InterviewOut(
        **_summary(interview, len(turns), answered, len(scored), average).model_dump(),
        job_title=interview.job.title,
        job_company=interview.job.company,
        turns=[_turn_out(t, evidence) for t in turns],
    )
