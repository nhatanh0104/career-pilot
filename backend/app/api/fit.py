import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.api.llm_errors import llm_http_error, no_llm
from app.db import get_db
from app.deps import get_current_user_id
from app.embeddings.voyage import Embedder, get_embedder
from app.llm import LLM, LLMError, get_llm
from app.models import Chunk, Document, FitAnalysis, Job, RequirementMatch
from app.pipelines.fit_analysis import NoProfileError, analyze_job
from app.schemas.fit import EvidenceOut, FitAnalysisOut, FitAnalysisSummary, RequirementMatchOut

router = APIRouter(prefix="/jobs", tags=["fit"])

DbSession = Annotated[Session, Depends(get_db)]
UserId = Annotated[uuid.UUID, Depends(get_current_user_id)]


@router.post("/{job_id}/analyze", status_code=status.HTTP_201_CREATED)
def analyze(
    job_id: int,
    session: DbSession,
    user_id: UserId,
    embedder: Annotated[Embedder | None, Depends(get_embedder)],
    llm: Annotated[LLM | None, Depends(get_llm)],
) -> FitAnalysisOut:
    """Run a fit analysis for the job against the user's résumé and notes.

    Synchronous. The match call runs before anything is written, so a failure stores nothing
    and the client can retry. Each run adds a new analysis; older ones are kept.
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
        run = analyze_job(session, llm, embedder, user_id, job)
    except NoProfileError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except LLMError as exc:
        raise llm_http_error(exc) from exc
    session.commit()
    return _analysis_out(session, user_id, run.analysis)


@router.get("/{job_id}/analyses")
def list_analyses(job_id: int, session: DbSession, user_id: UserId) -> list[FitAnalysisSummary]:
    """Newest first."""
    _require_job(session, user_id, job_id)
    analyses = session.scalars(
        select(FitAnalysis)
        .where(FitAnalysis.job_id == job_id, FitAnalysis.user_id == user_id)
        .order_by(FitAnalysis.created_at.desc(), FitAnalysis.id.desc())
    )
    return [FitAnalysisSummary.model_validate(a, from_attributes=True) for a in analyses]


@router.get("/{job_id}/analyses/{analysis_id}")
def get_analysis(
    job_id: int, analysis_id: int, session: DbSession, user_id: UserId
) -> FitAnalysisOut:
    analysis = session.scalar(
        select(FitAnalysis)
        .where(
            FitAnalysis.id == analysis_id,
            FitAnalysis.job_id == job_id,
            FitAnalysis.user_id == user_id,
        )
        .options(selectinload(FitAnalysis.matches).selectinload(RequirementMatch.requirement))
    )
    if analysis is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Analysis not found.")
    return _analysis_out(session, user_id, analysis)


def _require_job(session: Session, user_id: uuid.UUID, job_id: int) -> None:
    # Same answer for "doesn't exist" and "someone else's": ids don't leak.
    if session.scalar(select(Job.id).where(Job.id == job_id, Job.user_id == user_id)) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found.")


def _analysis_out(session: Session, user_id: uuid.UUID, analysis: FitAnalysis) -> FitAnalysisOut:
    matches = sorted(analysis.matches, key=lambda m: m.requirement.ordinal)
    chunk_ids = {cid for m in matches for cid in m.evidence_chunk_ids}
    rows = session.execute(
        select(Chunk, Document.filename, Document.kind)
        .join(Document)
        .where(Chunk.id.in_(chunk_ids), Chunk.user_id == user_id)
    ).all()
    evidence = {
        chunk.id: EvidenceOut(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            filename=filename,
            kind=kind,
            section=chunk.section,
            text=chunk.text,
        )
        for chunk, filename, kind in rows
    }

    out = []
    for m in matches:
        req = m.requirement
        flags = list(m.flags)
        # A cited chunk disappears when its document is replaced by an edited version.
        if any(cid not in evidence for cid in m.evidence_chunk_ids):
            flags.append("source_removed")
        out.append(
            RequirementMatchOut(
                requirement_id=req.id,
                text=req.text,
                priority=req.priority,
                category=req.category,
                level=m.level,
                rationale=m.rationale,
                evidence=[evidence[cid] for cid in m.evidence_chunk_ids if cid in evidence],
                flags=flags,
            )
        )
    gaps = [
        m.requirement_id
        for m in sorted(out, key=lambda m: m.priority != "must")
        if m.level == "none"
    ]
    return FitAnalysisOut(
        **FitAnalysisSummary.model_validate(analysis, from_attributes=True).model_dump(),
        matches=out,
        gaps=gaps,
    )
