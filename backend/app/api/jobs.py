import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.orm import Session, selectinload

from app.api.llm_errors import llm_http_error, no_llm
from app.config import Settings, get_settings
from app.db import get_db
from app.deps import get_current_user_id
from app.llm import LLM, LLMError, get_llm
from app.models import FitAnalysis, Job, Requirement
from app.pipelines.extraction import new_job
from app.ratelimit import LLM_LIMIT
from app.schemas.jobs import JobCreate, JobOut, JobSummary, JobUpdate, LatestAnalysis

router = APIRouter(prefix="/jobs", tags=["jobs"])

DbSession = Annotated[Session, Depends(get_db)]
UserId = Annotated[uuid.UUID, Depends(get_current_user_id)]


@router.post("", status_code=status.HTTP_201_CREATED, dependencies=[Depends(LLM_LIMIT)])
def create_job(
    body: JobCreate,
    session: DbSession,
    user_id: UserId,
    settings: Annotated[Settings, Depends(get_settings)],
    llm: Annotated[LLM | None, Depends(get_llm)],
) -> JobOut:
    """Store a job with its requirements extracted from the JD.

    Extraction runs before anything is written: if it fails, nothing is stored and the
    client can retry the same request.
    """
    if len(body.jd_text) > settings.max_jd_chars:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"The job description is longer than {settings.max_jd_chars} characters.",
        )
    if llm is None:
        raise no_llm()
    jobs = session.scalar(select(func.count()).select_from(Job).where(Job.user_id == user_id))
    if (jobs or 0) >= settings.max_jobs_per_user:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"You can track up to {settings.max_jobs_per_user} jobs. Delete one first.",
        )
    try:
        job = new_job(
            llm,
            user_id,
            company=body.company,
            title=body.title,
            jd_text=body.jd_text,
            url=str(body.url) if body.url else None,
        )
    except LLMError as exc:
        raise llm_http_error(exc) from exc
    session.add(job)
    session.commit()
    return _job_out(job)


@router.get("")
def list_jobs(session: DbSession, user_id: UserId) -> list[JobSummary]:
    """Newest first, each with its requirement count and latest fit analysis."""
    return _summaries(session, user_id)


@router.get("/{job_id}")
def get_job(job_id: int, session: DbSession, user_id: UserId) -> JobOut:
    job = session.scalar(
        select(Job)
        .where(Job.id == job_id, Job.user_id == user_id)
        .options(selectinload(Job.requirements))
    )
    if job is None:
        # Same answer for "doesn't exist" and "someone else's": ids don't leak.
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found.")
    return _job_out(job)


@router.patch("/{job_id}")
def update_job(job_id: int, body: JobUpdate, session: DbSession, user_id: UserId) -> JobSummary:
    """Change a job's tracker status."""
    job = session.scalar(select(Job).where(Job.id == job_id, Job.user_id == user_id))
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found.")
    # Setting the same status again emits no UPDATE, so updated_at stays put.
    job.status = body.status
    session.commit()
    return _summaries(session, user_id, job.id)[0]


@router.delete("/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_job(job_id: int, session: DbSession, user_id: UserId) -> None:
    """Delete a job with its requirements and fit analyses (ON DELETE CASCADE)."""
    deleted = session.execute(delete(Job).where(Job.id == job_id, Job.user_id == user_id)).rowcount
    if not deleted:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found.")
    session.commit()


def _summaries(session: Session, user_id: uuid.UUID, job_id: int | None = None) -> list[JobSummary]:
    """Tracker rows for the user's jobs (or just one), in one query."""
    requirement_counts = (
        select(Requirement.job_id, func.count().label("n")).group_by(Requirement.job_id).subquery()
    )
    analysis_counts = (
        select(FitAnalysis.job_id, func.count().label("n"))
        .where(FitAnalysis.user_id == user_id)
        .group_by(FitAnalysis.job_id)
        .subquery()
    )
    # DISTINCT ON (job_id): the newest analysis per job (ix_fit_analyses_job_id_created_at).
    latest = (
        select(
            FitAnalysis.job_id,
            FitAnalysis.id,
            FitAnalysis.overall_score,
            FitAnalysis.degraded,
            FitAnalysis.created_at,
        )
        .where(FitAnalysis.user_id == user_id)
        .ext(distinct_on(FitAnalysis.job_id))
        .order_by(FitAnalysis.job_id, FitAnalysis.created_at.desc(), FitAnalysis.id.desc())
        .subquery()
    )
    query = (
        select(
            Job,
            func.coalesce(requirement_counts.c.n, 0),
            func.coalesce(analysis_counts.c.n, 0),
            latest.c.id,
            latest.c.overall_score,
            latest.c.degraded,
            latest.c.created_at,
        )
        .outerjoin(requirement_counts, requirement_counts.c.job_id == Job.id)
        .outerjoin(analysis_counts, analysis_counts.c.job_id == Job.id)
        .outerjoin(latest, latest.c.job_id == Job.id)
        .where(Job.user_id == user_id)
        .order_by(Job.created_at.desc(), Job.id.desc())
    )
    if job_id is not None:
        query = query.where(Job.id == job_id)
    return [
        JobSummary(
            id=job.id,
            company=job.company,
            title=job.title,
            url=job.url,
            status=job.status,
            requirement_count=n_requirements,
            analysis_count=n_analyses,
            latest_analysis=None
            if analysis_id is None
            else LatestAnalysis(
                id=analysis_id, overall_score=score, degraded=degraded, created_at=analyzed_at
            ),
            created_at=job.created_at,
            updated_at=job.updated_at,
        )
        for job, n_requirements, n_analyses, analysis_id, score, degraded, analyzed_at in (
            session.execute(query).all()
        )
    ]


def _job_out(job: Job) -> JobOut:
    return JobOut.model_validate(job, from_attributes=True)
