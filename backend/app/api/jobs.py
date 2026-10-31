import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, selectinload

from app.api.llm_errors import llm_http_error, no_llm
from app.config import Settings, get_settings
from app.db import get_db
from app.deps import get_current_user_id
from app.llm import LLM, LLMError, get_llm
from app.models import Job, Requirement
from app.pipelines.extraction import new_job
from app.schemas.jobs import JobCreate, JobOut, JobSummary, JobUpdate

router = APIRouter(prefix="/jobs", tags=["jobs"])

DbSession = Annotated[Session, Depends(get_db)]
UserId = Annotated[uuid.UUID, Depends(get_current_user_id)]


@router.post("", status_code=status.HTTP_201_CREATED)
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
    counts = (
        select(Requirement.job_id, func.count().label("n")).group_by(Requirement.job_id).subquery()
    )
    rows = session.execute(
        select(Job, func.coalesce(counts.c.n, 0))
        .outerjoin(counts, counts.c.job_id == Job.id)
        .where(Job.user_id == user_id)
        .order_by(Job.created_at.desc(), Job.id.desc())
    ).all()
    return [_job_summary(job, n) for job, n in rows]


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
    job.status = body.status
    session.commit()
    requirement_count = session.scalar(
        select(func.count()).select_from(Requirement).where(Requirement.job_id == job.id)
    )
    return _job_summary(job, requirement_count or 0)


@router.delete("/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_job(job_id: int, session: DbSession, user_id: UserId) -> None:
    """Delete a job with its requirements and fit analyses (ON DELETE CASCADE)."""
    deleted = session.execute(delete(Job).where(Job.id == job_id, Job.user_id == user_id)).rowcount
    if not deleted:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found.")
    session.commit()


def _job_summary(job: Job, requirement_count: int) -> JobSummary:
    return JobSummary(
        id=job.id,
        company=job.company,
        title=job.title,
        url=job.url,
        status=job.status,
        requirement_count=requirement_count,
        created_at=job.created_at,
    )


def _job_out(job: Job) -> JobOut:
    return JobOut.model_validate(job, from_attributes=True)
