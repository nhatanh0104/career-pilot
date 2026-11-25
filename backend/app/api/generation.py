import uuid
from collections import Counter
from collections.abc import Sequence
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.api.evidence import load_evidence, require_job
from app.api.llm_errors import llm_http_error, no_llm
from app.db import get_db
from app.deps import get_current_user_id
from app.embeddings.voyage import Embedder, get_embedder
from app.llm import LLM, LLMError, get_llm
from app.models import GeneratedDoc, Job, Requirement
from app.pipelines.generation import NoProfileError, generate_document
from app.ratelimit import LLM_LIMIT
from app.schemas.generation import (
    ClaimOut,
    GeneratedDocOut,
    GeneratedDocSummary,
    GeneratedKind,
    GenerateRequest,
    VerdictCounts,
)

router = APIRouter(prefix="/jobs", tags=["generation"])

DbSession = Annotated[Session, Depends(get_db)]
UserId = Annotated[uuid.UUID, Depends(get_current_user_id)]


@router.post(
    "/{job_id}/generated",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(LLM_LIMIT)],
)
def generate(
    job_id: int,
    body: GenerateRequest,
    session: DbSession,
    user_id: UserId,
    embedder: Annotated[Embedder | None, Depends(get_embedder)],
    llm: Annotated[LLM | None, Depends(get_llm)],
) -> GeneratedDocOut:
    """Write a cover letter or résumé suggestions for the job from the user's documents, then
    check every claim against the excerpts it cites.

    Synchronous: two LLM calls (write, verify) before anything is written, so a failure stores
    nothing and the client can retry. Each run adds a new document; older ones are kept.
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
        run = generate_document(session, llm, embedder, user_id, job, body.kind)
    except NoProfileError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except LLMError as exc:
        raise llm_http_error(exc) from exc
    session.commit()
    return _doc_out(session, user_id, run.doc, job.requirements)


@router.get("/{job_id}/generated")
def list_generated(
    job_id: int, session: DbSession, user_id: UserId, kind: GeneratedKind | None = None
) -> list[GeneratedDocSummary]:
    """Newest first, optionally of one kind."""
    require_job(session, user_id, job_id)
    query = select(GeneratedDoc).where(
        GeneratedDoc.job_id == job_id, GeneratedDoc.user_id == user_id
    )
    if kind is not None:
        query = query.where(GeneratedDoc.kind == kind)
    docs = session.scalars(query.order_by(GeneratedDoc.created_at.desc(), GeneratedDoc.id.desc()))
    return [_summary(doc) for doc in docs]


@router.get("/{job_id}/generated/{doc_id}")
def get_generated(job_id: int, doc_id: int, session: DbSession, user_id: UserId) -> GeneratedDocOut:
    doc = _get_doc(session, user_id, job_id, doc_id)
    requirements = session.scalars(select(Requirement).where(Requirement.job_id == job_id)).all()
    return _doc_out(session, user_id, doc, requirements)


@router.delete("/{job_id}/generated/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_generated(job_id: int, doc_id: int, session: DbSession, user_id: UserId) -> Response:
    session.delete(_get_doc(session, user_id, job_id, doc_id))
    session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _get_doc(session: Session, user_id: uuid.UUID, job_id: int, doc_id: int) -> GeneratedDoc:
    doc = session.scalar(
        select(GeneratedDoc).where(
            GeneratedDoc.id == doc_id,
            GeneratedDoc.job_id == job_id,
            GeneratedDoc.user_id == user_id,
        )
    )
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
    return doc


def _summary(doc: GeneratedDoc) -> GeneratedDocSummary:
    counts = Counter(c["verdict"] for c in doc.content["claims"])
    return GeneratedDocSummary(
        id=doc.id,
        job_id=doc.job_id,
        kind=doc.kind,  # type: ignore[arg-type]  # CHECK constraint
        model=doc.model,
        prompt_version=doc.prompt_version,
        verifier_model=doc.verifier_model,
        verifier_prompt_version=doc.verifier_prompt_version,
        degraded=doc.degraded,
        counts=VerdictCounts(**counts),
        created_at=doc.created_at,
    )


def _doc_out(
    session: Session, user_id: uuid.UUID, doc: GeneratedDoc, requirements: Sequence[Requirement]
) -> GeneratedDocOut:
    claims = doc.content["claims"]
    req_text = {r.id: r.text for r in requirements}
    evidence = load_evidence(
        session, user_id, (cid for c in claims for cid in c["evidence_chunk_ids"])
    )
    out = []
    for c in claims:
        flags = list(c["flags"])
        # A cited chunk disappears when its document is deleted or replaced.
        if any(cid not in evidence for cid in c["evidence_chunk_ids"]):
            flags.append("source_removed")
        out.append(
            ClaimOut(
                text=c["text"],
                paragraph=c["paragraph"],
                requirement_id=c["requirement_id"],
                requirement_text=req_text.get(c["requirement_id"]),
                verdict=c["verdict"],
                reason=c["reason"],
                evidence=[evidence[cid] for cid in c["evidence_chunk_ids"] if cid in evidence],
                flags=flags,
            )
        )
    return GeneratedDocOut(**_summary(doc).model_dump(), claims=out)
