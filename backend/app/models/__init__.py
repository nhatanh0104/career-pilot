"""All models, imported here so `Base.metadata` (and Alembic) sees every table."""

from app.models.documents import EMBEDDING_DIM, Chunk, Document
from app.models.fit import MATCH_LEVELS, FitAnalysis, RequirementMatch
from app.models.generation import CLAIM_VERDICTS, GENERATED_KINDS, GeneratedDoc
from app.models.interviews import INTERVIEW_KINDS, InterviewSession, InterviewTurn
from app.models.jobs import JOB_STATUSES, PRIORITIES, Job, Requirement
from app.models.llm_calls import LlmCall
from app.models.users import AppUser

__all__ = [
    "CLAIM_VERDICTS",
    "EMBEDDING_DIM",
    "GENERATED_KINDS",
    "INTERVIEW_KINDS",
    "JOB_STATUSES",
    "MATCH_LEVELS",
    "PRIORITIES",
    "AppUser",
    "Chunk",
    "Document",
    "FitAnalysis",
    "GeneratedDoc",
    "InterviewSession",
    "InterviewTurn",
    "Job",
    "LlmCall",
    "Requirement",
    "RequirementMatch",
]
