"""All models, imported here so `Base.metadata` (and Alembic) sees every table."""

from app.models.documents import EMBEDDING_DIM, Chunk, Document
from app.models.fit import MATCH_LEVELS, FitAnalysis, RequirementMatch
from app.models.jobs import JOB_STATUSES, PRIORITIES, Job, Requirement
from app.models.llm_calls import LlmCall

__all__ = [
    "EMBEDDING_DIM",
    "JOB_STATUSES",
    "MATCH_LEVELS",
    "PRIORITIES",
    "Chunk",
    "Document",
    "FitAnalysis",
    "Job",
    "LlmCall",
    "Requirement",
    "RequirementMatch",
]
