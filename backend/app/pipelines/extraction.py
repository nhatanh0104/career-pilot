import uuid

from app.llm import LLM, Parsed
from app.llm.prompts import extract_requirements as prompt
from app.models import Job, Requirement
from app.schemas.jobs import RequirementExtraction

ROUTE = "extract_requirements"
# Room for 15 requirements with slack; a hit means the JD is unusual, not that we need more.
MAX_OUTPUT_TOKENS = 2048


def extract_requirements(
    llm: LLM, jd_text: str, user_id: uuid.UUID | None, model: str | None = None
) -> Parsed[RequirementExtraction]:
    """JD text → atomic requirements with priority and category, in JD order."""
    return llm.parse(
        RequirementExtraction,
        route=ROUTE,
        prompt=prompt.build(jd_text),
        user_id=user_id,
        model=model,
        max_tokens=MAX_OUTPUT_TOKENS,
    )


def new_job(
    llm: LLM,
    user_id: uuid.UUID,
    *,
    company: str,
    title: str,
    jd_text: str,
    url: str | None = None,
) -> Job:
    """A job with its requirements extracted from the JD, not yet added to a session.

    Extraction runs first and raises `LLMError` on failure, so callers store nothing then.
    """
    extraction = extract_requirements(llm, jd_text, user_id).value
    return Job(
        user_id=user_id,
        company=company,
        title=title,
        jd_text=jd_text,
        url=url,
        requirements=[
            Requirement(text=r.text, priority=r.priority, category=r.category, ordinal=i)
            for i, r in enumerate(extraction.requirements)
        ],
    )
