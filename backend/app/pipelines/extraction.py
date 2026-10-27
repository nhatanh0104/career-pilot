import uuid

from app.llm import LLM, Parsed
from app.llm.prompts import extract_requirements as prompt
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
