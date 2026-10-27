"""All model access goes through here. Pipelines import `LLM`, `Prompt` and the errors from
this package and never a provider SDK."""

from app.llm.client import LLM, Parsed, Prompt, build_llm, get_llm
from app.llm.errors import (
    CostCapExceeded,
    LLMError,
    LLMNotConfigured,
    LLMRefusal,
    LLMRequestError,
    LLMSchemaError,
    LLMTruncated,
    LLMUnavailable,
)

__all__ = [
    "LLM",
    "CostCapExceeded",
    "LLMError",
    "LLMNotConfigured",
    "LLMRefusal",
    "LLMRequestError",
    "LLMSchemaError",
    "LLMTruncated",
    "LLMUnavailable",
    "Parsed",
    "Prompt",
    "build_llm",
    "get_llm",
]
