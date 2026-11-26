from fastapi import HTTPException, status

from app.llm import (
    CostCapExceeded,
    LLMAccessError,
    LLMError,
    LLMNotConfigured,
    LLMRefusal,
    LLMUnavailable,
    PublicCostCapExceeded,
    UserCostCapExceeded,
)

# User-facing messages only: details (AWS codes, validation errors) stay in logs/`llm_calls`.
_RESPONSES: list[tuple[type[LLMError], int, str]] = [
    (LLMNotConfigured, status.HTTP_503_SERVICE_UNAVAILABLE, "The AI model is not configured."),
    (
        LLMAccessError,
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "The server can't access the AI model (credentials or permissions). "
        "This needs fixing on the server; retrying won't help.",
    ),
    (
        LLMUnavailable,
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "The AI model is busy or unreachable. Try again in a minute.",
    ),
    (
        UserCostCapExceeded,
        status.HTTP_429_TOO_MANY_REQUESTS,
        "You've reached today's AI usage limit for your account. It resets at 00:00 UTC.",
    ),
    (
        PublicCostCapExceeded,
        status.HTTP_429_TOO_MANY_REQUESTS,
        "Today's free AI budget for new accounts is used up. It resets at 00:00 UTC.",
    ),
    (
        CostCapExceeded,
        status.HTTP_429_TOO_MANY_REQUESTS,
        "Today's AI usage limit has been reached. Try again tomorrow.",
    ),
    (
        LLMRefusal,
        status.HTTP_422_UNPROCESSABLE_CONTENT,
        "The AI model declined to process this text.",
    ),
]


def llm_http_error(exc: LLMError) -> HTTPException:
    """Map an LLM failure to a response. Access errors are server setup: 503. Schema/truncation/
    request errors are our problem, not the client's: 502."""
    for cls, code, message in _RESPONSES:
        if isinstance(exc, cls):
            return HTTPException(code, message)
    return HTTPException(
        status.HTTP_502_BAD_GATEWAY, "The AI model returned an unusable answer. Try again."
    )


def no_llm() -> HTTPException:
    return llm_http_error(LLMNotConfigured())
