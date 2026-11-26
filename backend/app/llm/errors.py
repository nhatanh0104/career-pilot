"""Typed LLM errors. Routes map them to HTTP responses (`app.api.llm_errors`).

Messages never contain prompt, JD or résumé text: they can end up in logs and `llm_calls.error`.
"""


class LLMError(Exception):
    """Base class; `kind` is the short status stored in `llm_calls.status`."""

    kind = "error"


class LLMNotConfigured(LLMError):
    """No model set (MODEL_MAIN / MODEL_JUDGE empty), or the model has no price entry."""

    kind = "not_configured"


class CostCapExceeded(LLMError):
    """Today's spend in `llm_calls` reached DAILY_COST_CAP_USD; no call was made."""

    kind = "cost_cap"


class UserCostCapExceeded(CostCapExceeded):
    """This user's spend today reached USER_DAILY_COST_CAP_USD; no call was made."""

    kind = "user_cost_cap"


class PublicCostCapExceeded(CostCapExceeded):
    """Today's spend of all untrusted (self-serve) users reached PUBLIC_DAILY_COST_CAP_USD."""

    kind = "public_cost_cap"


class LLMUnavailable(LLMError):
    """Throttling, 5xx or timeout. Retryable; raised to the caller once retries run out."""

    kind = "unavailable"


class LLMRequestError(LLMError):
    """The provider rejected the request (bad input, missing IAM permission, model not
    enabled). Not retryable: it's a bug or a setup problem."""

    kind = "request_error"


class LLMAccessError(LLMRequestError):
    """The server can't use the model: no or invalid AWS credentials, missing IAM permission or
    model access. A setup problem on our side; retrying won't help."""

    kind = "access_error"


class LLMRefusal(LLMError):
    """The model refused, or a guardrail / content filter stopped it."""

    kind = "refusal"


class LLMTruncated(LLMError):
    """Output hit the token limit before it was complete."""

    kind = "truncated"


class LLMSchemaError(LLMError):
    """Output didn't validate against the schema, even after one retry."""

    kind = "schema_error"


class LLMLoopExhausted(LLMSchemaError):
    """A tool loop (`LLM.run_tools`) used every iteration without a valid final result,
    the forced last turn included."""

    kind = "loop_exhausted"
