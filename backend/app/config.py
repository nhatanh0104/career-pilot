import uuid
from functools import lru_cache
from typing import Annotated

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """App settings, read from the environment (and `.env` locally).

    Secrets default to empty so the app boots for `/health` and tests; features
    that need a key must check for it before use.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    env: str = "local"
    log_level: str = "INFO"

    database_url: str = "postgresql+psycopg://careerpilot:careerpilot@localhost:5432/careerpilot"
    # Supabase's session pooler caps clients per user (~15 on the free tier).
    db_pool_size: int = Field(default=5, gt=0)
    db_max_overflow: int = Field(default=2, ge=0)

    # Bedrock auth uses the standard AWS credential chain (env vars, profile or IAM role).
    aws_region: str = "us-east-1"
    voyage_api_key: SecretStr = SecretStr("")
    voyage_model: str = "voyage-3.5"
    voyage_base_url: str = "https://api.voyageai.com/v1"
    # Scripts, evals and `make embed` can wait out a slow Voyage.
    voyage_timeout_s: float = Field(default=30.0, gt=0)
    voyage_max_retries: int = Field(default=4, ge=0)
    # API requests (upload, analyze, search, generation) give up sooner and degrade instead:
    # 3 tries of 10 s ≈ 32 s worst case. A 1-token query normally answers in ~0.2 s; on
    # 2026-11-26 Voyage stalled for ~9 min and 5 tries of 30 s held an analysis for 2.5 min.
    voyage_request_timeout_s: float = Field(default=10.0, gt=0)
    voyage_request_max_retries: int = Field(default=2, ge=0)
    # Undecided; chosen on D6 from testing. LLM code must check these are set before calling.
    model_main: str = ""
    model_judge: str = ""
    # Interview questions (empty → MODEL_MAIN). Chosen from evals/interview.py: Nova Lite
    # wrote generic questions and asked about gaps as if they were experience.
    model_interview: str = ""
    # Answer evaluation (the coach's tool loop; empty → MODEL_INTERVIEW → MODEL_MAIN).
    model_coach: str = ""
    daily_cost_cap_usd: float = Field(default=5.0, ge=0)
    # Per signed-in user, from `llm_calls` too (survives restarts, unlike the rate limits).
    # None → no per-user cap (evals and scripts; the global cap still applies).
    user_daily_cost_cap_usd: float | None = Field(default=0.25, ge=0)
    # Accounts younger than `new_user_days` (by `app_users.created_at`) get this lower cap
    # instead. None → no separate new-user tier.
    new_user_daily_cost_cap_usd: float | None = Field(default=0.10, ge=0)
    new_user_days: int = Field(default=7, ge=0)
    # Today's spend of all signed-in users outside `trusted_user_ids`, so self-serve accounts
    # can't use up the budget of the owner and the demo account. None → no pool cap.
    public_daily_cost_cap_usd: float | None = Field(default=3.0, ge=0)
    # Owner + demo account: skip the new-user tier, the public pool and the sign-up limit.
    trusted_user_ids: Annotated[list[uuid.UUID], NoDecode] = []
    # New accounts registered (first API request) per rolling 24 h; over it → 403.
    max_new_users_per_day: int = Field(default=25, ge=0)
    llm_timeout_s: float = Field(default=60.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=0)
    llm_max_output_tokens: int = Field(default=4096, gt=0)
    max_jd_chars: int = Field(default=15_000, gt=0)
    # Per-user request limits (`app/ratelimit.py`); in memory, so they reset on restart.
    rate_limits_enabled: bool = True

    # Set → every request needs a Supabase access token, verified against the project's JWKS
    # (asymmetric signing keys, so no shared secret). Empty → `dev_user_id`, and only locally.
    supabase_url: str = ""
    jwt_audience: str = "authenticated"
    jwks_cache_s: int = Field(default=600, gt=0)
    jwt_leeway_s: int = Field(default=30, ge=0)
    # Secret API key (`sb_secret_…`), used only to delete auth users on account deletion.
    supabase_secret_key: SecretStr = SecretStr("")
    supabase_admin_timeout_s: float = Field(default=10.0, gt=0)

    # Stand-in for the authenticated user when `supabase_url` is empty; local only.
    dev_user_id: uuid.UUID = uuid.UUID("f9f73651-efc5-4776-a79a-e461f493780c")
    max_upload_bytes: int = Field(default=5 * 1024 * 1024, gt=0)
    # Limits for uploads through the API (scripts and evals don't apply them).
    max_document_chars: int = Field(default=100_000, gt=0)
    max_chunks_per_document: int = Field(default=300, gt=0)
    max_documents_per_user: int = Field(default=20, gt=0)
    max_jobs_per_user: int = Field(default=200, gt=0)
    # JSON request bodies (uploads are checked against `max_upload_bytes` instead).
    max_json_body_bytes: int = Field(default=1024 * 1024, gt=0)

    sentry_dsn: str = ""
    sentry_traces_sample_rate: float = Field(default=0.1, ge=0, le=1)
    allowed_origins: Annotated[list[str], NoDecode] = ["http://localhost:3000"]

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("trusted_user_ids", mode="before")
    @classmethod
    def _split_user_ids(cls, value: object) -> object:
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
