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

    # Bedrock auth uses the standard AWS credential chain (env vars, profile or IAM role).
    aws_region: str = "us-east-1"
    voyage_api_key: SecretStr = SecretStr("")
    voyage_model: str = "voyage-3.5"
    voyage_base_url: str = "https://api.voyageai.com/v1"
    voyage_timeout_s: float = Field(default=30.0, gt=0)
    voyage_max_retries: int = Field(default=4, ge=0)
    # Undecided; chosen on D6 from testing. LLM code must check these are set before calling.
    model_main: str = ""
    model_judge: str = ""
    daily_cost_cap_usd: float = Field(default=5.0, ge=0)
    llm_timeout_s: float = Field(default=60.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=0)
    llm_max_output_tokens: int = Field(default=4096, gt=0)
    max_jd_chars: int = Field(default=15_000, gt=0)

    supabase_url: str = ""
    supabase_jwt_secret: SecretStr = SecretStr("")
    supabase_service_role_key: SecretStr = SecretStr("")

    # Stand-in for the authenticated user until Supabase JWT auth lands (D10); local only.
    dev_user_id: uuid.UUID = uuid.UUID("f9f73651-efc5-4776-a79a-e461f493780c")
    max_upload_bytes: int = Field(default=5 * 1024 * 1024, gt=0)

    sentry_dsn: str = ""
    allowed_origins: Annotated[list[str], NoDecode] = ["http://localhost:3000"]

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
