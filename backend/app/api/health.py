import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_db

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: str
    env: str


@router.get("/health")
def health() -> HealthResponse:
    """Liveness: the process is up. Doesn't touch the database (Render polls it)."""
    return HealthResponse(status="ok", env=get_settings().env)


@router.get("/health/db")
def health_db(session: Annotated[Session, Depends(get_db)]) -> HealthResponse:
    """Runs one query. A daily GitHub Actions job calls it (`.github/workflows/keepalive.yml`)
    so the free Supabase project never sees a week without database activity and pauses.
    503 when the database can't be reached."""
    try:
        session.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        logger.warning("health/db: %s", exc.__class__.__name__)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Database unavailable.") from exc
    return HealthResponse(status="ok", env=get_settings().env)
