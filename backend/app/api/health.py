from fastapi import APIRouter
from pydantic import BaseModel

from app.config import get_settings

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: str
    env: str


@router.get("/health")
def health() -> HealthResponse:
    # Liveness only for now; a DB check is added once the database layer exists (D2).
    return HealthResponse(status="ok", env=get_settings().env)
