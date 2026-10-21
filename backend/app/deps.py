import uuid
from typing import Annotated

from fastapi import Depends, HTTPException, status

from app.config import Settings, get_settings


def get_current_user_id(settings: Annotated[Settings, Depends(get_settings)]) -> uuid.UUID:
    """The user every query is scoped to.

    TODO(D10): replace with Supabase JWT verification (via JWKS) and return the token's `sub`.
    Until then a fixed dev user stands in, and only locally, so a deploy can't run unauthenticated.
    """
    if settings.env != "local":
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Authentication is not set up.")
    return settings.dev_user_id
