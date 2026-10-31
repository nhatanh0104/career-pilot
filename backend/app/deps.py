import uuid
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.auth import AuthUnavailable, InvalidToken, TokenVerifier, get_token_verifier
from app.config import Settings, get_settings

_bearer = HTTPBearer(auto_error=False)


def get_current_user_id(
    settings: Annotated[Settings, Depends(get_settings)],
    verifier: Annotated[TokenVerifier | None, Depends(get_token_verifier)],
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> uuid.UUID:
    """The user every query is scoped to: the `sub` of the Supabase access token.

    Without `SUPABASE_URL` a fixed dev user stands in, and only locally, so a deploy can't
    run unauthenticated.
    """
    if verifier is None:
        if settings.env != "local":
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "Authentication is not set up."
            )
        return settings.dev_user_id
    if credentials is None:
        raise _unauthorized("Sign in to continue.")
    try:
        return verifier.verify(credentials.credentials)
    except InvalidToken as exc:
        raise _unauthorized("Your session has expired. Sign in again.") from exc
    except AuthUnavailable as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Can't check sign-ins right now. Try again soon."
        ) from exc


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED, detail, headers={"WWW-Authenticate": "Bearer"}
    )
