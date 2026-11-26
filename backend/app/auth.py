"""Supabase access-token verification.

Supabase signs tokens with asymmetric keys (ES256 by default, RS256 also possible) and
publishes the public keys at `<project>/auth/v1/.well-known/jwks.json`, so verifying needs no
shared secret. `PyJWKClient` caches the key set and refetches it on an unknown `kid`, which
covers key rotation.
"""

import uuid
from collections.abc import Callable
from functools import lru_cache
from typing import Annotated, Any

import jwt
from fastapi import Depends

from app.config import Settings, get_settings

# Asymmetric only: an HS256 token "signed" with the public key must never verify.
ALGORITHMS = ["ES256", "RS256"]

# Token → the public key to verify it with.
KeyResolver = Callable[[str], Any]


class InvalidToken(Exception):
    """The token is missing, malformed, expired or not meant for this API (→ 401)."""


class AuthUnavailable(Exception):
    """The signing keys couldn't be fetched, so no token can be checked (→ 503)."""


class TokenVerifier:
    def __init__(
        self, *, issuer: str, audience: str, leeway_s: int, resolve_key: KeyResolver
    ) -> None:
        self.issuer = issuer
        self.audience = audience
        self.leeway_s = leeway_s
        self._resolve_key = resolve_key

    def verify(self, token: str) -> uuid.UUID:
        """The user id (`sub`) of a valid access token."""
        try:
            key = self._resolve_key(token)
        except jwt.PyJWKClientConnectionError as exc:
            raise AuthUnavailable("Can't fetch the token signing keys.") from exc
        except (jwt.PyJWKClientError, jwt.InvalidTokenError) as exc:
            # Unknown `kid` (after a refetch) or a header that doesn't parse.
            raise InvalidToken(str(exc)) from exc
        try:
            claims = jwt.decode(
                token,
                key,
                algorithms=ALGORITHMS,
                audience=self.audience,
                issuer=self.issuer,
                leeway=self.leeway_s,
                options={"require": ["exp", "sub", "aud", "iss"]},
            )
        except jwt.InvalidTokenError as exc:
            raise InvalidToken(str(exc)) from exc
        # Supabase also issues `anon` / `service_role` tokens; only signed-in users get through.
        if claims.get("role") != "authenticated":
            raise InvalidToken("Not a user token.")
        # Anonymous sign-ins are off in the dashboard; refuse them here too, since they're
        # `authenticated` tokens without an account behind them.
        if claims.get("is_anonymous") is True:
            raise InvalidToken("Anonymous sessions can't use the API.")
        try:
            return uuid.UUID(claims["sub"])
        except (ValueError, TypeError, AttributeError) as exc:
            raise InvalidToken("The token's subject is not a user id.") from exc


def _jwks_resolver(jwks_url: str, cache_s: int) -> KeyResolver:
    client = jwt.PyJWKClient(jwks_url, cache_jwk_set=True, lifespan=cache_s, timeout=5)
    return lambda token: client.get_signing_key_from_jwt(token).key


@lru_cache
def _build_verifier(supabase_url: str, audience: str, leeway_s: int, cache_s: int) -> TokenVerifier:
    # Cached per configuration, so the JWKS cache outlives a request.
    base = supabase_url.rstrip("/") + "/auth/v1"
    return TokenVerifier(
        issuer=base,
        audience=audience,
        leeway_s=leeway_s,
        resolve_key=_jwks_resolver(base + "/.well-known/jwks.json", cache_s),
    )


def get_token_verifier(
    settings: Annotated[Settings, Depends(get_settings)],
) -> TokenVerifier | None:
    """FastAPI dependency: `None` when Supabase isn't configured (local dev user)."""
    if not settings.supabase_url:
        return None
    return _build_verifier(
        settings.supabase_url, settings.jwt_audience, settings.jwt_leeway_s, settings.jwks_cache_s
    )
