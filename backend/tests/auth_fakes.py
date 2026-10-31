"""Locally signed Supabase-style access tokens, so auth tests need no network."""

import time
import uuid
from typing import Any

import jwt
from cryptography.hazmat.primitives.asymmetric import ec

from app.auth import TokenVerifier

SUPABASE_URL = "https://test-project.supabase.co"
ISSUER = f"{SUPABASE_URL}/auth/v1"
KID = "test-key"

_private_key = ec.generate_private_key(ec.SECP256R1())
PUBLIC_KEY = _private_key.public_key()


def make_token(user_id: uuid.UUID | str, **overrides: Any) -> str:
    """An ES256 token like Supabase's; `overrides` replace claims (None removes one)."""
    now = int(time.time())
    claims: dict[str, Any] = {
        "sub": str(user_id),
        "aud": "authenticated",
        "iss": ISSUER,
        "role": "authenticated",
        "iat": now,
        "exp": now + 3600,
    }
    for name, value in overrides.items():
        if value is None:
            claims.pop(name, None)
        else:
            claims[name] = value
    return jwt.encode(claims, _private_key, algorithm="ES256", headers={"kid": KID})


def make_verifier(resolve_key=lambda token: PUBLIC_KEY) -> TokenVerifier:
    return TokenVerifier(
        issuer=ISSUER, audience="authenticated", leeway_s=0, resolve_key=resolve_key
    )
