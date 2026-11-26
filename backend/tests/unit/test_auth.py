import base64
import hashlib
import hmac
import json
import time
import uuid

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from app.auth import AuthUnavailable, InvalidToken, get_token_verifier
from app.config import Settings
from tests.auth_fakes import ISSUER, PUBLIC_KEY, SUPABASE_URL, make_token, make_verifier

USER = uuid.UUID("0b6d2a56-7a0e-4a52-9f43-2d2f8a6f1c11")


def test_valid_token_returns_its_subject() -> None:
    assert make_verifier().verify(make_token(USER)) == USER


@pytest.mark.parametrize(
    "claims",
    [
        pytest.param({"exp": int(time.time()) - 10}, id="expired"),
        pytest.param({"nbf": int(time.time()) + 600}, id="not-yet-valid"),
        pytest.param({"aud": "someone-else"}, id="wrong-audience"),
        pytest.param({"iss": "https://evil.supabase.co/auth/v1"}, id="wrong-issuer"),
        pytest.param({"role": "anon"}, id="anon-role"),
        pytest.param({"role": "service_role"}, id="service-role"),
        pytest.param({"role": None}, id="no-role"),
        pytest.param({"is_anonymous": True}, id="anonymous"),
        pytest.param({"sub": None}, id="no-subject"),
        pytest.param({"sub": "not-a-uuid"}, id="subject-not-a-uuid"),
        pytest.param({"exp": None}, id="no-expiry"),
    ],
)
def test_bad_claims_are_rejected(claims: dict) -> None:
    with pytest.raises(InvalidToken):
        make_verifier().verify(make_token(USER, **claims))


def test_token_signed_by_another_key_is_rejected() -> None:
    other = ec.generate_private_key(ec.SECP256R1())
    token = jwt.encode(_claims(), other, algorithm="ES256")

    with pytest.raises(InvalidToken):
        make_verifier().verify(token)


def test_hs256_token_using_the_public_key_as_secret_is_rejected() -> None:
    # Algorithm confusion: an attacker "signs" with the (public) verification key.
    public_pem = PUBLIC_KEY.public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    header = _b64({"alg": "HS256", "typ": "JWT"})
    payload = _b64(_claims())
    signature = hmac.new(public_pem, f"{header}.{payload}".encode(), hashlib.sha256).digest()
    token = f"{header}.{payload}.{base64.urlsafe_b64encode(signature).rstrip(b'=').decode()}"

    with pytest.raises(InvalidToken):
        make_verifier().verify(token)


def test_unsigned_token_is_rejected() -> None:
    token = f"{_b64({'alg': 'none', 'typ': 'JWT'})}.{_b64(_claims())}."

    with pytest.raises(InvalidToken):
        make_verifier().verify(token)


def test_garbage_is_rejected() -> None:
    with pytest.raises(InvalidToken):
        make_verifier().verify("not.a.jwt")


def test_unknown_key_id_is_rejected() -> None:
    def resolve(token: str):
        raise jwt.PyJWKClientError('Unable to find a signing key that matches: "x"')

    with pytest.raises(InvalidToken):
        make_verifier(resolve).verify(make_token(USER))


def test_unreachable_jwks_means_auth_is_unavailable() -> None:
    def resolve(token: str):
        raise jwt.PyJWKClientConnectionError("Fail to fetch data from the url")

    with pytest.raises(AuthUnavailable):
        make_verifier(resolve).verify(make_token(USER))


def test_verifier_is_off_without_supabase_url() -> None:
    assert get_token_verifier(Settings(_env_file=None, supabase_url="")) is None


def test_verifier_uses_the_project_issuer_and_is_cached() -> None:
    settings = Settings(_env_file=None, supabase_url=SUPABASE_URL + "/")

    verifier = get_token_verifier(settings)

    assert verifier is not None
    assert verifier.issuer == ISSUER
    assert get_token_verifier(Settings(_env_file=None, supabase_url=SUPABASE_URL + "/")) is verifier


def _claims() -> dict:
    return {
        "sub": str(USER),
        "aud": "authenticated",
        "iss": ISSUER,
        "role": "authenticated",
        "exp": int(time.time()) + 60,
    }


def _b64(data: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()
