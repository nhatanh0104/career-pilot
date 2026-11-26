import uuid

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from app.config import Settings
from app.deps import get_verified_user_id
from tests.auth_fakes import SUPABASE_URL, make_token, make_verifier


def _bearer(token: str) -> HTTPAuthorizationCredentials:
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)


def test_dev_user_is_used_locally_without_supabase() -> None:
    settings = Settings(_env_file=None, env="local", supabase_url="")

    assert get_verified_user_id(settings, None, None) == settings.dev_user_id


def test_dev_user_is_refused_outside_local() -> None:
    with pytest.raises(HTTPException) as error:
        get_verified_user_id(
            Settings(_env_file=None, env="production", supabase_url=""), None, None
        )

    assert error.value.status_code == 503


@pytest.mark.parametrize("env", ["local", "production"])
def test_token_subject_is_the_user(env: str) -> None:
    settings = Settings(_env_file=None, env=env, supabase_url=SUPABASE_URL)
    user = uuid.uuid4()

    assert get_verified_user_id(settings, make_verifier(), _bearer(make_token(user))) == user


@pytest.mark.parametrize("env", ["local", "production"])
def test_missing_token_is_401_once_supabase_is_set(env: str) -> None:
    settings = Settings(_env_file=None, env=env, supabase_url=SUPABASE_URL)

    with pytest.raises(HTTPException) as error:
        get_verified_user_id(settings, make_verifier(), None)

    assert error.value.status_code == 401
    assert error.value.headers == {"WWW-Authenticate": "Bearer"}


def test_invalid_token_is_401() -> None:
    settings = Settings(_env_file=None, env="production", supabase_url=SUPABASE_URL)

    with pytest.raises(HTTPException) as error:
        get_verified_user_id(settings, make_verifier(), _bearer("not.a.jwt"))

    assert error.value.status_code == 401
