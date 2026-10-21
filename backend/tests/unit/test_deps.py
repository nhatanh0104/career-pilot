import pytest
from fastapi import HTTPException

from app.config import Settings
from app.deps import get_current_user_id


def test_dev_user_is_used_locally() -> None:
    settings = Settings(_env_file=None, env="local")

    assert get_current_user_id(settings) == settings.dev_user_id


def test_dev_user_is_refused_outside_local() -> None:
    with pytest.raises(HTTPException) as error:
        get_current_user_id(Settings(_env_file=None, env="production"))

    assert error.value.status_code == 503
