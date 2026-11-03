import pytest

from app.config import Settings


def test_allowed_origins_parses_comma_separated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALLOWED_ORIGINS", "http://localhost:3000, https://careerpilot.vercel.app")

    settings = Settings(_env_file=None)

    assert settings.allowed_origins == [
        "http://localhost:3000",
        "https://careerpilot.vercel.app",
    ]


def test_secrets_are_not_exposed_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOYAGE_API_KEY", "pa-test-secret")

    settings = Settings(_env_file=None)

    assert "pa-test-secret" not in repr(settings)
    assert settings.voyage_api_key.get_secret_value() == "pa-test-secret"


def test_models_are_unset_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MODEL_MAIN", raising=False)
    monkeypatch.delenv("MODEL_JUDGE", raising=False)
    monkeypatch.delenv("MODEL_INTERVIEW", raising=False)

    settings = Settings(_env_file=None)

    assert settings.model_main == ""
    assert settings.model_judge == ""
    assert settings.model_interview == ""


def test_llm_limits_have_defaults_and_read_the_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_JD_CHARS", "2000")

    settings = Settings(_env_file=None)

    assert settings.max_jd_chars == 2000
    assert settings.llm_max_retries == 3
    assert settings.llm_timeout_s == 60.0
