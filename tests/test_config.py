"""Configuration parsing and readiness reporting."""

from __future__ import annotations

import pytest

from app.config import Settings
from tests.conftest import FAKE_TOKEN


def make(**overrides) -> Settings:
    base = {
        "bot_token": FAKE_TOKEN,
        "groq_api_key": "gsk_real_key",
        "anthropic_api_key": "sk-ant-api03-real",
        "owner_telegram_id": 1,
        "allowed_channel_id": -100123,
        "_env_file": None,
    }
    base.update(overrides)
    return Settings(**base)


def test_fully_configured_reports_nothing_missing():
    assert make().missing_required() == []


def test_empty_values_are_reported():
    settings = make(bot_token="", groq_api_key="", owner_telegram_id=0, allowed_channel_id=0)
    assert set(settings.missing_required()) == {
        "BOT_TOKEN",
        "GROQ_API_KEY",
        "OWNER_TELEGRAM_ID",
        "ALLOWED_CHANNEL_ID",
    }


def test_unedited_env_example_placeholders_count_as_missing():
    """Copying .env.example without editing must not look healthy."""
    settings = make(bot_token="123456789:AA...replace-me", groq_api_key="gsk_...replace-me")
    assert set(settings.missing_required()) == {"BOT_TOKEN", "GROQ_API_KEY"}


@pytest.mark.parametrize("key", ["", "sk-ant-oat01-subscription-token"])
def test_claude_key_must_be_an_api_key(key):
    assert make(anthropic_api_key=key).missing_required() == ["ANTHROPIC_API_KEY"]


def test_claude_key_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", " sk-ant-api03-env\n")
    assert Settings(_env_file=None).anthropic_api_key == "sk-ant-api03-env"


def test_variables_of_the_openrouter_version_are_harmless(monkeypatch):
    """They stay on Render after the upgrade and must not break or redirect it."""
    for name, value in {
        "TEXT_PROVIDER": "openrouter",
        "TRANSCRIPTION_PROVIDER": "groq",
        "SEMANTIC_PIPELINE_ENABLED": "true",
        "OPENROUTER_PRIMARY_MODEL": "openrouter/free",
        "OPENROUTER_ALLOW_PAID": "true",
        "QUALITY_AUDITOR": "auto",
        "CLAUDE_MODEL": "claude-sonnet-5",
        "EXTRACTION_WINDOW_MINUTES": "12",
    }.items():
        monkeypatch.setenv(name, value)
    settings = make()
    assert settings.missing_required() == []
    assert settings.anthropic_model == "claude-opus-5-6"


def test_allowed_user_ids_parses_separators_and_includes_the_owner():
    settings = make(owner_telegram_id=111, allowed_user_ids="222, 333 444")
    assert settings.allowed_user_ids == frozenset({111, 222, 333, 444})


def test_allowed_user_ids_defaults_to_just_the_owner():
    assert make(owner_telegram_id=777, allowed_user_ids="").allowed_user_ids == frozenset({777})


def test_webhook_path_always_has_a_leading_slash():
    assert make(webhook_path="hook").webhook_path == "/hook"


def test_webhook_url_is_built_from_the_public_base_url():
    settings = make(public_base_url="https://x.onrender.com/", webhook_path="/tg")
    assert settings.webhook_url == "https://x.onrender.com/tg"
    assert make(public_base_url="").webhook_url == ""


def test_derived_byte_and_second_limits():
    settings = make(max_stt_upload_mb=24.0, audio_chunk_minutes=10.0)
    assert settings.max_stt_upload_bytes == 24 * 1024 * 1024
    assert settings.audio_chunk_seconds == 600.0
