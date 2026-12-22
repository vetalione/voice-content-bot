"""Choosing the Claude model in Telegram."""

from __future__ import annotations

import asyncio

import pytest
from aiogram import Dispatcher
from aiogram.methods import AnswerCallbackQuery, SendMessage
from aiogram.types import Update

from app.services.checkpoints import CheckpointError, NullStore, SQLiteStore
from app.services.claude_models import CLAUDE_MODELS
from app.services.model_preferences import ModelPreferences
from app.telegram.handlers import JobSubmitter, build_router
from app.telegram.settings_menu import menu
from tests.conftest import ALLOWED_USER_ID, OWNER_ID, private_message_update, voice_payload

OPUS, SONNET, HAIKU = (model.id for model in CLAUDE_MODELS)


@pytest.fixture
def preferences(settings, tmp_path) -> ModelPreferences:
    return ModelPreferences(settings, SQLiteStore(tmp_path / "db.sqlite"))


def press(data: str, user_id: int = OWNER_ID) -> Update:
    return Update.model_validate(
        {
            "update_id": 9,
            "callback_query": {
                "id": "q1",
                "from": {"id": user_id, "is_bot": False, "first_name": "X"},
                "chat_instance": "c",
                "data": data,
                "message": {
                    "message_id": 5,
                    "date": 1_757_000_000,
                    "chat": {"id": user_id, "type": "private", "first_name": "X"},
                    "text": "menu",
                },
            },
        }
    )


@pytest.fixture
def dispatcher(preferences, wiring) -> Dispatcher:
    result = Dispatcher()
    result.include_router(
        build_router(preferences.settings, wiring.submitter, wiring.runner, preferences)
    )
    return result


async def test_choice_is_saved_and_changes_only_the_model(preferences):
    assert await preferences.current() == OPUS
    await preferences.select(SONNET)
    snapshot = await preferences.snapshot()
    assert snapshot.anthropic_model == SONNET
    assert snapshot.model_dump(exclude={"anthropic_model"}) == preferences.settings.model_dump(
        exclude={"anthropic_model"}
    )


async def test_saved_openrouter_choice_is_ignored(preferences):
    """The old menu left {"mode": "free"} in the same store."""
    await preferences.store.put(
        f"owner-settings:{OWNER_ID}", "text-model", {"mode": "free", "model": "openrouter/free"}
    )
    assert await preferences.current() == OPUS


async def test_unknown_model_and_missing_storage_are_refused(preferences, settings):
    with pytest.raises(ValueError):
        await preferences.select("gpt-oss")
    with pytest.raises(CheckpointError):
        await ModelPreferences(settings, NullStore()).select(SONNET)


async def test_menu_marks_the_current_model(preferences):
    await preferences.select(HAIKU)
    text, keyboard = await menu(preferences)
    buttons = [row[0] for row in keyboard.inline_keyboard]
    assert "Haiku 5.5" in text
    assert [button.text.startswith("✓") for button in buttons] == [False, False, True]
    assert all(len(button.callback_data.encode()) <= 64 for button in buttons)


async def test_owner_switches_the_model_with_a_button(preferences, dispatcher, offline_bot):
    await dispatcher.feed_update(offline_bot.bot, press(f"claude:{SONNET}"))
    assert await preferences.current() == SONNET
    assert any(
        isinstance(method, SendMessage) and "Sonnet 5.6" in method.text
        for method in offline_bot.sent
    )


async def test_other_users_cannot_switch_the_model(preferences, dispatcher, offline_bot):
    await dispatcher.feed_update(offline_bot.bot, press(f"claude:{SONNET}", ALLOWED_USER_ID))
    await dispatcher.feed_update(
        offline_bot.bot, private_message_update(user_id=ALLOWED_USER_ID, text="/settings")
    )
    assert await preferences.current() == OPUS
    assert not any(isinstance(m, SendMessage) and m.reply_markup for m in offline_bot.sent)


async def test_button_of_the_old_menu_points_to_the_new_one(preferences, dispatcher, offline_bot):
    await dispatcher.feed_update(offline_bot.bot, press("model:auto"))
    (answer,) = [m for m in offline_bot.sent if isinstance(m, AnswerCallbackQuery)]
    assert "/settings" in answer.text
    assert await preferences.current() == OPUS


async def test_queued_and_running_jobs_keep_their_model(preferences, wiring, offline_bot):
    seen: list[str] = []
    entered, finish = asyncio.Event(), asyncio.Event()

    async def process(request, selected):
        seen.append(selected.anthropic_model)
        if len(seen) == 1:
            entered.set()
            await finish.wait()

    submitter = JobSubmitter(
        preferences.settings,
        wiring.runner,
        wiring.processor,
        wiring.dedupe,
        wiring.delivery,
        preferences,
        process,
    )
    dispatcher = Dispatcher()
    dispatcher.include_router(
        build_router(preferences.settings, submitter, wiring.runner, preferences)
    )

    async def send_voice(message_id: int) -> None:
        await dispatcher.feed_update(
            offline_bot.bot,
            private_message_update(user_id=OWNER_ID, media=voice_payload(), message_id=message_id),
        )

    await send_voice(101)
    await preferences.select(SONNET)
    await send_voice(102)
    await wiring.runner.start()
    try:
        await asyncio.wait_for(entered.wait(), 2)
        await preferences.select(HAIKU)
        finish.set()
        assert await wiring.runner.drain(timeout=5)
    finally:
        finish.set()
        await wiring.runner.stop()
    assert seen == [OPUS, SONNET]
