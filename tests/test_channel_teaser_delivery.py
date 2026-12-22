"""From a Telegram update to what subscribers see under the voice message."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot, Dispatcher
from aiogram.exceptions import TelegramBadRequest
from aiogram.methods import SendMessage

from app.agents.recording_editor import ChapterMark, RecordingAnalysis
from app.services.dedupe import TTLDedupeStore
from app.services.jobs import JobRunner
from app.services.processor import RecordingProcessor
from app.telegram.delivery import TelegramDelivery
from app.telegram.handlers import JobSubmitter, build_router
from tests.conftest import (
    CHANNEL_ID,
    OWNER_ID,
    FakeAudioProcessor,
    FakeClaude,
    FakeTranscriber,
    channel_post_update,
    private_message_update,
    voice_payload,
)
from tests.test_pipeline import build_pipeline


@pytest.mark.parametrize("mode", ["channel", "private"])
async def test_half_hour_voice_gets_one_reply_with_timecodes_to_the_end(
    settings, offline_bot, monkeypatch, half_hour_transcript, mode
):
    sent = []

    async def fake_call(self, method, request_timeout=None):
        sent.append(method)
        return SimpleNamespace(message_id=800)

    monkeypatch.setattr(Bot, "__call__", fake_call)
    delivery = TelegramDelivery(offline_bot.bot, settings)
    lines = [1, 3, 5, 7, 9, 11, 100, 200, 295]
    claude = FakeClaude(
        RecordingAnalysis(
            chapters=[ChapterMark(start_line=line, title=f"Тема {line}") for line in lines],
            ideas=[],
            teaser="Тизер о важных идеях записи.",
        )
    )
    pipeline, _, _ = build_pipeline(
        settings,
        claude=claude,
        delivery=delivery,
        audio=FakeAudioProcessor(duration=1800.0),
        transcriber=FakeTranscriber(segments=half_hour_transcript.segments),
    )
    dedupe = TTLDedupeStore()
    processor = RecordingProcessor(settings, pipeline, delivery, dedupe)
    runner = JobRunner(concurrency=1, queue_size=2)
    submitter = JobSubmitter(settings, runner, processor, dedupe, delivery)
    dispatcher = Dispatcher()
    dispatcher.include_router(build_router(settings, submitter, runner))
    update = (
        channel_post_update(message_id=501, media=voice_payload(1800))
        if mode == "channel"
        else private_message_update(user_id=OWNER_ID, message_id=501, media=voice_payload(1800))
    )
    await dispatcher.feed_update(offline_bot.bot, update)
    await runner.start()
    try:
        assert await runner.drain(timeout=5)
    finally:
        await runner.stop()
    assert runner.stats.failed == 0

    public = [m for m in sent if isinstance(m, SendMessage) and m.chat_id == CHANNEL_ID]
    if mode == "private":
        assert public == []
        return
    assert len(public) == 1, "timecodes are clickable only inside the reply itself"
    message = public[0]
    assert message.reply_parameters.message_id == 501
    assert message.reply_parameters.allow_sending_without_reply is False
    assert message.text.startswith("Тизер о важных идеях записи.\n\n00:00 — Тема 1\n")
    # Lines 3, 7 and 11 start 12 s after the previous topic and are merged into it.
    assert message.text.endswith("09:54 — Тема 100\n19:54 — Тема 200\n29:24 — Тема 295")
    assert "Threads" not in message.text and "Reels" not in message.text


async def test_missing_source_never_falls_back_to_standalone_channel_post(settings):
    method = SendMessage(chat_id=CHANNEL_ID, text="Тизер")
    bot = SimpleNamespace(
        send_message=AsyncMock(
            side_effect=TelegramBadRequest(method=method, message="message to be replied not found")
        )
    )
    with pytest.raises(TelegramBadRequest):
        await TelegramDelivery(bot, settings).publish_to_channel("Тизер", reply_to_message_id=501)
    assert bot.send_message.await_count == 1
    assert (
        bot.send_message.call_args.kwargs["reply_parameters"].allow_sending_without_reply is False
    )
