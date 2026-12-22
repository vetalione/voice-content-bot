"""Composition root.

Everything is wired here and nowhere else, so swapping an implementation (for
example a Postgres-backed :class:`DedupeStore`, or a different transcriber) is a
one-line change and does not touch the pipeline or the handlers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from aiogram import Bot, Dispatcher

from app.agents.draft_writers import ReelsWriter, ThreadsWriter
from app.agents.recording_editor import RecordingEditor
from app.config import Settings
from app.models.media import JobRequest
from app.services.anthropic_client import ClaudeClient
from app.services.audio import AudioProcessor
from app.services.checkpoints import build_store
from app.services.dedupe import DedupeStore, TTLDedupeStore
from app.services.groq_client import GroqClient
from app.services.jobs import JobRunner
from app.services.model_preferences import ModelPreferences
from app.services.pipeline import ContentPipeline
from app.services.processor import RecordingProcessor
from app.services.prompts import PromptLibrary
from app.services.transcription import GroqTranscriber
from app.telegram.delivery import TelegramDelivery, build_bot
from app.telegram.downloader import TelegramFileDownloader
from app.telegram.handlers import JobSubmitter, build_router
from app.telegram.webhook import sync_webhook_updates

logger = logging.getLogger(__name__)


@dataclass
class Container:
    settings: Settings
    bot: Bot
    dispatcher: Dispatcher
    runner: JobRunner
    dedupe: DedupeStore
    groq: GroqClient
    claude: ClaudeClient
    audio: AudioProcessor
    pipeline: ContentPipeline
    processor: RecordingProcessor
    delivery: TelegramDelivery
    prompts: PromptLibrary
    preferences: ModelPreferences

    async def startup(self) -> None:
        await self.runner.start()
        await sync_webhook_updates(self.bot, self.settings)

    async def shutdown(self) -> None:
        await self.runner.stop()
        await self.claude.aclose()
        await self.groq.aclose()
        await self.bot.session.close()
        await self.pipeline.checkpoints.aclose()


def build_container(settings: Settings) -> Container:
    missing = settings.missing_required()
    if missing:
        # Not fatal: /health must still answer so a misconfigured Render deploy
        # is debuggable instead of crash-looping.
        logger.error("Missing required environment variables: %s", ", ".join(missing))

    bot = build_bot(settings)
    delivery = TelegramDelivery(bot, settings)
    groq = GroqClient(settings)
    claude = ClaudeClient(settings)
    prompts = PromptLibrary(settings.prompts_dir)
    audio = AudioProcessor(settings)
    downloader = TelegramFileDownloader(bot, settings)
    transcriber = GroqTranscriber(groq, settings)
    checkpoints = build_store(settings)

    def build_pipeline(job_settings: Settings, job_claude: ClaudeClient) -> ContentPipeline:
        return ContentPipeline(
            settings=job_settings,
            downloader=downloader,
            audio=audio,
            transcriber=transcriber,
            editor=RecordingEditor(job_claude, prompts, job_settings),
            threads_writer=ThreadsWriter(job_claude, prompts, job_settings),
            reels_writer=ReelsWriter(job_claude, prompts, job_settings),
            delivery=delivery,
            checkpoint_store=checkpoints,
        )

    pipeline = build_pipeline(settings, claude)
    dedupe = TTLDedupeStore(
        ttl_seconds=settings.dedupe_ttl_seconds,
        max_entries=settings.dedupe_max_entries,
    )
    runner = JobRunner(concurrency=settings.job_concurrency, queue_size=settings.job_queue_size)
    processor = RecordingProcessor(settings, pipeline, delivery, dedupe)
    preferences = ModelPreferences(settings, checkpoints)

    async def process_selected(request: JobRequest, selected: Settings) -> None:
        # Own client and stages per accepted job: menu changes never touch work
        # in flight. Storage, Telegram and transcription are shared.
        job_claude = ClaudeClient(selected)
        try:
            job_pipeline = build_pipeline(selected, job_claude)
            await RecordingProcessor(selected, job_pipeline, delivery, dedupe).process(request)
        finally:
            await job_claude.aclose()

    submitter = JobSubmitter(
        settings, runner, processor, dedupe, delivery, preferences, process_selected
    )

    dispatcher = Dispatcher()
    dispatcher.include_router(build_router(settings, submitter, runner, preferences))

    logger.info(
        "Container ready (channel=%s owner=%s allowed_users=%s ffmpeg=%s model=%s)",
        settings.allowed_channel_id,
        settings.owner_telegram_id,
        sorted(settings.allowed_user_ids),
        audio.ffmpeg_available,
        settings.anthropic_model,
    )
    return Container(
        settings=settings,
        bot=bot,
        dispatcher=dispatcher,
        runner=runner,
        dedupe=dedupe,
        groq=groq,
        claude=claude,
        audio=audio,
        pipeline=pipeline,
        processor=processor,
        delivery=delivery,
        prompts=prompts,
        preferences=preferences,
    )
