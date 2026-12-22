"""The shared processing pipeline.

Channel mode and private mode run the *same* code path: download, prepare,
transcribe, read the whole transcript, publish the teaser, write the private
drafts. The only difference is a single guard: :attr:`JobRequest.may_publish`.
That is what makes the private mode a real test of production behaviour rather
than a parallel implementation.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

from app.agents.draft_writers import ReelsWriter, ThreadsWriter
from app.agents.recording_editor import RecordingEditor
from app.config import Settings
from app.models.content import PipelineResult
from app.models.media import JobRequest, RecordingMetadata
from app.models.transcript import ChunkTranscript, Transcript
from app.services.audio import AudioProcessor
from app.services.checkpoints import (
    active_checkpoint,
    build_store,
    checkpoint_scope,
    fingerprint,
    recording_id,
)
from app.services.transcript_merge import merge_chunk_transcripts
from app.services.transcription import Transcriber
from app.services.usage import recording_usage
from app.telegram.delivery import DeliveryGateway
from app.telegram.downloader import FileDownloader
from app.utils.tempfiles import workspace

logger = logging.getLogger(__name__)


class EmptyTranscriptError(RuntimeError):
    """Transcription produced no usable text."""


class ContentPipeline:
    """Orchestrates one recording end to end."""

    def __init__(
        self,
        settings: Settings,
        downloader: FileDownloader,
        audio: AudioProcessor,
        transcriber: Transcriber,
        editor: RecordingEditor,
        threads_writer: ThreadsWriter,
        reels_writer: ReelsWriter,
        delivery: DeliveryGateway,
        checkpoint_store=None,
    ) -> None:
        self._settings = settings
        self._downloader = downloader
        self._audio = audio
        self._transcriber = transcriber
        self._editor = editor
        self._threads_writer = threads_writer
        self._reels_writer = reels_writer
        self._delivery = delivery
        self.checkpoints = checkpoint_store or build_store(settings)

    # ------------------------------------------------------------------- stages
    async def transcribe(
        self, source: Path, workdir: Path, reported_duration: float | None
    ) -> tuple[Transcript, int]:
        """Prepare the audio, transcribe every chunk, merge into one transcript."""
        prepared = await self._audio.prepare(source, workdir, reported_duration=reported_duration)
        chunk_transcripts: list[ChunkTranscript] = []
        for chunk in prepared.chunks:
            logger.info(
                "Transcribing chunk %s/%s at +%.0fs",
                chunk.index + 1,
                prepared.chunk_count,
                chunk.offset_seconds,
            )
            scope = active_checkpoint.get()
            key = "stt_chunk:" + fingerprint(
                [
                    chunk.index,
                    chunk.offset_seconds,
                    self._settings.groq_whisper_model,
                    self._settings.transcript_language,
                    self._settings.audio_chunk_minutes,
                    self._settings.audio_chunk_overlap_seconds,
                    self._settings.audio_target_codec,
                ]
            )
            cached = await scope[0].get(scope[1], key) if scope else None
            if cached:
                part = ChunkTranscript.model_validate(cached)
            else:
                part = await self._transcriber.transcribe_chunk(chunk)
                if scope:
                    await scope[0].put(scope[1], key, part.model_dump(mode="json"))
            chunk_transcripts.append(part)

        transcript = merge_chunk_transcripts(chunk_transcripts)
        if not transcript.duration and prepared.duration:
            transcript.duration = prepared.duration
        if not transcript.text.strip():
            raise EmptyTranscriptError(
                "Groq returned an empty transcript — the recording may be silent "
                "or in an unsupported format."
            )
        logger.info(
            "Transcript ready: %s words, %s segments, %.0fs",
            transcript.word_count,
            len(transcript.segments),
            transcript.duration,
        )
        return transcript, prepared.chunk_count

    async def analyse(
        self, request: JobRequest, transcript: Transcript, chunks: int
    ) -> PipelineResult:
        """Read the whole recording once: teaser, timecodes and ideas."""
        brief = await self._editor.read(transcript)
        return PipelineResult(
            metadata=RecordingMetadata(
                mode=request.mode,
                source_chat_id=request.chat_id,
                source_message_id=request.message_id,
                chat_title=request.chat_title,
                posted_at=request.posted_at,
                duration_seconds=transcript.duration,
                detected_language=transcript.language,
                transcript_chars=len(transcript.text),
                transcript_words=transcript.word_count,
                chunks=chunks,
                forwarded=request.forwarded,
                kind=request.media.kind.value,
            ),
            teaser=brief.teaser,
            ideas=brief.ideas,
            warnings=list(brief.warnings),
            transcript_text=transcript.text,
        )

    async def write_drafts(self, result: PipelineResult) -> None:
        """Threads posts and Reels scripts, all in parallel."""
        threads, reels = await asyncio.gather(
            self._threads_writer.write(result.ideas), self._reels_writer.write(result.ideas)
        )
        result.threads, result.reels = threads.drafts, reels.drafts
        result.warnings += [*threads.warnings, *reels.warnings]

    async def publish(self, request: JobRequest, result: PipelineResult) -> None:
        """Publish the teaser — channel mode only, enforced here."""
        if not request.may_publish:
            logger.info("Private mode: skipping channel publication by design")
            return
        body = result.teaser.render(include_timestamps=self._settings.teaser_include_timestamps)
        message_id = await self._delivery.publish_to_channel(
            body, reply_to_message_id=request.message_id
        )
        result.metadata.published = message_id is not None
        result.metadata.published_message_id = message_id
        if message_id is None and not self._settings.dry_run_publish:
            result.warnings.append("Telegram не вернул id опубликованного тизера.")

    # -------------------------------------------------------------------- entry
    async def run(self, request: JobRequest) -> PipelineResult:
        job = recording_id(request)
        with checkpoint_scope(self.checkpoints, job), recording_usage() as usage:
            await self.checkpoints.put(job, "request", request.model_dump(mode="json"))
            await self.checkpoints.put(job, "status", {"status": "running"})
            try:
                result = await self._run(request)
            except BaseException as error:
                await self.checkpoints.put(
                    job, "status", {"status": "interrupted", "error_type": type(error).__name__}
                )
                raise
            result.usage = usage
            await self.checkpoints.put(job, "status", {"status": "complete"})
            await self.checkpoints.put(job, "latest_result", result.model_dump(mode="json"))
            return result

    async def _run(self, request: JobRequest) -> PipelineResult:
        """Full flow for one recording. Temp files are always cleaned up."""
        started = time.monotonic()
        settings = self._settings
        with workspace(
            settings.work_dir,
            prefix=f"{request.mode.value}-{request.message_id}",
            keep=settings.keep_temp_files,
        ) as workdir:
            job = recording_id(request)
            signature = fingerprint(
                [
                    settings.groq_whisper_model,
                    settings.transcript_language,
                    settings.audio_chunk_minutes,
                    settings.audio_chunk_overlap_seconds,
                    settings.audio_target_codec,
                ]
            )
            saved = await self.checkpoints.get(job, "transcript")
            if saved and saved.get("signature") == signature:
                transcript = Transcript.model_validate(saved["transcript"])
                chunks = saved["chunks"]
                logger.info("Checkpoint hit: transcription job=%s", job)
            else:
                source = await self._downloader.download(request.media, workdir)
                transcript, chunks = await self.transcribe(
                    source, workdir, reported_duration=request.media.duration_seconds
                )
                await self.checkpoints.put(
                    job,
                    "transcript",
                    {
                        "signature": signature,
                        "transcript": transcript.model_dump(mode="json"),
                        "chunks": chunks,
                    },
                )
            result = await self.analyse(request, transcript, chunks)
            # Subscribers get the teaser first; the private drafts can take longer.
            await self._publish_once(job, request, result)
            await self.write_drafts(result)
        result.metadata.processing_seconds = time.monotonic() - started
        return result

    async def _publish_once(self, job: str, request: JobRequest, result: PipelineResult) -> None:
        marker = "published:" + request.dedupe_key
        published = await self.checkpoints.get(job, marker)
        if published:
            result.metadata.published = True
            result.metadata.published_message_id = published["message_id"]
            return
        await self.publish(request, result)
        if result.metadata.published:
            await self.checkpoints.put(
                job, marker, {"message_id": result.metadata.published_message_id}
            )
