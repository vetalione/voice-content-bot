"""Chunk planning arithmetic and splitting of real audio files."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest

from app.services.audio import (
    MIN_CHUNK_SECONDS,
    AudioProcessingError,
    AudioProcessor,
    resolve_ffmpeg,
)


def test_chunk_plan_covers_the_whole_recording(settings):
    processor = AudioProcessor(settings)
    duration = 3600.0
    plan = processor.plan_chunks(duration, bytes_per_second=4000.0)

    assert plan[0][0] == 0.0
    last_offset, last_length, _ = plan[-1]
    assert last_offset + last_length >= duration - 1.0


def test_chunks_overlap_by_the_configured_amount(settings):
    settings = settings.model_copy(
        update={"audio_chunk_minutes": 10.0, "audio_chunk_overlap_seconds": 5.0}
    )
    processor = AudioProcessor(settings)
    plan = processor.plan_chunks(3600.0, bytes_per_second=100.0)

    assert plan[0][2] == 0.0, "the first chunk has no overlap"
    assert all(overlap == 5.0 for _, _, overlap in plan[1:])
    # Each chunk starts `overlap` seconds before the previous one ended.
    for (offset_a, length_a, _), (offset_b, _, overlap_b) in pairwise(plan):
        assert abs((offset_a + length_a) - (offset_b + overlap_b)) < 1e-6


def test_chunk_length_is_capped_by_the_upload_limit(settings):
    settings = settings.model_copy(update={"max_stt_upload_mb": 5.0, "audio_chunk_minutes": 60.0})
    processor = AudioProcessor(settings)
    bytes_per_second = 4000.0  # 32 kbps
    plan = processor.plan_chunks(3600.0, bytes_per_second)

    limit_bytes = settings.max_stt_upload_bytes
    for _, length, _ in plan:
        assert length * bytes_per_second <= limit_bytes
    assert len(plan) > 1


def test_short_recording_is_a_single_chunk(settings):
    processor = AudioProcessor(settings)
    plan = processor.plan_chunks(300.0, bytes_per_second=4000.0)
    assert len(plan) == 1
    assert plan[0] == (0.0, 300.0, 0.0)


def test_zero_duration_still_returns_one_chunk(settings):
    processor = AudioProcessor(settings)
    plan = processor.plan_chunks(0.0, bytes_per_second=0.0)
    assert len(plan) == 1


def test_chunk_length_never_drops_below_the_floor(settings, caplog):
    """An absurd byte budget must warn, not shred speech into 2-second pieces."""
    settings = settings.model_copy(update={"max_stt_upload_mb": 0.01})
    processor = AudioProcessor(settings)
    plan = processor.plan_chunks(600.0, bytes_per_second=4000.0)

    assert all(length >= MIN_CHUNK_SECONDS for _, length, _ in plan[:-1])
    assert any("Byte budget allows only" in record.message for record in caplog.records)


def test_ffmpeg_resolution_prefers_the_explicit_override():
    assert resolve_ffmpeg("/opt/custom/ffmpeg") == "/opt/custom/ffmpeg"


def test_ffmpeg_is_resolvable_in_this_environment():
    """PATH or the bundled imageio-ffmpeg binary must provide ffmpeg."""
    assert resolve_ffmpeg("") is not None


# ------------------------------------------------------- real ffmpeg, real files ---
@pytest.fixture
def small_scale(settings):
    """The production limits divided by 60: 25 s stands for 25 minutes."""
    return settings.model_copy(
        update={
            "max_stt_request_minutes": 25 / 60,
            "audio_chunk_minutes": 16 / 60,
            "audio_chunk_overlap_seconds": 2.0,
        }
    )


async def _voice(processor: AudioProcessor, path: Path, seconds: int) -> Path:
    """A Telegram-like mono opus voice note."""
    tone = f"sine=frequency=220:sample_rate=48000:duration={seconds}"
    code, output = await processor._run(
        ["-f", "lavfi", "-i", tone, "-ac", "1", "-c:a", "libopus", "-b:a", "24k", str(path)]
    )
    assert code == 0, output[-400:]
    return path


async def test_ordinary_voice_note_is_uploaded_untouched(small_scale, tmp_path):
    processor = AudioProcessor(small_scale)
    source = await _voice(processor, tmp_path / "voice.oga", seconds=20)
    prepared = await processor.prepare(source, tmp_path)
    assert [chunk.path for chunk in prepared.chunks] == [source]
    assert prepared.transcoded is False


async def test_long_voice_note_is_split_without_reencoding(small_scale, tmp_path):
    processor = AudioProcessor(small_scale)
    source = await _voice(processor, tmp_path / "voice.oga", seconds=40)
    prepared = await processor.prepare(source, tmp_path)

    assert prepared.split and not prepared.transcoded
    assert [chunk.offset_seconds for chunk in prepared.chunks] == [0, 14, 28]
    assert {chunk.path.suffix for chunk in prepared.chunks} == {".oga"}
    for chunk in prepared.chunks:
        assert await processor.probe_duration(chunk.path) == pytest.approx(chunk.duration, abs=0.1)
    last = prepared.chunks[-1]
    assert last.offset_seconds + last.duration == pytest.approx(40, abs=0.1)


async def test_split_falls_back_to_reencoding(small_scale, tmp_path, monkeypatch):
    processor = AudioProcessor(small_scale)
    source = await _voice(processor, tmp_path / "voice.oga", seconds=40)
    cut = AudioProcessor.extract_chunk

    async def no_copy(self, *args, copy=False):
        if copy:
            raise AudioProcessingError("container does not allow stream copy")
        return await cut(self, *args)

    monkeypatch.setattr(AudioProcessor, "extract_chunk", no_copy)
    prepared = await processor.prepare(source, tmp_path)
    assert prepared.split and prepared.transcoded
    assert {chunk.path.suffix for chunk in prepared.chunks} == {".mp3"}
    assert len(prepared.chunks) == 3
