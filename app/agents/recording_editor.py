"""One pass over the whole transcript: chapters, ideas worth a draft, teaser.

Claude reads the full recording at once, so topics are found from the first
minute to the last. It answers with transcript *line numbers*; the application
turns them into times. That way a timecode always points at a real moment of the
recording and cannot be made up.
"""

from __future__ import annotations

import logging
import math
from typing import Literal

from pydantic import BaseModel

from app.agents.base import Agent
from app.models.content import ChannelTeaser, Idea, RecordingBrief, TeaserTimestamp
from app.models.transcript import Transcript, TranscriptSegment
from app.utils.text import truncate
from app.utils.timecode import format_timecode

logger = logging.getLogger(__name__)

MAX_CHAPTERS = 20
_MAX_LABEL_CHARS = 90
# Chapters closer than this read as noise in a table of contents.
_MIN_CHAPTER_GAP_SECONDS = 15.0
# Telegram allows 4096 characters; the chapter list takes at most ~2000.
_MAX_TEASER_CHARS = 1800
_MAX_EXCERPT_CHARS = 6000


class ChapterMark(BaseModel):
    start_line: int
    title: str


class Passage(BaseModel):
    start_line: int
    end_line: int


class IdeaMark(BaseModel):
    title: str
    claim: str
    passages: list[Passage]
    format: Literal["threads", "reels", "both"]


class RecordingAnalysis(BaseModel):
    """The answer schema. Order matters: the teaser is written last."""

    chapters: list[ChapterMark]
    ideas: list[IdeaMark]
    teaser: str


def chapter_range(duration_seconds: float) -> tuple[int, int]:
    """Rough number of chapters that stays useful for a recording this long."""
    minutes = duration_seconds / 60
    low = max(1, round(minutes / 4))
    high = max(3, round(minutes / 2))
    return min(low, 12), min(high, MAX_CHAPTERS)


def numbered_transcript(segments: list[TranscriptSegment]) -> str:
    return "\n".join(
        f"[{number}] {format_timecode(segment.start)} {segment.text}"
        for number, segment in enumerate(segments, start=1)
    )


def build_timestamps(
    chapters: list[ChapterMark], segments: list[TranscriptSegment]
) -> list[TeaserTimestamp]:
    """Chapter lines in recording order, without duplicates or invented times."""
    timestamps: list[TeaserTimestamp] = []
    for chapter in sorted(chapters, key=lambda item: item.start_line):
        title = " ".join(chapter.title.split()).rstrip(".")
        if not title or not 1 <= chapter.start_line <= len(segments):
            continue
        # Whole seconds, rounded down: a listener should never miss the first word.
        seconds = float(math.floor(segments[chapter.start_line - 1].start))
        if timestamps and seconds - timestamps[-1].seconds < _MIN_CHAPTER_GAP_SECONDS:
            continue
        timestamps.append(TeaserTimestamp(seconds=seconds, label=truncate(title, _MAX_LABEL_CHARS)))
    return timestamps[:MAX_CHAPTERS]


def build_ideas(marks: list[IdeaMark], segments: list[TranscriptSegment]) -> list[Idea]:
    ideas: list[Idea] = []
    for number, mark in enumerate(marks, start=1):
        passages = [
            segments[max(1, item.start_line) - 1 : item.end_line]
            for item in mark.passages
            if item.start_line <= min(item.end_line, len(segments))
        ]
        passages = [passage for passage in passages if passage]
        if not passages:
            logger.warning("Idea %s has no valid passage, skipped", number)
            continue
        excerpt = "\n[…]\n".join(
            " ".join(segment.text for segment in passage) for passage in passages
        )
        ideas.append(
            Idea(
                id=f"i{number}",
                title=truncate(mark.title, 160),
                claim=mark.claim,
                start_seconds=passages[0][0].start,
                end_seconds=passages[0][-1].end,
                excerpt=truncate(excerpt, _MAX_EXCERPT_CHARS),
                for_threads=mark.format in ("threads", "both"),
                for_reels=mark.format in ("reels", "both"),
            )
        )
    return ideas


def coverage_warning(timestamps: list[TeaserTimestamp], speech_end: float) -> str | None:
    """Flag a table of contents that leaves most of a long recording unmarked."""
    last = timestamps[-1].seconds if timestamps else 0.0
    tail = speech_end - last
    if tail > 300 and tail > speech_end / 2:
        return (
            f"Последний тайм-код стоит на {format_timecode(last)} из {format_timecode(speech_end)}: "
            "проверь, не пропущены ли темы в конце."
        )
    return None


class RecordingEditor(Agent):
    prompt_file = "recording_analysis.md"
    name = "recording_editor"

    async def read(self, transcript: Transcript) -> RecordingBrief:
        segments = [segment for segment in transcript.segments if segment.text]
        low, high = chapter_range(transcript.duration)
        analysis = await self.ask_structured(
            RecordingAnalysis,
            system=self.system_prompt(
                duration=format_timecode(transcript.duration),
                last_line=len(segments),
                chapters_low=low,
                chapters_high=high,
                max_threads=self.settings.max_threads_candidates,
                max_reels=self.settings.max_reels_candidates,
            ),
            user=f"<transcript>\n{numbered_transcript(segments)}\n</transcript>",
            effort=self.settings.anthropic_analysis_effort,
            label=self.name,
        )
        timestamps = build_timestamps(analysis.chapters, segments)
        ideas = build_ideas(analysis.ideas, segments)
        logger.info("Recording read: %s chapters, %s ideas", len(timestamps), len(ideas))
        warning = coverage_warning(timestamps, segments[-1].end)
        return RecordingBrief(
            teaser=ChannelTeaser(
                teaser=truncate(analysis.teaser, _MAX_TEASER_CHARS), timestamps=timestamps
            ),
            ideas=ideas,
            warnings=[warning] if warning else [],
        )
