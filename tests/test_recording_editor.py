"""Chapters, ideas and teaser from one pass over the full transcript."""

from __future__ import annotations

import pytest

from app.agents.recording_editor import (
    MAX_CHAPTERS,
    ChapterMark,
    IdeaMark,
    Passage,
    RecordingAnalysis,
    RecordingEditor,
    build_ideas,
    build_timestamps,
    chapter_range,
    coverage_warning,
)
from app.services.prompts import PromptLibrary
from tests.conftest import FakeClaude


def chapters(*lines: int) -> list[ChapterMark]:
    return [ChapterMark(start_line=line, title=f"Тема {line}") for line in lines]


def build_editor(settings, claude) -> RecordingEditor:
    return RecordingEditor(claude, PromptLibrary(settings.prompts_dir), settings)


async def test_timecodes_cover_the_whole_half_hour(settings, half_hour_transcript):
    """Regression: only the first five thoughts got a timecode, all in minute one."""
    analysis = RecordingAnalysis(
        chapters=chapters(1, 4, 8, 60, 120, 180, 240, 290), ideas=[], teaser="Тизер."
    )
    brief = await build_editor(settings, FakeClaude(analysis)).read(half_hour_transcript)

    codes = [item.timecode for item in brief.teaser.timestamps]
    assert codes == ["00:00", "00:18", "00:42", "05:54", "11:54", "17:54", "23:54", "28:54"]
    assert brief.warnings == []


async def test_claude_sees_every_line_and_the_real_length(settings, half_hour_transcript):
    claude = FakeClaude(RecordingAnalysis(chapters=chapters(1, 280), ideas=[], teaser="Тизер."))
    await build_editor(settings, claude).read(half_hour_transcript)

    call = claude.calls[0]
    assert "[1] 00:00 Фраза номер 1." in call["user"]
    assert "[300] 29:54 Фраза номер 300." in call["user"]
    assert "line\n  300)" in call["system"] and "30:00" in call["system"]
    assert "{{" not in call["system"], "every placeholder is filled"


def test_timestamps_are_sorted_unique_and_inside_the_recording(half_hour_transcript):
    marks = [*chapters(100, 5, 5, 6, 0, 301), ChapterMark(start_line=50, title="  ")]
    result = build_timestamps(marks, half_hour_transcript.segments)
    # Line 6 starts 6 s after line 5: too close to be a separate chapter.
    assert [item.seconds for item in result] == [24.0, 594.0]


def test_timestamps_round_down_and_stay_bounded(half_hour_transcript):
    segments = half_hour_transcript.segments
    segments[9].start = 59.9
    assert build_timestamps(chapters(10), segments)[0].timecode == "00:59"
    assert len(build_timestamps(chapters(*range(1, 300, 4)), segments)) == MAX_CHAPTERS


@pytest.mark.parametrize(
    "minutes,expected", [(1, (1, 3)), (10, (2, 5)), (30, (8, 15)), (75, (12, 20))]
)
def test_chapter_range_grows_with_the_recording(minutes, expected):
    assert chapter_range(minutes * 60) == expected


def test_ideas_keep_the_authors_words_from_every_passage(half_hour_transcript):
    mark = IdeaMark(
        title="Мысль",
        claim="Суть",
        passages=[Passage(start_line=11, end_line=12), Passage(start_line=299, end_line=999)],
        format="both",
    )
    (idea,) = build_ideas([mark], half_hour_transcript.segments)
    assert (idea.start_seconds, idea.end_seconds) == (60.0, 72.0)
    assert idea.excerpt == (
        "Фраза номер 11. Фраза номер 12.\n[…]\nФраза номер 299. Фраза номер 300."
    )
    assert idea.for_threads and idea.for_reels


def test_idea_without_a_real_passage_is_dropped(half_hour_transcript):
    marks = [
        IdeaMark(title="a", claim="b", passages=passages, format="threads")
        for passages in ([], [Passage(start_line=400, end_line=410)])
    ]
    assert build_ideas(marks, half_hour_transcript.segments) == []


def test_owner_is_warned_when_the_end_has_no_timecodes(half_hour_transcript):
    early = build_timestamps(chapters(1, 10), half_hour_transcript.segments)
    assert "00:54 из 30:00" in coverage_warning(early, 1800.0)
    late = build_timestamps(chapters(1, 200), half_hour_transcript.segments)
    assert coverage_warning(late, 1800.0) is None
    assert coverage_warning([], 240.0) is None, "short recordings may have none"
