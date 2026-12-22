"""Threads and Reels drafts: selection, parallelism, partial failure."""

from __future__ import annotations

import asyncio

from app.agents.draft_writers import ReelsWriter, ThreadsWriter
from app.models.content import Idea
from app.services.llm import LLMError
from app.services.prompts import PromptLibrary
from tests.conftest import FakeClaude


def idea(number: int, *, threads: bool = True, reels: bool = False) -> Idea:
    return Idea(
        id=f"i{number}",
        title=f"Мысль {number}",
        claim="Суть",
        start_seconds=number * 60,
        end_seconds=number * 60 + 30,
        excerpt=f"Слова автора {number}",
        for_threads=threads,
        for_reels=reels,
    )


def threads(settings, claude) -> ThreadsWriter:
    return ThreadsWriter(claude, PromptLibrary(settings.prompts_dir), settings)


async def test_only_suitable_ideas_are_written_and_the_limit_holds(settings):
    claude = FakeClaude()
    ideas = [idea(1, threads=False, reels=True), *(idea(n) for n in range(2, 9))]
    batch = await threads(settings, claude).write(ideas)

    assert [draft.title for draft in batch.drafts] == ["Мысль 2", "Мысль 3", "Мысль 4", "Мысль 5"]
    assert "Слова автора 2" in claude.calls[0]["user"]

    reels = ReelsWriter(claude, PromptLibrary(settings.prompts_dir), settings)
    assert [draft.title for draft in (await reels.write(ideas)).drafts] == ["Мысль 1"]


async def test_drafts_are_written_in_parallel(settings):
    everyone_started = asyncio.Barrier(3)

    class Parallel(FakeClaude):
        async def text(self, **kwargs):
            await asyncio.wait_for(everyone_started.wait(), 1)
            return "готово"

    batch = await threads(settings, Parallel()).write([idea(1), idea(2), idea(3)])
    assert len(batch.drafts) == 3


async def test_one_failed_draft_does_not_cost_the_others(settings):
    claude = FakeClaude(
        drafts={"threads_editor/i1": LLMError("лимит"), "threads_editor/i2": "SKIP: мало материала"}
    )
    batch = await threads(settings, claude).write([idea(1), idea(2), idea(3)])

    assert [draft.title for draft in batch.drafts] == ["Мысль 3"]
    assert batch.warnings == ["Threads, «Мысль 1»: черновик не получился. лимит"]


def test_prompts_have_no_unfilled_placeholders(settings):
    for writer in (ThreadsWriter, ReelsWriter):
        system = writer(FakeClaude(), PromptLibrary(settings.prompts_dir), settings).system_prompt()
        assert "{{" not in system
        assert "VOICE STYLE" in system
