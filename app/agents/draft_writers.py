"""Private drafts for the owner: Threads posts and Reels scripts.

Each idea gets its own request and all of them run in parallel. One failed draft
never costs the others: it becomes a line in the report's warnings.
"""

from __future__ import annotations

import asyncio
import logging

from app.agents.base import Agent
from app.models.content import Draft, DraftBatch, Idea

logger = logging.getLogger(__name__)

_SKIP_MARKER = "SKIP:"


def render_idea(idea: Idea) -> str:
    return (
        f"IDEA: {idea.title}\n"
        f"CLAIM: {idea.claim}\n\n"
        f"FROM THE RECORDING:\n<excerpt>\n{idea.excerpt}\n</excerpt>"
    )


class DraftWriter(Agent):
    #: how the platform is called in the owner's report
    platform: str = ""

    def _pick(self, ideas: list[Idea]) -> list[Idea]:
        raise NotImplementedError

    async def write(self, ideas: list[Idea]) -> DraftBatch:
        picked = self._pick(ideas)
        outcomes = await asyncio.gather(*(self._draft(idea) for idea in picked))
        batch = DraftBatch()
        for outcome in outcomes:
            if isinstance(outcome, Draft):
                batch.drafts.append(outcome)
            elif outcome:
                batch.warnings.append(outcome)
        logger.info("%s: %s draft(s) of %s", self.platform, len(batch.drafts), len(picked))
        return batch

    async def _draft(self, idea: Idea) -> Draft | str | None:
        """A draft, a warning for the owner, or ``None`` when Claude passed on it."""
        try:
            text = await self.ask_text(
                system=self.system_prompt(),
                user=render_idea(idea),
                effort=self.settings.anthropic_writing_effort,
                label=f"{self.name}/{idea.id}",
            )
        except Exception as error:
            # The teaser is already public at this point, so the job must not fail.
            logger.exception("%s: draft for %s failed", self.name, idea.id)
            return f"{self.platform}, «{idea.title}»: черновик не получился. {error}"
        if text.startswith(_SKIP_MARKER):
            logger.info("%s skipped %s: %s", self.name, idea.id, text[len(_SKIP_MARKER) :].strip())
            return None
        return Draft(
            title=idea.title,
            text=text,
            start_seconds=idea.start_seconds,
            end_seconds=idea.end_seconds,
        )


class ThreadsWriter(DraftWriter):
    prompt_file = "threads_editor.md"
    name = "threads_editor"
    platform = "Threads"

    def _pick(self, ideas: list[Idea]) -> list[Idea]:
        return [idea for idea in ideas if idea.for_threads][: self.settings.max_threads_candidates]


class ReelsWriter(DraftWriter):
    prompt_file = "reels_editor.md"
    name = "reels_editor"
    platform = "Reels"

    def _pick(self, ideas: list[Idea]) -> list[Idea]:
        return [idea for idea in ideas if idea.for_reels][: self.settings.max_reels_candidates]
