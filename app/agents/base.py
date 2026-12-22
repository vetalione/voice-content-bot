"""Shared plumbing for the Claude stages.

A stage renders an editable markdown prompt from ``prompts/``, asks Claude, and
stores the finished answer in the checkpoint store. Re-running the same
recording (a redeploy, a re-forward) then reuses finished stages for free.
"""

from __future__ import annotations

import logging
from typing import TypeVar

from pydantic import BaseModel

from app.config import Settings
from app.services.anthropic_client import ClaudeClient
from app.services.checkpoints import active_checkpoint, fingerprint
from app.services.prompts import PromptLibrary

logger = logging.getLogger(__name__)

ModelT = TypeVar("ModelT", bound=BaseModel)


class Agent:
    #: markdown file inside ``prompts/``
    prompt_file: str = ""
    #: label used in logs and to pick the voice guide sections
    name: str = "agent"

    def __init__(self, claude: ClaudeClient, prompts: PromptLibrary, settings: Settings) -> None:
        self._claude = claude
        self._prompts = prompts
        self.settings = settings

    def system_prompt(self, **values: object) -> str:
        """Render the stage's prompt file, always exposing the voice guide."""
        values.setdefault("voice_style", self._prompts.voice_style(self.name))
        return self._prompts.render(self.prompt_file, **values)

    async def ask_structured(
        self, output: type[ModelT], *, system: str, user: str, effort: str, label: str
    ) -> ModelT:
        key = self._key(label, system, user, effort, output.model_json_schema())
        saved = await _load(key, label)
        if saved is not None:
            return output.model_validate(saved)
        result = await self._claude.structured(
            output, system=system, user=user, effort=effort, label=label
        )
        await _save(key, result.model_dump(mode="json"))
        return result

    async def ask_text(self, *, system: str, user: str, effort: str, label: str) -> str:
        key = self._key(label, system, user, effort)
        saved = await _load(key, label)
        if saved is not None:
            return saved["text"]
        text = await self._claude.text(system=system, user=user, effort=effort, label=label)
        await _save(key, {"text": text})
        return text

    def _key(self, *parts: object) -> str:
        return "claude:" + fingerprint([self._claude.cache_identity, *parts])


async def _load(key: str, label: str) -> dict | None:
    scope = active_checkpoint.get()
    saved = await scope[0].get(scope[1], key) if scope else None
    if saved is not None:
        logger.info("Checkpoint hit stage=%s", label)
    return saved


async def _save(key: str, data: dict) -> None:
    scope = active_checkpoint.get()
    if scope:
        await scope[0].put(scope[1], key, data)
