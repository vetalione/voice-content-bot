"""The owner's Claude model for new recordings, kept in the checkpoint store."""

from __future__ import annotations

from app.config import Settings
from app.services.checkpoints import CheckpointError, CheckpointStore, NullStore
from app.services.claude_models import find_model


class ModelPreferences:
    # A new stage name on purpose: OpenRouter choices saved by earlier versions
    # under "text-model" must not affect Claude.
    _STAGE = "claude-model"

    def __init__(self, settings: Settings, store: CheckpointStore) -> None:
        self.settings, self.store = settings, store
        self._key = f"owner-settings:{settings.owner_telegram_id}"

    async def current(self) -> str:
        """The saved model id, or the configured default."""
        saved = await self.store.get(self._key, self._STAGE)
        model = find_model((saved or {}).get("model", ""))
        return model.id if model else self.settings.anthropic_model

    async def select(self, model_id: str) -> None:
        if isinstance(self.store, NullStore):
            raise CheckpointError("Для сохранения выбора подключи Supabase или SQLite.")
        if find_model(model_id) is None:
            raise ValueError(f"Unknown Claude model: {model_id}")
        await self.store.put(self._key, self._STAGE, {"model": model_id})

    async def snapshot(self) -> Settings:
        """Settings for one job; later menu changes do not touch running jobs."""
        return self.settings.model_copy(update={"anthropic_model": await self.current()})
