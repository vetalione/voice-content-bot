"""Private owner-only choice of the Claude model."""

from __future__ import annotations

import logging

from aiogram import F, Router
from aiogram.filters import Command
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from app.config import Settings
from app.services.checkpoints import CheckpointError
from app.services.claude_models import CLAUDE_MODELS, title_of
from app.services.model_preferences import ModelPreferences

logger = logging.getLogger(__name__)

_CALLBACK_PREFIX = "claude:"


async def menu(preferences: ModelPreferences) -> tuple[str, InlineKeyboardMarkup]:
    current = await preferences.current()
    rows = [
        [
            InlineKeyboardButton(
                text=f"{'✓ ' if model.id == current else ''}{model.title} · {model.note}",
                callback_data=f"{_CALLBACK_PREFIX}{model.id}",
            )
        ]
        for model in CLAUDE_MODELS
    ]
    text = (
        f"Модель для новых записей: {title_of(current)}\n\n"
        "Выбор общий для лички и канала. Уже принятые записи закончит прежняя модель."
    )
    return text, InlineKeyboardMarkup(inline_keyboard=rows)


def register_settings_menu(
    router: Router, settings: Settings, preferences: ModelPreferences | None
) -> None:
    @router.message(F.chat.type == "private", Command("settings", "models"))
    async def show(message: Message) -> None:
        if (
            preferences is None
            or not message.from_user
            or message.from_user.id != settings.owner_telegram_id
        ):
            return
        try:
            text, keyboard = await menu(preferences)
            await message.answer(text, reply_markup=keyboard, parse_mode=None)
        except CheckpointError:
            logger.exception("Could not load model preferences")
            await message.answer(
                "Не удалось загрузить настройки. Проверь подключение к базе и повтори /settings."
            )

    @router.callback_query(F.data.startswith(_CALLBACK_PREFIX))
    async def choose(query: CallbackQuery) -> None:
        if (
            query.from_user.id != settings.owner_telegram_id
            or not isinstance(query.message, Message)
            or query.message.chat.type != "private"
            or query.message.chat.id != settings.owner_telegram_id
        ):
            await query.answer("Настройки доступны только владельцу в личке.", show_alert=True)
            return
        await query.answer()
        if preferences is None:
            return
        try:
            await preferences.select((query.data or "").removeprefix(_CALLBACK_PREFIX))
            text, keyboard = await menu(preferences)
            await query.message.answer(text, reply_markup=keyboard, parse_mode=None)
        except ValueError:
            await query.message.answer("Этой модели больше нет. Обнови меню: /settings.")
        except CheckpointError:
            logger.exception("Could not save the model choice")
            await query.message.answer(
                "Не удалось сохранить настройки. Проверь базу и повтори /settings.",
                parse_mode=None,
            )

    @router.callback_query(F.data.startswith("model:"))
    async def outdated_menu(query: CallbackQuery) -> None:
        # Buttons of the old OpenRouter menu can still sit in the chat history.
        await query.answer("Это старое меню. Отправь /settings.", show_alert=True)
