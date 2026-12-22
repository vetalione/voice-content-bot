"""Claude via the official Anthropic SDK: the only text provider of the bot.

Two calls are exposed: :meth:`ClaudeClient.structured` returns a validated
Pydantic object, :meth:`ClaudeClient.text` returns plain prose. Rate limits,
overloads and network hiccups are retried inside the SDK (it honours
``Retry-After``); everything that survives those retries becomes an
:class:`LLMError` with a message the owner can act on.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.services.llm import LLMError, LLMOutputError
from app.services.usage import record_usage

logger = logging.getLogger(__name__)

ModelT = TypeVar("ModelT", bound=BaseModel)

# Ceilings, not targets: thinking and the visible answer share them.
_STRUCTURED_MAX_TOKENS = 32000
_TEXT_MAX_TOKENS = 16000
# A schema mismatch can succeed on a second identical request.
_STRUCTURED_ATTEMPTS = 2

# If a safety classifier declines a harmless recording, the API re-runs the
# request on Anthropic's recommended fallback model within the same call.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeClient:
    def __init__(self, settings: Settings, client: anthropic.AsyncAnthropic | None = None) -> None:
        self._settings = settings
        self._client = client
        self._slots = asyncio.Semaphore(settings.anthropic_concurrency)
        self.model = settings.anthropic_model
        #: Part of every checkpoint key, so another model never reuses old text.
        self.cache_identity = ["claude", self.model]

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()

    # ------------------------------------------------------------------- calls
    async def structured(
        self, output: type[ModelT], *, system: str, user: str, effort: str, label: str
    ) -> ModelT:
        """One answer validated against ``output``."""
        output_config = {
            "effort": effort,
            "format": {"type": "json_schema", "schema": anthropic.transform_schema(output)},
        }
        last_error: Exception | None = None
        for attempt in range(1, _STRUCTURED_ATTEMPTS + 1):
            try:
                text = await self._complete(
                    system=system,
                    user=user,
                    label=label,
                    max_tokens=_STRUCTURED_MAX_TOKENS,
                    output_config=output_config,
                )
                return output.model_validate_json(text)
            except (LLMOutputError, ValidationError) as error:
                last_error = error
                logger.warning(
                    "%s: unusable answer (attempt %s/%s): %s",
                    label,
                    attempt,
                    _STRUCTURED_ATTEMPTS,
                    type(error).__name__,
                )
        if isinstance(last_error, LLMOutputError):
            raise last_error
        raise LLMOutputError(f"{label}: Claude вернул ответ не по схеме.") from last_error

    async def text(self, *, system: str, user: str, effort: str, label: str) -> str:
        """One plain-text answer."""
        return await self._complete(
            system=system,
            user=user,
            label=label,
            max_tokens=_TEXT_MAX_TOKENS,
            output_config={"effort": effort},
        )

    # --------------------------------------------------------------- internals
    def _sdk(self) -> anthropic.AsyncAnthropic:
        if self._client is None:
            if not self._settings.anthropic_api_key:
                raise LLMError("Не задан ANTHROPIC_API_KEY: добавь ключ в переменные окружения.")
            self._client = anthropic.AsyncAnthropic(
                api_key=self._settings.anthropic_api_key,
                timeout=self._settings.anthropic_timeout_seconds,
                max_retries=self._settings.anthropic_max_retries,
            )
        return self._client

    async def _stream(self, request: dict[str, Any]) -> Any:
        async with self._sdk().beta.messages.stream(
            **request, fallbacks="default", betas=[_FALLBACK_BETA]
        ) as stream:
            return await stream.get_final_message()

    async def _complete(
        self, *, system: str, user: str, label: str, max_tokens: int, output_config: dict[str, Any]
    ) -> str:
        started = time.monotonic()
        request = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": output_config,
        }
        async with self._slots:
            try:
                message = await self._stream(request)
            except anthropic.AnthropicError as error:
                if not _broke_mid_answer(error):
                    raise _explain(error, label, self.model) from error
                logger.warning("%s: answer interrupted (%s), asking again", label, error)
                try:
                    message = await self._stream(request)
                except anthropic.AnthropicError as again:
                    raise _explain(again, label, self.model) from again

        record_usage(
            stage=label,
            model=message.model,
            usage=message.usage,
            seconds=time.monotonic() - started,
        )
        if message.stop_reason == "refusal":
            raise LLMOutputError(f"{label}: Claude отказался обрабатывать этот фрагмент.")
        if message.stop_reason != "end_turn":
            raise LLMOutputError(f"{label}: ответ Claude оборван ({message.stop_reason}).")
        text = next(
            (block.text for block in reversed(message.content) if block.type == "text"), ""
        ).strip()
        if not text:
            raise LLMOutputError(f"{label}: Claude вернул пустой ответ.")
        return text


def _broke_mid_answer(error: anthropic.AnthropicError) -> bool:
    """The SDK retries failed requests, but not a stream that already started."""
    if isinstance(error, anthropic.APIStatusError):
        return error.response.status_code == 200
    return isinstance(error, anthropic.APIConnectionError)


def _explain(error: anthropic.AnthropicError, label: str, model: str) -> LLMError:
    """Turn an SDK error into a message that names the fix."""
    request_id = getattr(error, "request_id", None)
    logger.error("%s: %s (request_id=%s)", label, type(error).__name__, request_id)
    if isinstance(error, anthropic.AuthenticationError):
        return LLMError(
            "Anthropic не принял ANTHROPIC_API_KEY. Нужен ключ из Claude Console "
            "(начинается с sk-ant-api), токен подписки не подойдёт."
        )
    if isinstance(error, anthropic.PaymentRequiredError) or "credit balance" in str(error).lower():
        return LLMError("На балансе Anthropic закончились деньги: пополни его в Claude Console.")
    if isinstance(error, anthropic.PermissionDeniedError):
        return LLMError(f"У ключа Anthropic нет доступа к модели {model}.")
    if isinstance(error, anthropic.NotFoundError):
        return LLMError(f"Модель {model} недоступна. Выбери другую в /settings.")
    if isinstance(error, anthropic.RateLimitError):
        return LLMError("Anthropic ограничил частоту запросов. Попробуй ещё раз позже.")
    if isinstance(error, anthropic.APIStatusError):
        return LLMError(f"{label}: ошибка Anthropic {error.status_code}: {error.message[:300]}")
    if isinstance(error, anthropic.APIConnectionError):
        return LLMError("Не удалось связаться с Anthropic. Попробуй ещё раз позже.")
    return LLMError(f"{label}: ошибка Anthropic ({type(error).__name__}).")
