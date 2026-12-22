"""Thin Groq HTTP client, used for Whisper transcription only.

Retry policy:
  * 429 and 5xx are retryable, honouring ``Retry-After`` when Groq sends it;
  * 4xx other than 429 are permanent (bad key, unsupported file, bad request);
  * the number of attempts is bounded by ``GROQ_MAX_RETRIES``.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import httpx

from app.config import Settings
from app.utils.retry import RetryableError, retry_async

logger = logging.getLogger(__name__)


class GroqError(RuntimeError):
    """Any non-recoverable Groq failure."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class GroqQuotaError(GroqError):
    """Rate limit or quota exhausted after all bounded retries."""


class GroqClient:
    """Async wrapper over the Groq OpenAI-compatible endpoints."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._own_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=settings.groq_base_url,
            timeout=httpx.Timeout(settings.groq_timeout_seconds, connect=30.0),
            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
        )

    async def aclose(self) -> None:
        if self._own_client:
            await self._client.aclose()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _retry_after(response: httpx.Response) -> float | None:
        raw = response.headers.get("retry-after")
        if not raw:
            return None
        try:
            return max(0.0, float(raw))
        except ValueError:
            try:
                return max(0.0, (parsedate_to_datetime(raw) - datetime.now(UTC)).total_seconds())
            except (ValueError, TypeError, OverflowError):
                return None

    def _raise_for_status(self, response: httpx.Response, label: str) -> None:
        if response.status_code < 400:
            return
        body = response.text[:800]
        if response.status_code == 429:
            raise RetryableError(
                f"{label}: Groq rate limit / quota (429): {body}",
                retry_after=self._retry_after(response),
            )
        if response.status_code >= 500:
            raise RetryableError(f"{label}: Groq server error ({response.status_code}): {body}")
        raise GroqError(
            f"{label}: Groq rejected the request ({response.status_code}): {body}",
            status_code=response.status_code,
        )

    async def _with_retries(self, label: str, operation: Any, max_wait: float | None = None) -> Any:
        settings = self._settings
        try:
            return await retry_async(
                operation,
                attempts=settings.groq_max_retries + 1,
                base_delay=settings.groq_retry_base_delay,
                max_delay=settings.groq_retry_max_delay,
                max_retry_after=max_wait,
                label=label,
            )
        except RetryableError as error:
            raise GroqQuotaError(f"{error} (retries exhausted)") from error
        except httpx.HTTPError as error:
            raise GroqError(f"{label}: network failure talking to Groq: {error}") from error

    # -------------------------------------------------------------------- audio
    async def transcribe_file(
        self,
        path: Path,
        model: str,
        language: str | None = None,
        prompt: str | None = None,
        response_format: str = "verbose_json",
        max_wait: float | None = None,
    ) -> dict[str, Any]:
        """Call ``/audio/transcriptions`` and return the parsed JSON payload.

        With ``max_wait`` set, a rate limit that asks for a longer pause raises
        :class:`GroqQuotaError` at once instead of sleeping through it.
        """

        # Telegram uses .oga for Ogg audio; Groq requires the .ogg filename alias.
        upload_name = path.with_suffix(".ogg").name if path.suffix.lower() == ".oga" else path.name

        async def call() -> dict[str, Any]:
            data: dict[str, str] = {
                "model": model,
                "response_format": response_format,
                "temperature": "0",
            }
            if language:
                data["language"] = language
            if prompt:
                data["prompt"] = prompt
            with path.open("rb") as handle:
                files = {"file": (upload_name, handle, "application/octet-stream")}
                response = await self._client.post(
                    "/audio/transcriptions",
                    data={
                        **data,
                        "timestamp_granularities[]": "segment",
                    },
                    files=files,
                )
            self._raise_for_status(response, f"transcribe({path.name})")
            return response.json()

        logger.info(
            "Transcribing %s (%.2f MB) with %s",
            path.name,
            path.stat().st_size / 1024 / 1024,
            model,
        )
        return await self._with_retries(f"transcribe({path.name})", call, max_wait)
