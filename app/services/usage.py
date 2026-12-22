"""Claude tokens and approximate cost of one recording."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from pydantic import BaseModel, Field

from app.services.claude_models import price_of

logger = logging.getLogger(__name__)


class RecordingUsage(BaseModel):
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    #: List-price estimate; the invoice in Claude Console is authoritative.
    cost_usd: float = 0.0
    models: list[str] = Field(default_factory=list)


_current: ContextVar[RecordingUsage | None] = ContextVar("recording_usage", default=None)


@contextmanager
def recording_usage() -> Iterator[RecordingUsage]:
    """Collect every Claude call made inside the block, including parallel ones."""
    usage = RecordingUsage()
    token = _current.set(usage)
    try:
        yield usage
    finally:
        _current.reset(token)


def record_usage(*, stage: str, model: str, usage: Any, seconds: float) -> None:
    input_price, output_price = price_of(model)
    cost = (usage.input_tokens * input_price + usage.output_tokens * output_price) / 1_000_000
    logger.info(
        "Claude stage=%s model=%s input_tokens=%s output_tokens=%s cost_usd=%.4f seconds=%.1f",
        stage,
        model,
        usage.input_tokens,
        usage.output_tokens,
        cost,
        seconds,
    )
    total = _current.get()
    if total is None:
        return
    total.requests += 1
    total.input_tokens += usage.input_tokens
    total.output_tokens += usage.output_tokens
    total.cost_usd += cost
    if model not in total.models:
        total.models.append(model)
