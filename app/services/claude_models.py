"""Claude models offered in /settings, with list prices.

Prices are USD per million tokens (input, output) as published by Anthropic in
December 2026. They only feed the cost estimate in the owner's report.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ClaudeModel:
    id: str
    title: str
    note: str
    input_price: float
    output_price: float


CLAUDE_MODELS: tuple[ClaudeModel, ...] = (
    ClaudeModel("claude-opus-5-6", "Opus 5.6", "лучшее качество", 4.0, 20.0),
    ClaudeModel("claude-sonnet-5-6", "Sonnet 5.6", "вдвое дешевле", 2.0, 10.0),
    ClaudeModel("claude-haiku-5-5", "Haiku 5.5", "почти бесплатно, но проще", 0.1, 0.5),
)

_BY_ID = {model.id: model for model in CLAUDE_MODELS}


def find_model(model_id: str) -> ClaudeModel | None:
    return _BY_ID.get(model_id)


def title_of(model_id: str) -> str:
    model = find_model(model_id)
    return model.title if model else model_id


def price_of(model_id: str) -> tuple[float, float]:
    """Unknown models are priced as the most expensive one we offer."""
    model = find_model(model_id) or CLAUDE_MODELS[0]
    return model.input_price, model.output_price
