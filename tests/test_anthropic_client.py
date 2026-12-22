"""ClaudeClient against the real SDK with a scripted HTTP transport."""

from __future__ import annotations

import json

import anthropic
import httpx2
import pytest
from pydantic import BaseModel

from app.services.anthropic_client import ClaudeClient
from app.services.llm import LLMError, LLMOutputError
from app.services.usage import recording_usage


class Answer(BaseModel):
    title: str


def sse(
    text: str, stop_reason: str = "end_turn", model: str = "claude-opus-5-6"
) -> httpx2.Response:
    """A streamed Messages API answer: thinking first, then the text."""
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 10_000, "output_tokens": 1},
    }
    events = [
        {"type": "message_start", "message": message},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": text},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 2_000},
        },
        {"type": "message_stop"},
    ]
    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def api_error(status: int, kind: str, message: str) -> httpx2.Response:
    return httpx2.Response(
        status, json={"type": "error", "error": {"type": kind, "message": message}}
    )


@pytest.fixture
def connect(settings):
    """Build a client that answers from a list and records request bodies."""

    def build(*answers: httpx2.Response, max_retries: int = 0):
        queue = list(answers)
        bodies: list[dict] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            bodies.append({**json.loads(request.content), "_headers": dict(request.headers)})
            return queue.pop(0)

        sdk = anthropic.AsyncAnthropic(
            api_key="test",
            base_url="https://api.anthropic.com",
            max_retries=max_retries,
            http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
        )
        return ClaudeClient(settings, sdk), bodies

    return build


async def ask(client: ClaudeClient) -> Answer:
    return await client.structured(Answer, system="s", user="u", effort="medium", label="разбор")


async def test_structured_answer_and_request_shape(connect):
    client, bodies = connect(sse('{"title": "Тема"}'))
    assert (await ask(client)).title == "Тема"

    body = bodies[0]
    assert body["model"] == "claude-opus-5-6"
    assert body["stream"] is True
    assert body["output_config"]["effort"] == "medium"
    schema = body["output_config"]["format"]["schema"]
    assert schema["required"] == ["title"] and schema["additionalProperties"] is False
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in body["_headers"]["anthropic-beta"]
    assert not {"temperature", "top_p", "thinking"} & body.keys(), "rejected by current models"


async def test_text_answer_has_no_schema(connect):
    client, bodies = connect(sse("  Готовый пост.  "))
    text = await client.text(system="s", user="u", effort="low", label="threads")
    assert text == "Готовый пост."
    assert bodies[0]["output_config"] == {"effort": "low"}


@pytest.mark.parametrize("bad", [sse('{"ti', "schema_enforcement_failed"), sse('{"other": 1}')])
async def test_off_schema_answer_is_asked_again_once(connect, bad):
    client, bodies = connect(bad, sse('{"title": "Со второго раза"}'))
    assert (await ask(client)).title == "Со второго раза"
    assert len(bodies) == 2


async def test_off_schema_answers_are_bounded(connect):
    client, bodies = connect(sse("{}"), sse("{}"))
    with pytest.raises(LLMOutputError):
        await ask(client)
    assert len(bodies) == 2


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
async def test_incomplete_text_is_never_accepted(connect, stop_reason):
    client, _ = connect(sse("Половина пос", stop_reason))
    with pytest.raises(LLMOutputError):
        await client.text(system="s", user="u", effort="low", label="threads")


@pytest.mark.parametrize(
    "answer,hint",
    [
        (api_error(401, "authentication_error", "invalid x-api-key"), "sk-ant-api"),
        (
            api_error(400, "invalid_request_error", "Your credit balance is too low to access"),
            "пополни",
        ),
        (api_error(404, "not_found_error", "model: claude-opus-5-6"), "/settings"),
        (api_error(429, "rate_limit_error", "Too many"), "позже"),
    ],
)
async def test_errors_tell_the_owner_what_to_do(connect, answer, hint):
    client, bodies = connect(answer)
    with pytest.raises(LLMError, match=hint):
        await ask(client)
    assert len(bodies) == 1


async def test_overload_is_retried_by_the_sdk(connect):
    overloaded = api_error(529, "overloaded_error", "Overloaded")
    overloaded.headers["retry-after-ms"] = "1"
    client, bodies = connect(overloaded, sse('{"title": "ок"}'), max_retries=2)
    assert (await ask(client)).title == "ок"
    assert len(bodies) == 2


async def test_answer_broken_off_midway_is_asked_again(connect):
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    whole = sse('{"title": "ок"}').content.decode()
    broken = httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=whole[: whole.index("event: message_delta")]
        + f"event: error\ndata: {json.dumps(error)}\n\n",
    )
    client, bodies = connect(broken, sse('{"title": "ок"}'))
    assert (await ask(client)).title == "ок"
    assert len(bodies) == 2


async def test_missing_key_is_reported_without_a_request(settings):
    client = ClaudeClient(settings.model_copy(update={"anthropic_api_key": ""}))
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        await ask(client)


async def test_usage_and_cost_are_collected_per_recording(connect):
    client, _ = connect(sse('{"title": "a"}'), sse("b"))
    with recording_usage() as usage:
        await ask(client)
        await client.text(system="s", user="u", effort="low", label="threads")
    assert usage.requests == 2
    assert (usage.input_tokens, usage.output_tokens) == (20_000, 4_000)
    # Opus 5.6: $4 in and $20 out per million tokens.
    assert usage.cost_usd == pytest.approx(0.16)
