import json

import httpx
import pytest

from app.models.media import SourceMode
from app.services.checkpoints import (
    CheckpointError,
    SupabaseStore,
    recording_id,
)
from tests.conftest import FakeDelivery, make_job_request
from tests.test_pipeline import build_pipeline


async def test_crash_replay_skips_transcription_and_finished_stages(settings, tmp_path):
    s = settings.model_copy(
        update={"checkpoint_backend": "sqlite", "checkpoint_sqlite_path": tmp_path / "db.sqlite"}
    )

    class BrokenDelivery(FakeDelivery):
        async def publish_to_channel(self, text, reply_to_message_id=None):
            raise RuntimeError("simulated crash")

    request = make_job_request(SourceMode.CHANNEL)
    first, _, _ = build_pipeline(s, delivery=BrokenDelivery())
    with pytest.raises(RuntimeError):
        await first.run(request)
    assert (await first.checkpoints.get(recording_id(request), "status"))["status"] == "interrupted"

    class NoSTT:
        async def transcribe_chunk(self, *args):
            pytest.fail("Whisper repeated after saved transcript")

    second, claude, delivery = build_pipeline(s, transcriber=NoSTT())
    result = await second.run(request)
    assert result.metadata.published and len(delivery.channel_posts) == 1
    assert sorted(claude.labels) == ["reels_editor/i2", "threads_editor/i1"]
    assert (await second.checkpoints.get(recording_id(request), "status"))["status"] == "complete"


async def test_reforward_same_private_audio_reuses_transcript(settings, tmp_path):
    s = settings.model_copy(
        update={"checkpoint_backend": "sqlite", "checkpoint_sqlite_path": tmp_path / "db.sqlite"}
    )
    first, _, _ = build_pipeline(s)
    request = make_job_request(SourceMode.PRIVATE)
    await first.run(request)
    second, claude, delivery = build_pipeline(s)
    result = await second.run(request.model_copy(update={"message_id": 999}))
    assert result.metadata.source_message_id == 999 and not claude.calls
    assert not delivery.channel_posts


def test_channel_private_checkpoint_id_isolation():
    assert recording_id(make_job_request(SourceMode.CHANNEL)) != recording_id(
        make_job_request(SourceMode.PRIVATE)
    )


async def test_publication_marker_prevents_duplicate_teaser(settings, tmp_path):
    s = settings.model_copy(
        update={"checkpoint_backend": "sqlite", "checkpoint_sqlite_path": tmp_path / "db.sqlite"}
    )
    first, _, _ = build_pipeline(s)
    await first.run(make_job_request())
    second, _, delivery = build_pipeline(s)
    result = await second.run(make_job_request())
    assert result.metadata.published and not delivery.channel_posts


async def test_supabase_roundtrip_and_auth_not_in_payload():
    rows = {}

    def handler(req):
        assert req.headers["apikey"] == "service-test"
        if req.method == "POST":
            value = json.loads(req.content)
            assert "service-test" not in req.content.decode()
            rows[(value["job"], value["stage"])] = value["data"]
            return httpx.Response(201)
        assert req.url.params["select"] == "data"
        return httpx.Response(200, json=[{"data": rows[("job", "transcript")]}])

    http = httpx.AsyncClient(
        base_url="https://example.supabase.co/rest/v1/", transport=httpx.MockTransport(handler)
    )
    store = SupabaseStore("https://example.supabase.co", "service-test", http)
    await store.put("job", "transcript", {"text": "saved"})
    assert await store.get("job", "transcript") == {"text": "saved"}
    await store.aclose()


async def test_supabase_outage_does_not_silently_fallback_to_ephemeral_storage():
    http = httpx.AsyncClient(
        base_url="https://example.supabase.co/rest/v1/",
        transport=httpx.MockTransport(lambda req: httpx.Response(503)),
    )
    store = SupabaseStore("https://example.supabase.co", "secret", http)
    with pytest.raises(CheckpointError):
        await store.get("job", "stage")
    await store.aclose()
