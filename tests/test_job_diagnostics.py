"""Safe worker inspection for /health."""

import asyncio

from app.services.jobs import JobRunner


async def test_job_diagnostics_are_safe():
    runner = JobRunner()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def job():
        entered.set()
        await release.wait()

    await runner.start()
    try:
        runner.submit("private job identifier", job)
        await asyncio.wait_for(entered.wait(), 1)
        info = runner.diagnostics()
        assert info["pid"] > 0
        assert any(t["name"] == "job-worker-0" and "job" in t["await_chain"] for t in info["tasks"])
        assert "private job identifier" not in str(info)
        release.set()
        assert await runner.drain(timeout=1)
        assert not any(
            t["name"].startswith("job-heartbeat-") for t in runner.diagnostics()["tasks"]
        )
    finally:
        release.set()
        await runner.stop()
