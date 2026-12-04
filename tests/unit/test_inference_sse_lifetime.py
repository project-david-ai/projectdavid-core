"""Exercise SSE transport heartbeats, ordering and generator ownership."""

import asyncio

import pytest
from anyio import fail_after

from src.api.entities_api.routers.inference_router import _ExecutionStreamingResponse


def test_heartbeat_does_not_cancel_slow_execution():
    async def scenario():
        frames = []
        heartbeat_seen = asyncio.Event()
        closed = []
        owner = asyncio.current_task()

        async def source():
            try:
                assert asyncio.current_task() is owner
                yield "data: first\n\n"
                await heartbeat_seen.wait()
                assert asyncio.current_task() is owner
                yield "data: last\n\n"
            finally:
                assert asyncio.current_task() is owner
                closed.append(True)

        async def send(message):
            frames.append(message)
            if message.get("body") == b": keepalive\n\n":
                heartbeat_seen.set()

        response = _ExecutionStreamingResponse(source(), media_type="text/event-stream")
        response.heartbeat_interval = 0.01
        with fail_after(2):
            await response.stream_response(send)
        bodies = [m["body"] for m in frames if m["type"] == "http.response.body"]
        assert frames[0]["type"] == "http.response.start"
        assert bodies[0] == b"data: first\n\n"
        assert b": keepalive\n\n" in bodies[1:-2]
        assert bodies[-2:] == [b"data: last\n\n", b""]
        assert frames[-1]["more_body"] is False
        assert closed == [True]
        count = len(frames)
        await asyncio.sleep(0.03)
        assert len(frames) == count

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["data", "heartbeat", "disconnect"])
def test_sse_failure_finalizes_execution(failure):
    async def scenario():
        closed = asyncio.Event()
        blocked = asyncio.Event()
        owner = None

        async def source():
            nonlocal owner
            owner = asyncio.current_task()
            try:
                yield "data: first\n\n"
                blocked.set()
                await asyncio.Event().wait()
            finally:
                assert asyncio.current_task() is owner
                closed.set()

        async def send(message):
            body = message.get("body")
            if (failure == "data" and body == b"data: first\n\n") or (
                failure == "heartbeat" and body == b": keepalive\n\n"
            ):
                raise OSError("connection closed")

        response = _ExecutionStreamingResponse(source(), media_type="text/event-stream")
        response.heartbeat_interval = 0.01
        with fail_after(2):
            task = asyncio.create_task(response.stream_response(send))
            if failure == "disconnect":
                await blocked.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                with pytest.raises(OSError):
                    await task
            assert closed.is_set()

    asyncio.run(scenario())
