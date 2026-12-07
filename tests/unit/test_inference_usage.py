import asyncio
import json
from contextlib import aclosing

import httpx
import pytest
from entities_api.clients.inference_usage import InferenceAttemptMeter, InferenceUsage
from entities_api.clients.unified_async_client import AsyncUnifiedInferenceClient


def test_usage_breakdowns_are_subsets():
    usage = InferenceUsage.from_provider(
        {
            "prompt_tokens": 100,
            "completion_tokens": 30,
            "total_tokens": 130,
            "prompt_tokens_details": {"cached_tokens": 20},
            "completion_tokens_details": {"reasoning_tokens": 12},
        }
    )
    assert usage == InferenceUsage(100, 30, 130, 20, 12)


@pytest.mark.parametrize(
    "raw",
    [
        {"prompt_tokens": -1},
        {"completion_tokens": True},
        {"total_tokens": 1.5},
        {"prompt_tokens": "5"},
        {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 9},
        {"prompt_tokens": 5, "cached_tokens": 6},
        {"completion_tokens": 5, "completion_tokens_details": {"reasoning_tokens": 6}},
        {"cached_tokens": 3, "prompt_tokens_details": {"cached_tokens": 4}},
        {"prompt_tokens_details": []},
        {"total_tokens": 1, "prompt_tokens": 2},
        [],
    ],
)
def test_reject_invalid_usage(raw):
    with pytest.raises(ValueError):
        InferenceUsage.from_provider(raw)


def test_unknown_is_not_zero():
    assert InferenceUsage.from_provider({}) == InferenceUsage()
    assert InferenceUsage.from_provider({"prompt_tokens": 0}).input_tokens == 0
    assert InferenceUsage.from_provider({"prompt_tokens": 0}).output_tokens is None
    assert (
        InferenceUsage.from_provider(
            {"prompt_tokens": 5, "completion_tokens": 0}
        ).total_tokens
        == 5
    )


def test_snapshots_are_not_additive_and_invalid_is_visible():
    meter = InferenceAttemptMeter()
    meter.begin("model")
    for n in (2, 5, 5):
        meter.observe({"usage": {"prompt_tokens": 10, "completion_tokens": n}})
    meter.observe({"usage": {"total_tokens": -1}})
    meter.observe({"usage": None})
    meter.observe({"usage": {}})
    assert meter.usage == InferenceUsage(10, 5, 15)
    assert meter.invalid_usage_frames == 1
    assert meter.authority == "provider_reported"


def test_unique_single_use_and_conflicting_ids():
    a, b = InferenceAttemptMeter(), InferenceAttemptMeter()
    assert a.attempt_id != b.attempt_id
    a.begin("model")
    a.observe({"id": "one"})
    a.observe({"id": "two"})
    assert a.conflicting_response_ids
    assert a.provider_response_id == "one"
    assert b.provider_response_id is None
    a.finish("closed")
    with pytest.raises(RuntimeError):
        a.begin("another")


def event(frame):
    return "data: " + json.dumps(frame) + "\n\n"


def client_for(handler):
    async def build():
        client = AsyncUnifiedInferenceClient("test-key", "https://example.invalid/v1")
        await client.client.aclose()
        client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return client

    return build()


def test_usage_only_capture_preserves_wire_and_payload():
    content = {"id": "abc", "choices": [{"delta": {"content": "hi"}}]}
    usage = {
        "id": "abc",
        "choices": [],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3},
    }

    def handler(request):
        payload = json.loads(request.content)
        assert payload == {
            "messages": [],
            "model": "test",
            "temperature": 0.1,
            "stream": True,
        }
        return httpx.Response(
            200, text=event(content) + event(usage) + "data: [DONE]\n\n"
        )

    async def main():
        client = await client_for(handler)
        meter = InferenceAttemptMeter()
        try:
            frames = [
                f
                async for f in client.stream_chat_completion(
                    [], "test", usage_meter=meter
                )
            ]
            assert frames == [
                content,
                usage,
                {"_projectdavid_sse_done": True, "malformed_frame": False},
            ]
            assert meter.usage == InferenceUsage(10, 3, 13)
            assert meter.provider_response_id == "abc"
            assert meter.status == "completed"
            plain = [f async for f in client.stream_chat_completion([], "test")]
            assert plain == frames
        finally:
            await client.aclose()

    asyncio.run(main())


@pytest.mark.parametrize(
    "body,status,authority",
    [
        ("data: [DONE]\n\n", "completed", "unavailable"),
        (event({"choices": []}), "incomplete", "unavailable"),
        ("data: bad-json\n\ndata: [DONE]\n\n", "incomplete", "unavailable"),
        (
            event({"error": {"message": "provider failure"}}) + "data: [DONE]\n\n",
            "failed",
            "unavailable",
        ),
        (event({"usage": {"prompt_tokens": 10}}), "incomplete", "provider_reported"),
    ],
)
def test_transport_outcomes(body, status, authority):
    async def main():
        client = await client_for(lambda _: httpx.Response(200, text=body))
        meter = InferenceAttemptMeter()
        try:
            _ = [
                f
                async for f in client.stream_chat_completion(
                    [], "test", usage_meter=meter
                )
            ]
            assert meter.status == status
            assert meter.authority == authority
        finally:
            await client.aclose()

    asyncio.run(main())


def test_http_failure():
    async def main():
        client = await client_for(lambda _: httpx.Response(503, text="failed"))
        meter = InferenceAttemptMeter()
        try:
            with pytest.raises(httpx.HTTPStatusError):
                _ = [
                    f
                    async for f in client.stream_chat_completion(
                        [], "test", usage_meter=meter
                    )
                ]
            assert meter.status == "failed"
            assert meter.usage is None
        finally:
            await client.aclose()

    asyncio.run(main())


def test_early_close_preserves_observed_usage():
    async def main():
        client = await client_for(
            lambda _: httpx.Response(
                200, text=event({"usage": {"prompt_tokens": 10}}) + "data: [DONE]\n\n"
            )
        )
        meter = InferenceAttemptMeter()
        try:
            async with aclosing(
                client.stream_chat_completion([], "test", usage_meter=meter)
            ) as stream:
                await anext(stream)
            assert meter.status == "closed"
            assert meter.usage == InferenceUsage(input_tokens=10)
        finally:
            await client.aclose()

    asyncio.run(main())


def test_cancellation_during_read():
    class BlockingStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield event({"usage": {"prompt_tokens": 10}}).encode()
            await asyncio.Event().wait()

    async def main():
        client = await client_for(
            lambda _: httpx.Response(200, stream=BlockingStream())
        )
        meter = InferenceAttemptMeter()
        ready = asyncio.Event()

        async def consume():
            async for _ in client.stream_chat_completion([], "test", usage_meter=meter):
                ready.set()

        try:
            task = asyncio.create_task(consume())
            await ready.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert meter.status == "cancelled"
            assert meter.usage == InferenceUsage(input_tokens=10)
        finally:
            await client.aclose()

    asyncio.run(main())


def test_concurrent_attempts_on_shared_client_are_isolated():
    def handler(request):
        payload = json.loads(request.content)
        n = {"one": 3, "two": 8}[payload["model"]]
        assert payload["stream_options"] == {"include_usage": True}
        return httpx.Response(
            200,
            text=event(
                {
                    "id": payload["model"],
                    "usage": {"prompt_tokens": n, "completion_tokens": 1},
                }
            )
            + "data: [DONE]\n\n",
        )

    async def main():
        client = await client_for(handler)
        a, b = InferenceAttemptMeter(), InferenceAttemptMeter()

        async def consume(model, meter):
            return [
                f
                async for f in client.stream_chat_completion(
                    [], model, usage_meter=meter, stream_options={"include_usage": True}
                )
            ]

        try:
            await asyncio.gather(consume("one", a), consume("two", b))
            assert a.usage == InferenceUsage(3, 1, 4)
            assert b.usage == InferenceUsage(8, 1, 9)
            assert a.provider_response_id == "one"
            assert b.provider_response_id == "two"
        finally:
            await client.aclose()

    asyncio.run(main())
