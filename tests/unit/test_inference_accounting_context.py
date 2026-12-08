"""Automatic, request-scoped accounting at the raw inference transport."""

import asyncio
import json
import logging

import httpx
import pytest
from anyio import CancelScope
from entities_api.clients.inference_accounting_context import (
    InferenceIdentity,
    current_accounting_scope,
    inference_accounting_scope,
    inference_accounting_turn,
)
from entities_api.clients.unified_async_client import AsyncUnifiedInferenceClient


async def _client():
    client = AsyncUnifiedInferenceClient(
        "synthetic-secret", "https://example.invalid/v1"
    )
    await client.client.aclose()

    async def handler(request):
        payload = json.loads(request.content)
        assert set(payload) == {"messages", "model", "temperature", "stream"}
        await asyncio.sleep(0)
        return httpx.Response(
            200,
            text=(
                'data: {"id":"response","choices":[{"delta":{"content":"hello"}}]}\n\n'
                'data: {"id":"response","choices":[],"usage":'
                '{"prompt_tokens":8,"completion_tokens":2}}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


def test_automatic_meter_and_request_isolation():
    observations = []

    def sink(identity, meter):
        observations.append((identity, meter))

    async def main():
        client = await _client()

        async def request(owner, run):
            identity = InferenceIdentity(
                owner, "together-ai/test", "pkey-" + owner, run
            )
            async with inference_accounting_scope(identity, sink=sink):
                for _ in range(2):
                    async with inference_accounting_turn():
                        frames = [
                            frame
                            async for frame in client.stream_chat_completion([], "test")
                        ]
                        assert frames[-1]["_projectdavid_sse_done"]
            assert current_accounting_scope() is None

        try:
            await asyncio.gather(request("owner-a", "run-a"), request("owner-b", None))
        finally:
            await client.aclose()

    asyncio.run(main())
    assert len(observations) == 4
    assert len({meter.attempt_id for _, meter in observations}) == 4
    for identity, meter in observations:
        assert identity.provider_key_id == "pkey-" + identity.owner_user_id
        assert identity.run_id == (
            "run-a" if identity.owner_user_id == "owner-a" else None
        )
        assert meter.status == "completed"
        assert meter.usage.total_tokens == 10


def test_turn_closes_abandoned_stream_and_reports_once():
    records = []

    async def main():
        client = await _client()
        try:
            async with inference_accounting_scope(
                InferenceIdentity("owner", "hyperbolic/test"),
                sink=lambda identity, meter: records.append(meter),
            ):
                async with inference_accounting_turn():
                    raw = client.stream_chat_completion([], "test")
                    await anext(raw)
                    await anext(raw)
                    assert records == []
                    # Deliberately leave the wrapper suspended, as a downstream
                    # normalizer might when cancellation breaks iteration.
                assert len(records) == 1
                assert records[0].status == "closed"
                assert records[0].usage.total_tokens == 10
                await raw.aclose()
                assert len(records) == 1
        finally:
            await client.aclose()

    asyncio.run(main())


def test_done_frame_is_completed_even_if_consumer_does_not_resume():
    records = []

    async def main():
        client = await _client()
        try:
            async with inference_accounting_scope(
                InferenceIdentity("owner", "together-ai/test"),
                sink=lambda identity, meter: records.append(meter),
            ):
                raw = client.stream_chat_completion([], "test")
                while not (await anext(raw)).get("_projectdavid_sse_done"):
                    pass
            assert len(records) == 1
            assert records[0].status == "completed"
            await raw.aclose()
        finally:
            await client.aclose()

    asyncio.run(main())


def test_unsupported_and_unscoped_requests_do_not_emit(caplog):
    async def main():
        client = await _client()
        try:
            async with inference_accounting_scope(
                InferenceIdentity("owner", "vllm/test"),
                sink=lambda *_: pytest.fail("unexpected observation"),
            ):
                assert current_accounting_scope() is None
                assert [
                    frame async for frame in client.stream_chat_completion([], "test")
                ]
            assert [frame async for frame in client.stream_chat_completion([], "test")]
        finally:
            await client.aclose()

    with caplog.at_level(logging.INFO, logger="projectdavid.inference_usage"):
        asyncio.run(main())
    assert "INFERENCE_USAGE" not in caplog.text


def test_diagnostic_record_contains_no_prompt_or_secret(caplog):
    async def main():
        client = await _client()
        try:
            async with inference_accounting_scope(
                InferenceIdentity("owner", "hyperbolic/test", "pkey-test")
            ):
                async for _ in client.stream_chat_completion(
                    [{"role": "user", "content": "private-prompt"}], "test"
                ):
                    pass
        finally:
            await client.aclose()

    with caplog.at_level(logging.INFO, logger="projectdavid.inference_usage"):
        asyncio.run(main())
    records = [
        json.loads(record.getMessage().split(" ", 1)[1])
        for record in caplog.records
        if record.getMessage().startswith("INFERENCE_USAGE ")
    ]
    assert len(records) == 1
    assert records[0]["owner_user_id"] == "owner"
    assert records[0]["provider"] == "hyperbolic"
    assert records[0]["run_id"] is None
    assert records[0]["usage"]["total_tokens"] == 10
    assert "private-prompt" not in caplog.text
    assert "synthetic-secret" not in caplog.text
    assert "hello" not in caplog.text


def test_sink_failure_does_not_replace_inference_result(caplog):
    def sink(*_):
        raise RuntimeError("private-error-details")

    async def main():
        client = await _client()
        try:
            async with inference_accounting_scope(
                InferenceIdentity("owner", "hyperbolic/test"), sink=sink
            ):
                frames = [f async for f in client.stream_chat_completion([], "test")]
            assert frames[-1]["_projectdavid_sse_done"]
            assert current_accounting_scope() is None
        finally:
            await client.aclose()

    asyncio.run(main())
    assert "observation sink failed" in caplog.text
    assert "private-error-details" not in caplog.text


def test_cancellation_scope_closes_suspended_transport():
    records = []

    async def main():
        client = await _client()
        raw = None
        try:
            with CancelScope() as cancel:
                async with inference_accounting_scope(
                    InferenceIdentity("owner", "hyperbolic/test"),
                    sink=lambda identity, meter: records.append(meter),
                ):
                    raw = client.stream_chat_completion([], "test")
                    await anext(raw)
                    cancel.cancel()
                    await asyncio.sleep(0)
            assert len(records) == 1
            assert records[0].status == "closed"
            assert records[0].usage is None
            assert current_accounting_scope() is None
        finally:
            if raw is not None:
                await raw.aclose()
            await client.aclose()

    asyncio.run(main())


def test_legacy_and_src_import_paths_share_accounting_context():
    # Some workers import entities_api, while the runtime diagnostic probe
    # imports src.api.entities_api. Both must use the same scope.
    from src.api.entities_api.clients.unified_async_client import (
        AsyncUnifiedInferenceClient as AlternateClient,
    )

    records = []

    async def main():
        client = AlternateClient("synthetic-secret", "https://example.invalid/v1")
        await client.client.aclose()
        client.client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    text='data: {"usage":{"prompt_tokens":2,"completion_tokens":1}}\n\n'
                    "data: [DONE]\n\n",
                )
            )
        )
        try:
            async with inference_accounting_scope(
                InferenceIdentity("owner", "together-ai/test"),
                sink=lambda identity, meter: records.append(meter),
            ):
                async for _ in client.stream_chat_completion([], "test"):
                    pass
        finally:
            await client.aclose()

    asyncio.run(main())
    assert len(records) == 1
    assert records[0].usage.total_tokens == 3
