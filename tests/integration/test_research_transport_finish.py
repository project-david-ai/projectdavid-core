"""Offline SSE transport regression. No live provider traffic."""

import asyncio
import json

import httpx
import pytest

from src.api.entities_api.clients.unified_async_client import (
    AsyncUnifiedInferenceClient,
)
from src.api.entities_api.clients.delta_normalizer import DeltaNormalizer


def sse(delta, reason=None, space=True):
    return (
        "data:"
        + (" " if space else "")
        + json.dumps({"choices": [{"delta": delta, "finish_reason": reason}]})
    )


TEXT = sse({"content": "Final findings."})
NATIVE = sse(
    {
        "tool_calls": [
            {
                "index": 0,
                "id": "call_x",
                "function": {
                    "name": "perform_web_search",
                    "arguments": '{"query":"test"}',
                },
            }
        ]
    }
)
INCOMPLETE = sse(
    {
        "tool_calls": [
            {
                "index": 0,
                "function": {"name": "perform_web_search", "arguments": '{"query":'},
            }
        ]
    }
)
DONE = "data: [DONE]"


async def collect(lines, strict=False):
    client = AsyncUnifiedInferenceClient("test-only", "https://example.invalid")
    await client.aclose()
    client.client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                text="\n\n".join(lines) + "\n\n",
                headers={"Content-Type": "text/event-stream"},
            )
        )
    )
    try:
        return [
            frame
            async for frame in DeltaNormalizer.async_iter_deltas(
                client.stream_chat_completion([], "test/model"),
                "test-run",
                strict_native_tool_calls=strict,
            )
        ]
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    "lines, expected",
    [
        ([TEXT, sse({}, "stop"), DONE], "stop"),
        ([TEXT, DONE], "stop"),
        ([sse({"content": "Final findings."}, space=False), "data:[DONE]"], "stop"),
        ([TEXT], None),
        ([TEXT, sse({}, "length"), DONE], "length"),
        ([TEXT, sse({}, "content_filter"), DONE], "content_filter"),
        ([TEXT, "data: {bad", DONE], "malformed_sse"),
        ([TEXT, "data: {bad", sse({}, "stop")], "malformed_sse"),
        ([NATIVE, DONE], "tool_calls"),
        ([INCOMPLETE, DONE], None),
        ([sse({"content": '<fc>{"name":"test"'}), DONE], None),
        ([NATIVE, sse({}, "tool_calls"), DONE], "tool_calls"),
    ],
    ids=[
        "explicit-stop",
        "done-only",
        "no-space",
        "bare-eof",
        "length",
        "content-filter",
        "malformed-done",
        "malformed-eof",
        "native-complete",
        "native-incomplete",
        "unfinished-xml",
        "explicit-native",
    ],
)
def test_finish_reason(lines, expected):
    frames = asyncio.run(collect(lines))
    assert frames[-1]["type"] == "provider_finish"
    assert frames[-1]["reason"] == expected


def test_strict_native_still_requires_tool_calls_reason():
    with pytest.raises(ValueError, match="without tool_calls finish"):
        asyncio.run(collect([NATIVE, DONE], strict=True))


def test_provider_error_is_not_completion():
    with pytest.raises(RuntimeError, match="Provider returned an error"):
        asyncio.run(collect(['data: {"error":{"message":"failed"}}', DONE]))
