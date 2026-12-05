"""Regression tests for display-only fenced JSON in provider deltas."""

import asyncio
import json

import pytest
from entities_api.clients import delta_normalizer as normalizer


@pytest.fixture(params=[False, True], ids=["python", "rust"])
def parser(request, monkeypatch):
    if request.param and not normalizer._RS_AVAILABLE:
        pytest.skip("Rust accelerator unavailable")
    monkeypatch.setattr(normalizer, "_RS_AVAILABLE", request.param)
    return normalizer.DeltaNormalizer


def normalize(parser, parts, native_calls=None):
    async def raw():
        for part in parts:
            yield {"choices": [{"delta": {"content": part}}]}
        if native_calls:
            yield {"choices": [{"delta": {"tool_calls": native_calls}}]}
        yield {
            "choices": [
                {
                    "delta": {},
                    "finish_reason": ("tool_calls" if native_calls else "stop"),
                }
            ]
        }
        yield {"_projectdavid_sse_done": True}

    async def collect():
        return [event async for event in parser.async_iter_deltas(raw(), "test-run")]

    return asyncio.run(collect())


def visible(events):
    return "".join(e["content"] for e in events if e["type"] == "content")


@pytest.mark.parametrize(
    "text",
    [
        'Here is an example:\n\n```json\n{"name":"Alice","age":30}\n```\n\nExplanation.',
        '```json\n{"name":"demo","arguments":{"text":"<fc>literal</fc>"}}\n```',
        'Before\n```json\n{"name":"José","value":"東京"}\n```\nAfter',
        '```json\n{"name":"Alice"}\n``',
        "Inline backticks: (`) and (``) and (```).",
    ],
)
def test_markdown_content_survives_fragmentation(parser, text):
    # Every two-chunk split, one-character chunks, and a single whole chunk.
    partitions = [[text], list(text)] + [
        [text[:i], text[i:]] for i in range(1, len(text))
    ]
    for parts in partitions:
        events = normalize(parser, parts)
        assert visible(events) == text, parts
        assert not any(e["type"] in {"call_arguments", "tool_call"} for e in events)
        assert events[-1]["reason"] == "stop"


@pytest.mark.parametrize(
    "start,end",
    [
        ("<fc>", "</fc>"),
        ("<tool_call>", "</tool_call>"),
        ("<tool_code>", "</tool_code>"),
    ],
)
def test_explicit_tool_protocol_is_preserved(parser, start, end):
    prefix = '```json\n{"example":true}\n```\n'
    body = '{"name":"demo","arguments":{"value":1}}'
    events = normalize(parser, list(prefix + start + body + end + "After"))
    assert visible(events) == prefix + "After"
    calls = [e["content"] for e in events if e["type"] == "tool_call"]
    assert len(calls) == 1
    assert calls[0]["name"] == "demo"
    assert json.loads(calls[0]["arguments"]) == {"value": 1}


def test_native_tool_protocol_is_preserved(parser):
    calls = [
        {
            "index": 0,
            "id": "call_test",
            "function": {"name": "demo", "arguments": '{"value":1}'},
        }
    ]
    events = normalize(parser, [], native_calls=calls)
    actual = [e["content"] for e in events if e["type"] == "tool_call"]
    assert len(actual) == 1
    assert actual[0]["name"] == "demo"
    assert json.loads(actual[0]["arguments"]) == {"value": 1}
