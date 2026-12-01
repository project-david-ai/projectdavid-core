import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.api.entities_api.orchestration.mixins import web_search_mixin as web


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(
        web,
        "ToolValidator",
        lambda: SimpleNamespace(validate_args=lambda *args: None),
    )
    instance = web.WebSearchMixin()
    instance._native_exec = SimpleNamespace(
        create_action=AsyncMock(return_value=SimpleNamespace(id="action_1")),
        submit_tool_output=AsyncMock(),
        submit_failed_tool_execution=AsyncMock(),
        update_action_status=AsyncMock(),
        assert_execution_active=AsyncMock(),
    )
    client = SimpleNamespace(
        format_for_agent=AsyncMock(return_value="Text results"),
        search_media=AsyncMock(
            side_effect=lambda query, kind, count: [
                {
                    "id": kind + "_1",
                    "type": kind + "_result",
                    "title": "Bridge",
                    "source_url": "https://example.org/source",
                    kind + "_url": "https://example.org/media",
                }
            ]
        ),
    )
    monkeypatch.setattr(web, "SearxNGClient", lambda: client)
    return instance, client


def collect(worker, args):
    async def scenario():
        return [
            json.loads(e)
            async for e in worker.handle_perform_web_search(
                thread_id="thread_1",
                run_id="run_1",
                assistant_id="asst_1",
                arguments_dict=args,
                tool_call_id="call_1",
            )
        ]

    return asyncio.run(scenario())


def test_legacy_text_contract(worker):
    instance, client = worker
    events = collect(instance, {"query": "Bridge"})
    assert events[-1]["status"] == "success"
    client.format_for_agent.assert_awaited_once_with(
        query="Bridge", count=10, query_tier=1
    )
    client.search_media.assert_not_awaited()
    output = instance._native_exec.submit_tool_output.call_args.kwargs
    assert output["content"] == "Text results"
    assert "web_media" not in output
    assert instance._research_sessions["run_1"]["search_performed"]


@pytest.mark.parametrize("kind", ["image", "video"])
def test_media_only_does_not_create_text_research(worker, kind):
    instance, client = worker
    events = collect(instance, {"query": "Bridge", "content_types": [kind]})
    assert events[-1]["status"] == "success"
    client.format_for_agent.assert_not_awaited()
    assert "run_1" not in instance._research_sessions
    output = instance._native_exec.submit_tool_output.call_args.kwargs
    assert output["web_media"]["run_id"] == "run_1"
    assert output["web_media"]["results"][0]["type"] == kind + "_result"
    assert "https://example.org" not in output["content"]
    assert kind + "_1" in output["content"]
    assert output["is_error"] is False


def test_mixed_search_preserves_text_requirements(worker):
    instance, client = worker
    collect(instance, {"query": "Bridge", "content_types": ["text", "image", "video"]})
    output = instance._native_exec.submit_tool_output.call_args.kwargs
    assert "Text results" in output["content"]
    assert len(output["web_media"]["results"]) == 2
    assert instance._research_sessions["run_1"]["search_performed"]
    assert asyncio.run(instance._validate_research_completeness("run_1"))[0] is False


@pytest.mark.parametrize("bad", [None, [], "image", ["image", "image"], ["news"], [{}]])
def test_invalid_content_types(worker, bad):
    instance, client = worker
    events = collect(instance, {"query": "Bridge", "content_types": bad})
    assert events[-1]["status"] == "error"
    instance._native_exec.create_action.assert_not_awaited()
    client.search_media.assert_not_awaited()


def test_research_cannot_request_media(worker):
    instance, client = worker
    instance._research_output_role = "worker"
    events = collect(instance, {"query": "Bridge", "content_types": ["image"]})
    assert events[-1]["status"] == "error"
    client.search_media.assert_not_awaited()


def test_media_failure_does_not_claim_success(worker):
    instance, client = worker
    client.search_media.side_effect = RuntimeError("offline")
    events = collect(instance, {"query": "Bridge", "content_types": ["image"]})
    assert events[-1]["status"] == "warning"
    output = instance._native_exec.submit_tool_output.call_args.kwargs
    assert output["is_error"] is True
    assert "web_media" not in output


def test_partial_success_keeps_media(worker):
    instance, client = worker
    client.format_for_agent.return_value = "❌ offline"
    collect(instance, {"query": "Bridge", "content_types": ["text", "image"]})
    output = instance._native_exec.submit_tool_output.call_args.kwargs
    assert "Search returned no usable response." in output["content"]
    assert output["web_media"]["results"]


@pytest.mark.parametrize("kind,count", [("image", 3), ("video", 1), ("image", 6)])
def test_media_count_forwarded(worker, kind, count):
    instance, client = worker
    events = collect(
        instance, {"query": "Bridge", "content_types": [kind], "count": count}
    )
    assert events[-1]["status"] == "success"
    client.search_media.assert_awaited_once_with("Bridge", kind, count=count)
    output = instance._native_exec.submit_tool_output.call_args.kwargs
    assert f"{kind}: 1/{count} returned" in output["content"]
    assert output["web_media"]["results"]


@pytest.mark.parametrize("bad", [None, True, False, 0, 7, -1, 1.0, "1", [], {}])
def test_invalid_media_count(worker, bad):
    instance, client = worker
    events = collect(
        instance, {"query": "Bridge", "content_types": ["video"], "count": bad}
    )
    assert events[-1]["status"] == "error"
    instance._native_exec.create_action.assert_not_awaited()
    client.search_media.assert_not_awaited()


def test_default_media_count(worker):
    instance, client = worker
    collect(instance, {"query": "Bridge", "content_types": ["video"]})
    client.search_media.assert_awaited_once_with("Bridge", "video", count=3)


def test_count_does_not_change_text_search(worker):
    instance, client = worker
    collect(instance, {"query": "Bridge", "count": 1})
    client.format_for_agent.assert_awaited_once_with(
        query="Bridge", count=10, query_tier=1
    )
    client.search_media.assert_not_awaited()


def test_count_does_not_enable_research_media(worker):
    instance, client = worker
    instance._research_output_role = "worker"
    events = collect(
        instance, {"query": "Bridge", "content_types": ["video"], "count": 1}
    )
    assert events[-1]["status"] == "error"
    client.search_media.assert_not_awaited()


def test_mixed_count_applies_only_to_media(worker):
    instance, client = worker
    collect(
        instance,
        {"query": "Bridge", "content_types": ["text", "image", "video"], "count": 1},
    )
    client.format_for_agent.assert_awaited_once_with(
        query="Bridge", count=10, query_tier=1
    )
    assert [call.kwargs["count"] for call in client.search_media.await_args_list] == [
        1,
        1,
    ]
    output = instance._native_exec.submit_tool_output.call_args.kwargs
    assert "image: 1/1 returned, video: 1/1 returned" in output["content"]


def test_media_count_schema_is_not_exposed_to_research():
    from src.api.entities_api.platform_tools.definitions.web_search.perform_web_search import (
        perform_web_search,
        perform_web_search_text,
    )

    params = perform_web_search["function"]["parameters"]
    count = params["properties"]["count"]
    assert count["type"] == "integer"
    assert count["minimum"] == 1
    assert count["maximum"] == 6
    assert params["required"] == ["query"]
    research = perform_web_search_text["function"]["parameters"]
    assert set(research["properties"]) == {"query"}
