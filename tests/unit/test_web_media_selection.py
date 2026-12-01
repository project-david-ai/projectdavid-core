import asyncio
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.api.entities_api.services.web_media_selection import (
    WebMediaFrame,
    is_untrusted_media_frame,
    media_events,
    resolve_media_records,
    selected_media_ids,
)


def record(kind="image", url="https://example.org/image.jpg"):
    digest = hashlib.sha256(f"{kind}:{url}".encode()).hexdigest()
    return {
        "id": f"{kind}_{digest}",
        "type": f"{kind}_result",
        "title": "Bridge",
        "engine": "test",
        "source_url": "https://example.org/source",
        f"{kind}_url": url,
        "thumbnail_url": "https://example.org/preview.jpg?size=small",
        "iframe_src": "https://example.org/untrusted-embed",
    }


def marker(item):
    return f"[[media:{item['id']}]]"


def tool_message(items, **kwargs):
    values = dict(
        role="tool",
        thread_id="thread_1",
        assistant_id="asst_1",
        tool_call_id="call_1",
        meta_data={
            "action_id": "action_1",
            "is_error": False,
            "web_media": {"run_id": "run_1", "results": items},
        },
    )
    values.update(kwargs)
    return SimpleNamespace(**values)


def action(**kwargs):
    values = dict(
        run_id="run_1",
        tool_call_id="call_1",
        tool_name="perform_web_search",
        status="completed",
    )
    values.update(kwargs)
    return SimpleNamespace(**values)


def resolve(items, messages, lookup_action=None):
    return resolve_media_records(
        items,
        messages,
        run_id="run_1",
        thread_id="thread_1",
        assistant_id="asst_1",
        lookup_action=lookup_action or (lambda _: action()),
    )


def test_select_in_order_deduplicate_and_bound():
    items = [record(url=f"https://example.org/{i}") for i in range(10)]
    text = "\n".join(marker(item) for item in [items[1], items[1], *items])
    assert selected_media_ids(text) == [items[i]["id"] for i in (1, 0, 2, 3, 4, 5)]


@pytest.mark.parametrize("tag", ["think", "plan", "decision", "fc"])
def test_hidden_protocol_blocks_not_selected(tag):
    item = record()
    assert selected_media_ids(f"<{tag}>\n{marker(item)}\n</{tag}>") == []
    assert selected_media_ids(f"<{tag}>\n{marker(item)}") == []


@pytest.mark.parametrize("fence", ["```", "~~~"])
def test_code_fences_not_selected(fence):
    item = record()
    assert selected_media_ids(f"{fence}text\n{marker(item)}\n{fence}") == []
    text = f"{fence}\n{marker(item)}\n{fence}\n{marker(item)}"
    assert selected_media_ids(text) == [item["id"]]


def test_only_exact_standalone_markers():
    item = record()
    assert selected_media_ids(f"Example: {marker(item)}") == []
    assert selected_media_ids("[[media:https://example.org/image.jpg]]") == []
    assert selected_media_ids(marker(item)) == [item["id"]]


def test_records_selected_from_metadata_not_model_text():
    image = record()
    video = record("video", "https://example.org/video")
    invented = record(url="https://example.org/invented")
    selected = resolve(
        [video["id"], invented["id"], image["id"]],
        [tool_message([image, video])],
    )
    assert [r["id"] for r in selected] == [video["id"], image["id"]]
    assert all(r["tool_call_id"] == "call_1" for r in selected)
    assert all(r["action_id"] == "action_1" for r in selected)
    assert all("iframe_src" not in r for r in selected)
    assert selected[1]["thumbnail_url"] == image["thumbnail_url"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"role": "assistant"},
        {"thread_id": "thread_other"},
        {"assistant_id": "asst_other"},
        {"tool_call_id": None},
    ],
)
def test_wrong_message_scope_rejected(overrides):
    item = record()
    assert resolve([item["id"]], [tool_message([item], **overrides)]) == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"run_id": "run_other"},
        {"status": "failed"},
        {"tool_name": "read_web_page"},
        {"tool_call_id": "call_other"},
    ],
)
def test_wrong_action_scope_rejected(overrides):
    item = record()
    assert (
        resolve([item["id"]], [tool_message([item])], lambda _: action(**overrides))
        == []
    )


def test_missing_action_rejected():
    item = record()
    assert resolve([item["id"]], [tool_message([item])], lambda _: None) == []


@pytest.mark.parametrize("failure", ["other_run", "failed", "missing_action"])
def test_wrong_metadata_rejected(failure):
    item = record()
    message = tool_message([item])
    if failure == "other_run":
        message.meta_data["web_media"]["run_id"] = "run_other"
    elif failure == "failed":
        message.meta_data["is_error"] = True
    else:
        message.meta_data.pop("action_id")
    assert resolve([item["id"]], [message]) == []


@pytest.mark.parametrize(
    "url", ["javascript:alert(1)", "https://user:pass@example.org/a"]
)
def test_invalid_urls_rejected(url):
    item = record(url=url)
    assert resolve([item["id"]], [tool_message([item])]) == []


def test_mutated_target_cannot_reuse_id():
    item = record()
    item["image_url"] = "https://example.org/changed.jpg"
    assert resolve([item["id"]], [tool_message([item])]) == []


def test_media_events_project_persisted_selection():
    item = record()
    results = resolve([item["id"]], [tool_message([item])])
    metadata = {"web_media": {"run_id": "run_1", "results": results}}
    events = media_events("run_1", metadata)
    assert len(events) == 1
    assert isinstance(events[0], WebMediaFrame)
    assert events[0] == {
        "type": "web_media",
        "run_id": "run_1",
        "origin_run_id": "run_1",
        "tool_call_id": "call_1",
        "results": results,
    }
    assert media_events("run_other", metadata) == []


def test_only_runtime_typed_frame_trusted():
    payload = {"type": "web_media", "results": []}
    assert is_untrusted_media_frame(payload)
    assert is_untrusted_media_frame(json.dumps(payload))
    assert is_untrusted_media_frame(r'{"type":"web_\u006dedia","results":[]}')
    assert not is_untrusted_media_frame(WebMediaFrame(payload))
    assert not is_untrusted_media_frame(
        json.dumps({"type": "content", "content": json.dumps(payload)})
    )


def test_finalization_association_after_persistence(monkeypatch):
    from src.api.entities_api.orchestration.mixins import (
        consumer_tool_handlers_mixin as consumer,
    )

    async def run_sync(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setattr(consumer, "run_tracked_sync", run_sync)
    worker = consumer.ConsumerToolHandlersMixin()
    worker._active_run_id = "run_1"
    worker.get_function_call_state = lambda: []
    item = record()
    results = resolve([item["id"]], [tool_message([item])])
    worker._save_assistant_message = Mock(
        return_value=SimpleNamespace(
            meta_data={"web_media": {"run_id": "run_1", "results": results}}
        )
    )
    asyncio.run(
        worker.finalize_conversation(marker(item), "thread_1", "asst_1", "run_1")
    )
    assert (
        worker._save_assistant_message.call_args.kwargs["web_media_run_id"] == "run_1"
    )
    assert worker._pending_web_media_events[0]["results"] == results


@pytest.mark.parametrize(
    "role,batch", [("worker", []), (None, [{"name": "perform_web_search"}])]
)
def test_research_and_tool_turns_do_not_select(monkeypatch, role, batch):
    from src.api.entities_api.orchestration.mixins import (
        consumer_tool_handlers_mixin as consumer,
    )

    async def run_sync(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setattr(consumer, "run_tracked_sync", run_sync)
    worker = consumer.ConsumerToolHandlersMixin()
    worker._active_run_id = "run_1"
    worker._research_output_role = role
    worker.get_function_call_state = lambda: batch
    worker._save_assistant_message = Mock()
    asyncio.run(
        worker.finalize_conversation(marker(record()), "thread_1", "asst_1", "run_1")
    )
    assert "web_media_run_id" not in worker._save_assistant_message.call_args.kwargs
    assert not hasattr(worker, "_pending_web_media_events")


def test_terminal_order_and_one_time_delivery():
    from src.api.entities_api.orchestration.engine.orchestrator_core import (
        OrchestratorCore,
    )

    worker = SimpleNamespace(
        _pending_web_media_events=[WebMediaFrame(type="web_media")]
    )
    worker._take_web_media_events = lambda: OrchestratorCore._take_web_media_events(
        worker
    )
    assert (
        OrchestratorCore._web_media_before_completion(worker, '{"type":"content"}')
        == []
    )
    complete = '{"type":"status","status":"complete"}'
    assert OrchestratorCore._web_media_before_completion(worker, complete) == [
        {"type": "web_media"}
    ]
    assert OrchestratorCore._web_media_before_completion(worker, complete) == []
    worker._pending_web_media_events = [WebMediaFrame(type="web_media")]
    assert (
        OrchestratorCore._web_media_before_completion(worker, '{"type":"error"}') == []
    )
    assert worker._pending_web_media_events == []


def test_reply_media_saved_with_assistant_message(monkeypatch):
    from unittest.mock import MagicMock

    from src.api.entities_api.services import actions_service, message_service

    item = record()
    db = MagicMock()
    db.get.side_effect = lambda model, key: (
        SimpleNamespace(
            thread_id="thread_1",
            assistant_id="asst_1",
            user_id="user_1",
            status="in_progress",
        )
        if model is message_service.Run
        else SimpleNamespace(owner_id="user_1")
    )
    query = db.query.return_value.filter.return_value.order_by.return_value
    query.yield_per.return_value = [tool_message([item])]
    session = MagicMock()
    session.return_value.__enter__.return_value = db
    monkeypatch.setattr(message_service, "SessionLocal", session)
    monkeypatch.setattr(
        message_service,
        "validator",
        SimpleNamespace(MessageRead=SimpleNamespace(model_validate=lambda obj: obj)),
    )
    monkeypatch.setattr(
        actions_service,
        "ActionService",
        lambda: SimpleNamespace(get_action=lambda _: action()),
    )
    saved = message_service.MessageService().save_assistant_message_chunk(
        "thread_1",
        marker(item),
        "assistant",
        "asst_1",
        "asst_1",
        True,
        web_media_run_id="run_1",
    )
    assert saved.content == marker(item)
    assert saved.meta_data["web_media"]["run_id"] == "run_1"
    assert saved.meta_data["web_media"]["results"][0]["id"] == item["id"]
    db.add.assert_called_once_with(saved)
    db.commit.assert_called_once()
