"""Ordinary GPT-OSS web turns publish only committed answer content."""

import ast
import asyncio
import importlib.util
import json
import logging
import re
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

ROOT = Path(__file__).resolve().parents[2] / "src/api/entities_api/orchestration"


def load_method(file, class_name, name, namespace):
    path = ROOT / file
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    method = next(n for n in cls.body if getattr(n, "name", None) == name)
    method.decorator_list = []
    future = ast.parse("from __future__ import annotations").body
    exec(
        compile(ast.Module(body=[*future, method], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return namespace[name]


@pytest.fixture
def worker_factory():
    log = logging.getLogger(__name__)
    stream = load_method(
        "workers/base_workers/gpt_oss_base.py",
        "GptOssBaseWorker",
        "stream",
        {
            "asyncio": asyncio,
            "json": json,
            "re": re,
            "uuid": uuid,
            "LOG": log,
            "is_multimodal": lambda ctx: False,
            "get_delegated_model": lambda **kw: "model",
            "StatusEnum": SimpleNamespace(
                completed=SimpleNamespace(value="completed"),
                pending_action=SimpleNamespace(value="pending_action"),
            ),
        },
    )
    accumulate = load_method(
        "engine/orchestrator_core.py",
        "OrchestratorCore",
        "_handle_chunk_accumulation",
        {},
    )
    normalize = load_method(
        "mixins/tool_routing_mixin.py",
        "ToolRoutingMixin",
        "normalize_structured_function_calls",
        {"json": json, "uuid": uuid, "LOG": log},
    )
    route = load_method(
        "mixins/tool_routing_mixin.py",
        "ToolRoutingMixin",
        "set_structured_function_calls",
        {},
    )
    prepare = load_method(
        "mixins/context_mixin.py",
        "ContextMixin",
        "prepare_native_tool_context",
        {"json": json, "LOG": log},
    )
    worker_type = type(
        "Worker",
        (),
        {
            "stream": stream,
            "prepare_native_tool_context": prepare,
            "_handle_chunk_accumulation": accumulate,
            "normalize_structured_function_calls": staticmethod(normalize),
            "set_structured_function_calls": route,
        },
    )

    def make(
        chunks,
        *,
        web=True,
        native_web=False,
        engineer=False,
        junior=False,
        research=False,
        deep=False,
        role=None,
        legacy=False,
        cancel=False,
        fail=False,
    ):
        w = worker_type()
        w.assistant_config = {
            "web_access": web,
            "deep_research": deep,
            "is_research_worker": research,
            "is_engineer": engineer,
            "meta_data": {"junior_engineer": junior},
            "tools": [{"type": "web_search"}] if native_web else [],
        }
        w._research_output_role = role
        w._batfish_owner_user_id = None
        w.USE_NATIVE_TOOLS = not legacy
        w.EXPLICIT_HARMONY_STOP = False
        w.CAPTURE_RESEARCH_WIRE = False
        w.RECOVER_TOGETHER_WIRE = False
        w._native_exec = SimpleNamespace(
            retrieve_run=AsyncMock(
                return_value=SimpleNamespace(user_id="user", meta_data={})
            ),
            update_run_fields=AsyncMock(),
            update_run_status=AsyncMock(),
        )
        w._ensure_config_loaded = AsyncMock()
        w._handle_role_based_identity_swap = AsyncMock()
        tools = [{"type": "function", "function": {"name": "code_interpreter"}}]
        if web or native_web:
            tools.append(
                {"type": "function", "function": {"name": "perform_web_search"}}
            )
        w._set_up_context_window = AsyncMock(
            return_value=[{"role": "system", "content": "tools:\n" + json.dumps(tools)}]
        )
        w._get_client_instance = Mock(
            return_value=SimpleNamespace(stream_chat_completion=Mock())
        )
        w.set_function_call_state = Mock()
        w.set_tool_response_state = Mock()
        w.parse_and_set_function_calls = Mock(return_value=[CALL] if legacy else [])
        w.finalize_conversation = AsyncMock(
            side_effect=RuntimeError("save failed") if fail else None
        )
        w.stop = asyncio.Event()
        w.start_cancellation_monitor = Mock(return_value=w.stop)
        w.events = []
        w.before_eof = []

        async def deltas(*args):
            for chunk in chunks:
                yield {**chunk, "run_id": "run"}
            w.before_eof[:] = w.events
            if cancel:
                w.stop.set()

        w._provider_deltas = deltas
        return w

    return make


CALL = {
    "id": "call_1",
    "name": "perform_web_search",
    "arguments": {"query": "bridge", "content_types": ["image"]},
}


def content(text):
    return {"type": "content", "content": text}


def texts(events):
    return [e["content"] for e in events if e["type"] == "content"]


async def collect(w):
    async for frame in w.stream(
        "thread",
        None,
        "run",
        "assistant",
        "model",
        api_key="test",
        project_david_api_key="test",
    ):
        w.events.append(json.loads(frame))


@pytest.mark.parametrize(
    "legacy,web,native_web",
    [(False, True, False), (True, True, False), (False, False, True)],
)
def test_tool_turn_discards_speculative_prose(worker_factory, legacy, web, native_web):
    tool = (
        {"type": "call_arguments", "content": json.dumps(CALL)}
        if legacy
        else {"type": "tool_call", "content": CALL}
    )
    w = worker_factory(
        [
            content("[[media:image:0]]"),
            {"type": "reasoning", "content": "searching"},
            tool,
            content("No video"),
        ],
        legacy=legacy,
        web=web,
        native_web=native_web,
    )
    asyncio.run(collect(w))
    assert texts(w.events) == []
    assert any(e["type"] == "reasoning" for e in w.before_eof)
    manifest = json.loads(w.finalize_conversation.await_args.args[0])
    assert manifest[0]["id"] == "call_1"
    w._native_exec.update_run_status.assert_awaited_once_with("run", "pending_action")
    assert not any(e.get("status") == "complete" for e in w.events)


@pytest.mark.parametrize("web,native_web", [(True, False), (False, True)])
def test_final_content_released_once_after_persistence(worker_factory, web, native_web):
    w = worker_factory(
        [content("[[media:"), content("image_123]]"), content("\n")],
        web=web,
        native_web=native_web,
    )
    asyncio.run(collect(w))
    assert texts(w.before_eof) == []
    assert texts(w.events) == ["[[media:image_123]]\n"]
    assert w.finalize_conversation.await_args.args[0] == texts(w.events)[0]
    assert w.events[-1]["status"] == "complete"
    assert w.events[-2]["type"] == "content"


@pytest.mark.parametrize(
    "options",
    [
        {"web": False},
        {"research": True},
        {"deep": True},
        {"role": "worker"},
        {"web": False, "native_web": True, "research": True},
        {"web": False, "native_web": True, "deep": True},
        {"web": False, "native_web": True, "role": "worker"},
        {"web": False, "native_web": True, "engineer": True},
        {"web": False, "native_web": True, "junior": True},
    ],
)
def test_other_roles_keep_live_tokens(worker_factory, options):
    w = worker_factory([content("hello"), content(" world")], **options)
    asyncio.run(collect(w))
    assert texts(w.before_eof) == ["hello", " world"]
    assert texts(w.events) == ["hello", " world"]


@pytest.mark.parametrize("web,native_web", [(True, False), (False, True)])
def test_failed_persistence_does_not_release_content(worker_factory, web, native_web):
    w = worker_factory([content("draft")], fail=True, web=web, native_web=native_web)
    with pytest.raises(RuntimeError, match="save failed"):
        asyncio.run(collect(w))
    assert not texts(w.events)
    w._native_exec.update_run_status.assert_not_awaited()


@pytest.mark.parametrize("web,native_web", [(True, False), (False, True)])
def test_cancel_at_eof_does_not_release_content(worker_factory, web, native_web):
    w = worker_factory([content("draft")], cancel=True, web=web, native_web=native_web)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(collect(w))
    assert not texts(w.events)
    w.finalize_conversation.assert_not_awaited()


def test_empty_final_has_no_content_frame(worker_factory):
    w = worker_factory([])
    asyncio.run(collect(w))
    assert not texts(w.events)
    assert w.events[-1]["status"] == "complete"


@pytest.fixture
def wire_worker(worker_factory, monkeypatch):
    # Use the actual wire capture and worker stream; simulate provider SSE and
    # only the normalized content/error boundary, without network or database.
    name = "entities_api.clients.gpt_oss_wire"
    path = ROOT.parent / "clients/gpt_oss_wire.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, name, module)

    def make(frames, *, together=True, **options):
        w = worker_factory([], **options)
        w.CAPTURE_RESEARCH_WIRE = True
        w.EXPLICIT_HARMONY_STOP = True
        w.RECOVER_TOGETHER_WIRE = together
        tools = (
            [
                {
                    "type": "function",
                    "function": {
                        "name": "perform_web_search",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string"},
                                "content_types": {
                                    "type": "array",
                                    "items": {"enum": ["text", "image", "video"]},
                                },
                            },
                            "required": ["query"],
                        },
                    },
                }
            ]
            if options.get("web", True) or options.get("native_web")
            else []
        )
        w._set_up_context_window.return_value = [
            {"role": "system", "content": "tools:\n" + json.dumps(tools)}
        ]

        async def raw():
            for frame in frames:
                yield frame

        w._get_client_instance.return_value.stream_chat_completion.return_value = raw()

        async def deltas(raw_stream, run_id):
            async for frame in raw_stream:
                if frame.get("error"):
                    raise RuntimeError("provider error")
                for choice in frame.get("choices", []):
                    delta = choice.get("delta", {})
                    if delta.get("content"):
                        yield {
                            "type": "content",
                            "content": delta["content"],
                            "run_id": run_id,
                        }
            w.before_eof[:] = w.events

        w._provider_deltas = deltas
        return w

    return make


def provider_frame(delta=None, finish=None):
    return {"choices": [{"delta": delta or {}, "finish_reason": finish}]}


def provider_tool_frame(args, *, call_id="call_1"):
    return provider_frame(
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "perform_web_search", "arguments": args},
                }
            ]
        }
    )


PARSER_ERROR = {
    "error": {
        "type": "internal_error",
        "message": (
            "Parse error: Failed to process token 200012: Unexpected token 200012 "
            "while expecting start token 200006"
        ),
    }
}


@pytest.mark.parametrize("options", [{"web": True}, {"web": False, "native_web": True}])
def test_together_web_recovers_valid_native_call(wire_worker, options):
    w = wire_worker(
        [
            provider_frame({"content": "speculative"}),
            provider_tool_frame(json.dumps(CALL["arguments"])),
            PARSER_ERROR,
        ],
        **options,
    )
    asyncio.run(collect(w))
    assert not texts(w.events)
    assert json.loads(w.finalize_conversation.await_args.args[0])[0]["id"] == "call_1"
    w._native_exec.update_run_status.assert_awaited_once_with("run", "pending_action")
    assert w._get_client_instance.return_value.stream_chat_completion.call_args.kwargs[
        "stop"
    ] == ["<|call|>", "<|return|>"]
    assert len([event for event in w.events if event["type"] == "tool_call"]) == 1


@pytest.mark.parametrize(
    "frames",
    [
        [PARSER_ERROR],
        [provider_tool_frame('{"query":'), PARSER_ERROR],
        [provider_tool_frame('{"query":"bridge"}', call_id=None), PARSER_ERROR],
        [
            provider_tool_frame('{"query":"bridge","content_types":"image"}'),
            PARSER_ERROR,
        ],
    ],
)
def test_together_web_recovery_fails_closed(wire_worker, frames):
    w = wire_worker(frames, web=False, native_web=True)
    with pytest.raises(RuntimeError, match="provider error"):
        asyncio.run(collect(w))
    w.finalize_conversation.assert_not_awaited()
    assert not texts(w.events)


@pytest.mark.parametrize(
    "options",
    [
        {"web": False},
        {"web": False, "native_web": True, "together": False},
        {"web": False, "native_web": True, "engineer": True},
        {"web": False, "native_web": True, "junior": True},
    ],
)
def test_ordinary_web_harmony_policy_is_scoped(wire_worker, options):
    w = wire_worker([provider_frame({"content": "hello"}, "stop")], **options)
    asyncio.run(collect(w))
    assert texts(w.events) == ["hello"]
    assert (
        "stop"
        not in w._get_client_instance.return_value.stream_chat_completion.call_args.kwargs
    )


def test_together_web_clean_final(wire_worker):
    w = wire_worker(
        [
            provider_frame({"content": "hello"}),
            provider_frame({"content": " world"}, "stop"),
            {"_projectdavid_sse_done": True},
        ],
        web=False,
        native_web=True,
    )
    asyncio.run(collect(w))
    assert texts(w.before_eof) == []
    assert texts(w.events) == ["hello world"]
    assert w.events[-1]["status"] == "complete"


def test_together_web_clean_native_call(wire_worker):
    w = wire_worker(
        [
            provider_frame({"content": "speculative"}),
            provider_tool_frame(json.dumps(CALL["arguments"])),
            provider_frame(finish="tool_calls"),
            {"_projectdavid_sse_done": True},
        ],
        web=False,
        native_web=True,
    )
    asyncio.run(collect(w))
    assert not texts(w.events)
    assert json.loads(w.finalize_conversation.await_args.args[0])[0]["id"] == "call_1"
    assert len([event for event in w.events if event["type"] == "tool_call"]) == 1
    w._native_exec.update_run_status.assert_awaited_once_with("run", "pending_action")
