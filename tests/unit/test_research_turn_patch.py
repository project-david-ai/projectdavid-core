"""Dependency-free contract tests for research turn orchestration.

Extracts the real class methods without importing the application stack.
These are not substitutes for live MySQL/provider integration tests.
"""

import ast
import asyncio
import hashlib
import json
import logging
import re  # noqa: F401
import time
import unittest
from contextlib import aclosing  # noqa: F401
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple, Union  # noqa: F401
from urllib.parse import urldefrag  # noqa: F401

from entities_api.clients.inference_accounting_context import (  # noqa: F401
    inference_accounting_turn,
)

ROOT = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "api"
    / "entities_api"
    / "orchestration"
)
SOURCE_FILES = {
    "context_mixin.py": ROOT / "mixins" / "context_mixin.py",
    "orchestrator_core.py": ROOT / "engine" / "orchestrator_core.py",
}
LOG = logging.getLogger("research-turn-test")
LOG.disabled = True


class StatusEnum(Enum):
    in_progress = "in_progress"
    completed = "completed"
    failed = "failed"


class ToolValidator:
    def validate_args(self, **kwargs):
        return None


StreamEvent = object
PLATFORM_TOOLS = {"perform_web_search"}


def _should_handoff_to_sdk_user_tool(**kwargs):
    return False


def extracted_class(file, original_name, new_name, methods, fields=()):
    source = SOURCE_FILES[file]
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    original = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == original_name
    )
    body = [
        n
        for n in original.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in methods
    ]
    body += [
        n
        for n in original.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id in fields for t in n.targets)
    ]
    assert len(body) == len(methods) + len(fields)
    cls = ast.ClassDef(
        name=new_name, bases=[], keywords=[], body=body, decorator_list=[]
    )
    module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    exec(compile(module, str(source), "exec"), globals())
    return globals()[new_name]


Context = extracted_class(
    "context_mixin.py",
    "ContextMixin",
    "Context",
    {
        "_should_finalize_research_turn",
        "_research_synthesis_notes",
        "_set_up_context_window",
        "_normalize_roles",
        "prepare_native_tool_context",
    },
    {"_SUPERVISOR_RESEARCH_TURNS", "_WORKER_RESEARCH_TURNS"},
)
Core = extracted_class(
    "orchestrator_core.py",
    "OrchestratorCore",
    "Core",
    {
        "process_conversation",
        "_bounded_tool_calls",
        "_schedule_research_synthesis_retry",
        "_web_media_before_completion",
        "_take_web_media_events",
    },
)

SOURCE_URL = "https://example.org/"
SOURCE_HASH = hashlib.sha256(SOURCE_URL.encode()).hexdigest()
REPORT = f"Report supported by [source]({SOURCE_URL})."


class FakeNative:
    def __init__(
        self,
        current_turn=0,
        fail_read=False,
        fail_write=False,
        *,
        evidence=False,
        fail_admission=False,
    ):
        self.run = SimpleNamespace(
            current_turn=current_turn, started_at=123, status="in_progress"
        )
        self.fail_read = fail_read
        self.fail_write = fail_write
        self.scratchpad_svc = self
        self.outputs = []
        self.notes_read = []
        self.fail_admission = fail_admission
        self.evidence = {SOURCE_HASH} if evidence else set()
        self.closed = False
        self.deadline = time.time() + 3600
        self.control_operations = []

    async def assert_execution_active(self, run_id):
        assert run_id == "r"
        if self.fail_admission:
            raise RuntimeError("execution admission rejected")

    async def research_control(self, run_id, *, operation=None):
        assert run_id == "r"
        self.control_operations.append(operation)
        if operation == "synthesis":
            self.closed = True
        elif operation is not None:
            raise AssertionError(f"Unexpected control operation: {operation}")
        return {
            "closed": self.closed,
            "reason": "synthesis" if self.closed else None,
            "deadline": self.deadline,
            "hard_deadline": self.deadline + 120,
            "evidence": set(self.evidence),
        }

    async def retrieve_run(self, run_id):
        if self.fail_read:
            raise RuntimeError("read failure")
        return self.run

    async def update_run_status(self, run_id, state):
        self.run.status = state

    async def update_run_fields(self, run_id, **fields):
        if self.fail_write and "current_turn" in fields:
            raise RuntimeError("write failure")
        for k, v in fields.items():
            setattr(self.run, k, v)

    async def submit_tool_output(self, **kw):
        self.outputs.append(kw)

    async def resolve_scratchpad_for_thread(self, thread, *, user_id):
        self.notes_read.append((thread, user_id))
        return SimpleNamespace(id="sp")

    async def get_formatted_view(self, id, *, user_id):
        return "Evidence: https://example.org/"

    async def get_raw_messages(self, thread):
        return [{"role": "user", "content": "Original question"}]


class FakeWorker(Core, Context):
    _core_owns_research_output = True

    def __init__(
        self,
        role,
        *,
        current_turn=0,
        fail_read=False,
        fail_write=False,
        final_tools=False,
        natural=False,
        evidence=False,
        fail_admission=False,
        synthesis_reports=(),
    ):
        self.role = role
        self._native_exec = FakeNative(
            current_turn,
            fail_read,
            fail_write,
            evidence=evidence,
            fail_admission=fail_admission,
        )
        self._run_user_id = "owner"
        self.assistant_id = "a"
        self.final_tools = final_tools
        self.natural = natural
        self.dispatched = 0
        self.contexts = []
        self.saved = []
        self.synthesis_reports = list(synthesis_reports)
        self.message_cache = self
        self.batch = []
        self._decision_payload = None
        self.conversation_truncator = SimpleNamespace(truncate=lambda ctx: ctx)

    async def _ensure_config_loaded(self):
        pass

    def set_tool_response_state(self, value):
        pass

    def set_function_call_state(self, value):
        self.batch = value or []

    def get_function_call_state(self):
        return self.batch

    async def _resolve_authorized_consumer_tool_names(self, assistant_id):
        return frozenset()

    def _get_mcp_tool_executor(self, tool_name):
        return None

    def set_history_sync(self, thread, msgs):
        pass

    def get_history_sync(self, thread):
        return [{"role": "user", "content": "Original question"}]

    async def _build_system_message(self, **kw):
        return {"role": "system", "content": 'normal tools:\n[{"type":"function"}]'}

    _build_research_supervisor_message = _build_system_message
    _build_research_worker_message = _build_system_message

    async def stream(self, **kw):
        self._scratch_pad_thread = "shared"
        context = await self._set_up_context_window(
            "a",
            "t",
            deep_research=self.role == "supervisor",
            research_worker=self.role == "worker",
            force_refresh=kw["force_refresh"],
        )
        self.contexts.append(context)
        if self.natural or (self._research_finalizing and not self.final_tools):
            self.batch = []
            text = (
                self.synthesis_reports.pop(0)
                if self._research_finalizing and self.synthesis_reports
                else REPORT
            )
            yield json.dumps({"type": "content", "content": text})
        else:
            self.batch = [
                {
                    "id": "call_" + str(len(self.contexts)),
                    "name": "perform_web_search",
                    "arguments": {},
                }
            ]
            yield "{}"

    async def process_tool_calls(self, **kw):
        self.dispatched += 1
        # Stand-in for successful retrieval / delegation evidence registration.
        self._native_exec.evidence.add(SOURCE_HASH)
        yield "{}"

    async def finalize_conversation(self, text, thread_id, assistant_id, run_id):
        self.saved.append((text, thread_id, assistant_id, run_id))

    async def go(self, ceiling=200):
        return [
            x
            async for x in self.process_conversation(
                "t", "m", "r", "a", "model", max_turns=ceiling
            )
        ]


class Tests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.old_sleep = asyncio.sleep

        async def no_sleep(*args, **kwargs):
            pass

        asyncio.sleep = no_sleep

    async def asyncTearDown(self):
        asyncio.sleep = self.old_sleep

    async def test_supervisor(self):
        w = FakeWorker("supervisor")
        await w.go()
        self.assertEqual((w.dispatched, len(w.contexts)), (8, 9))
        self.assertEqual(w._native_exec.run.status, "completed")
        self.assertEqual(w._native_exec.notes_read, [("shared", "owner")])
        _, tools = w.prepare_native_tool_context(w.contexts[-1])
        self.assertIsNone(tools)
        self.assertIn("https://example.org/", w.contexts[-1][-1]["content"])
        self.assertFalse(w._research_finalizing)
        self.assertEqual(w.saved, [(REPORT, "t", "a", "r")])

    async def test_worker(self):
        w = FakeWorker("worker")
        await w.go()
        self.assertEqual((w.dispatched, len(w.contexts)), (12, 13))
        self.assertEqual(w._native_exec.run.status, "completed")
        self.assertEqual(w.saved, [(REPORT, "t", "a", "r")])

    async def test_resume(self):
        w = FakeWorker("supervisor", current_turn=8, evidence=True)
        await w.go()
        self.assertEqual((w.dispatched, len(w.contexts)), (0, 1))
        self.assertEqual(w._native_exec.run.status, "completed")
        self.assertEqual(w.saved, [(REPORT, "t", "a", "r")])

    async def test_caller_ceiling(self):
        w = FakeWorker("worker")
        await w.go(3)
        self.assertEqual((w.dispatched, len(w.contexts)), (2, 3))
        self.assertEqual(w._native_exec.run.status, "completed")
        self.assertEqual(w.saved, [(REPORT, "t", "a", "r")])

    async def test_final_tool_rejection(self):
        w = FakeWorker("supervisor", current_turn=8, final_tools=True, evidence=True)
        await w.go()
        self.assertEqual(w.dispatched, 0)
        self.assertEqual(w._native_exec.run.status, "failed")
        self.assertEqual(len(w.contexts), 2)
        self.assertEqual(len(w._native_exec.outputs), 2)
        self.assertTrue(all(out["is_error"] for out in w._native_exec.outputs))
        self.assertEqual(w.saved, [])
        self.assertIn("tool requests", w._native_exec.run.last_error)

    async def test_durable_read_required(self):
        w = FakeWorker("supervisor", fail_read=True)
        await w.go()
        self.assertEqual(w.dispatched, 0)
        self.assertEqual(len(w.contexts), 0)
        self.assertEqual(w._native_exec.run.status, "failed")
        self.assertIn("durable Run turn accounting", w._native_exec.run.last_error)

    async def test_durable_write_required(self):
        w = FakeWorker("worker", fail_write=True)
        await w.go()
        self.assertEqual(w.dispatched, 0)
        self.assertEqual(len(w.contexts), 0)
        self.assertEqual(w._native_exec.run.status, "failed")
        self.assertIn("durable Run turn accounting", w._native_exec.run.last_error)

    async def test_normal_chat_unaffected(self):
        w = FakeWorker("chat", current_turn=8, natural=True)
        await w.go()
        self.assertIn("tools:\n[", w.contexts[0][0]["content"])
        self.assertEqual(w._native_exec.notes_read, [])
        self.assertEqual(w._native_exec.run.status, "completed")

    async def test_natural_completion(self):
        # A tool-free candidate with recorded evidence still requires synthesis.
        w = FakeWorker("supervisor", natural=True, evidence=True)
        frames = await w.go()
        self.assertEqual((w.dispatched, len(w.contexts)), (0, 2))
        self.assertEqual(w._native_exec.notes_read, [("shared", "owner")])
        self.assertIn("Research is closed", w.contexts[-1][0]["content"])
        self.assertEqual(w._native_exec.run.status, "completed")
        self.assertEqual(w.saved, [(REPORT, "t", "a", "r")])
        self.assertEqual(
            [
                json.loads(f)["content"]
                for f in frames
                if json.loads(f).get("type") == "content"
            ],
            [REPORT],
        )

    async def test_no_evidence_cannot_complete(self):
        w = FakeWorker("supervisor", natural=True)
        await w.go()
        self.assertEqual((w.dispatched, len(w.contexts)), (0, 3))
        self.assertEqual(w._native_exec.run.status, "failed")
        self.assertIn("no usable progress", w._native_exec.run.last_error)
        self.assertEqual(w.saved, [])

    async def test_execution_admission_required(self):
        w = FakeWorker("supervisor", fail_admission=True)
        await w.go()
        self.assertEqual((w.dispatched, len(w.contexts)), (0, 0))
        self.assertEqual(w._native_exec.run.status, "failed")
        self.assertIn("execution admission rejected", w._native_exec.run.last_error)

    async def test_missing_citation_retried_without_tools(self):
        w = FakeWorker(
            "supervisor",
            current_turn=8,
            evidence=True,
            synthesis_reports=["Uncited report", REPORT],
        )
        await w.go(9)
        self.assertEqual((w.dispatched, len(w.contexts)), (0, 2))
        self.assertIn("did not cite", w.contexts[-1][-1]["content"])
        self.assertEqual(w._native_exec.run.status, "completed")
        self.assertEqual(w.saved, [(REPORT, "t", "a", "r")])

    async def test_unsupported_citation_rejected(self):
        bad = "Report cites https://unretrieved.example/"
        w = FakeWorker(
            "supervisor", current_turn=8, evidence=True, synthesis_reports=[bad, bad]
        )
        await w.go(9)
        self.assertEqual((w.dispatched, len(w.contexts)), (0, 2))
        self.assertEqual(w._native_exec.run.status, "failed")
        self.assertIn("not successfully retrieved", w._native_exec.run.last_error)
        self.assertEqual(w.saved, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
