"""Offline provider transcripts through real adapters, normalizer and tool router.

Run in the Core runtime (including its Rust parsers). No provider or DB traffic.
"""

import asyncio
import hashlib
import json
import threading
import time
from types import SimpleNamespace

import pytest

from src.api.entities_api.orchestration.workers.base_workers.deepseek_base import (
    DeepSeekBaseWorker,
)
from src.api.entities_api.orchestration.workers.base_workers.gpt_oss_base import (
    GptOssBaseWorker,
)


SOURCE_URL = "https://example.com/research-source"
FINAL_REPORT = f"Final findings. Source: {SOURCE_URL}"


class Native:
    def __init__(self):
        self.run = SimpleNamespace(
            current_turn=0,
            started_at=None,
            status="queued",
            instructions="",
            user_id="owner",
            meta_data={},
        )
        self.outputs = []
        self.deadline = time.time() + 300
        self.synthesis = False
        self.admitted = []
        self.evidence = set()

    async def assert_execution_active(self, run_id):
        assert run_id == "run"
        if self.run.status in {"completed", "failed", "cancelled", "expired"}:
            raise asyncio.CancelledError("Execution is terminal")

    async def research_control(
        self,
        run_id,
        *,
        operation="state",
        tool_name="",
        arguments=None,
        call_id=None,
        url=None,
        success=False,
    ):
        await self.assert_execution_active(run_id)
        if operation == "synthesis":
            self.synthesis = True
        elif operation == "tool":
            allowed = not self.synthesis
            if allowed:
                self.admitted.append((tool_name, arguments, call_id))
            return {**await self.research_control(run_id), "allowed": allowed}
        elif operation == "retrieval":
            if success:
                self.evidence.add(hashlib.sha256(url.encode()).hexdigest())
        elif operation != "state":
            raise AssertionError(f"Unexpected research operation: {operation}")
        return {
            "cancelled": False,
            "closed": self.synthesis,
            "reason": "synthesis" if self.synthesis else None,
            "deadline": self.deadline,
            "hard_deadline": self.deadline + 90,
            "evidence": sorted(self.evidence),
        }

    async def cancel_execution_tree(self, run_id):
        assert run_id == "run"
        if self.run.status not in {"completed", "failed", "expired", "cancelled"}:
            self.run.status = "cancelled"

    async def retrieve_run(self, run_id):
        return self.run

    async def update_run_fields(self, run_id, **fields):
        for key, value in fields.items():
            setattr(self.run, key, value)

    async def update_run_status(self, run_id, status):
        self.run.status = status

    async def submit_tool_output(self, **kwargs):
        self.outputs.append(kwargs)


def worker_for(base, responses):
    class Worker(base):
        def __init__(self):
            self.assistant_id = "assistant"
            self.assistant_config = {
                "meta_data": {"is_research_worker": True},
                "web_access": True,
            }
            self._native_exec_svc = Native()
            self.saved = []
            self.dispatched = []
            self.payloads = []
            self._tools_called = []
            self._decision_payload = None
            self._batfish_owner_user_id = "owner"

        def _get_client_instance(self, api_key):
            return self

        def _execute_stream_request(self, client, payload):
            raise AssertionError("Unexpected transport")

        async def stream_chat_completion(self, **kwargs):
            self.payloads.append(kwargs)
            for delta in responses[len(self.payloads) - 1]:
                yield delta

        async def _ensure_config_loaded(self):
            pass

        async def _handle_role_based_identity_swap(self, **kwargs):
            pass

        async def _set_up_context_window(self, **kwargs):
            # This fixture deliberately replaces context construction, not
            # provider parsing or the Core execution loop. Mirror the relevant
            # phase contract; the actual context builder needs separate tests.
            self._research_output_role = "worker"
            self._research_budget = await self._native_exec_svc.research_control("run")
            self._research_finalizing = bool(
                self._research_force_synthesis
                or self._research_budget["closed"]
                or self._research_turn_number >= 13
            )
            if self._research_finalizing:
                await self._native_exec_svc.research_control(
                    "run", operation="synthesis"
                )
            return [{"role": "user", "content": "Research the test source."}]

        def start_cancellation_monitor(self, run_id):
            return threading.Event()

        async def finalize_conversation(self, content, *args):
            self.saved.append(content)

        async def _resolve_allowed_platform_tool_names(self, assistant_id):
            return frozenset({"perform_web_search"})

        async def _resolve_authorized_consumer_tool_names(self, assistant_id):
            return frozenset()

        def _get_mcp_tool_executor(self, name):
            return None

        async def handle_perform_web_search(self, **kwargs):
            self.dispatched.append(kwargs)
            # Simulate an already retrieved source at the mocked persistence
            # boundary. This does NOT test actual search/read provenance.
            await self._native_exec_svc.research_control(
                "run", operation="retrieval", url=SOURCE_URL, success=True
            )
            yield json.dumps({"type": "web_status", "status": "success"})

    return Worker()


def token(content, finish=None):
    return {"choices": [{"delta": {"content": content}, "finish_reason": finish}]}


@pytest.mark.parametrize("base", [DeepSeekBaseWorker, GptOssBaseWorker])
@pytest.mark.parametrize("wire_format", ["xml", "native", "json_fence"])
def test_structured_tool_call_routes_then_persists_final(base, wire_format):
    # XML normalizer emits a structured event, not JSON call_arguments.
    first = '<tool_call>{"name":"perform_web_search","arguments":{"query":"test"}}</tool_call>'
    transcript = [token(first, "stop")]
    if wire_format == "native":
        transcript = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_provider",
                                    "function": {
                                        "name": "perform_web_search",
                                        "arguments": '{"query":"test"}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ]
    elif wire_format == "json_fence":
        transcript = [
            token(
                '```json\n{"name":"perform_web_search","arguments":{"query":"test"}}\n```',
                "stop",
            )
        ]
    worker = worker_for(
        base,
        [
            transcript,
            [token("Candidate findings.", "stop")],
            [token(FINAL_REPORT, "stop")],
        ],
    )

    async def run():
        return [
            json.loads(frame)
            async for frame in worker.process_conversation(
                "thread",
                "message",
                "run",
                "assistant",
                "requested/model",
                api_key="test-only",
            )
        ]

    frames = asyncio.run(run())
    assert len(worker.dispatched) == 1, frames
    assert worker.dispatched[0]["arguments_dict"] == {"query": "test"}
    assert worker._native_exec.run.status == "completed", frames
    assert worker.saved[-1] == FINAL_REPORT
    assert len(worker.payloads) == 3
    assert worker._native_exec_svc.synthesis is True
    assert all(payload["model"] == "requested/model" for payload in worker.payloads)
    assert (
        "".join(f["content"] for f in frames if f.get("type") == "content")
        == FINAL_REPORT
    )
    assert frames[-1].get("type") == "status"
    assert frames[-1].get("status") == "complete"
