"""Replay the regression at the adapter/Core boundary without paid inference.

Uses the existing adapter fixture, real Core loop, normalizer and tool router;
provider responses, context setup, database and retrieval are simulated.
"""

import asyncio
import json

import pytest

from tests.integration.test_research_adapter_lifecycle import (
    FINAL_REPORT,
    SOURCE_URL,
    token,
    worker_for,
)
from src.api.entities_api.orchestration.workers.base_workers.deepseek_base import (
    DeepSeekBaseWorker,
)
from src.api.entities_api.orchestration.workers.base_workers.gpt_oss_base import (
    GptOssBaseWorker,
)


def test_legacy_calls_are_retained_and_structured_calls_recover_missing_calls():
    legacy = [
        {"id": "legacy", "name": "update_scratchpad", "arguments": {"content": "plan"}}
    ]
    structured = [
        {
            "id": "duplicate",
            "name": "update_scratchpad",
            "arguments": {"content": "plan"},
        },
        {
            "id": "new",
            "name": "delegate_research_task",
            "arguments": {"task": "A", "requirements": "Read evidence"},
        },
    ]
    merged = DeepSeekBaseWorker._merge_legacy_and_structured_calls(legacy, structured)
    assert merged == [legacy[0], structured[1]]
    assert DeepSeekBaseWorker._legacy_tool_message(merged).count("<fc>") == 2
    assert DeepSeekBaseWorker._legacy_tool_message(merged).startswith("<fc>{")
    assert (
        DeepSeekBaseWorker._merge_legacy_and_structured_calls([], structured)
        == structured
    )


@pytest.mark.parametrize("base", [DeepSeekBaseWorker, GptOssBaseWorker])
def test_tool_free_commentary_before_evidence_does_not_close_research(base):
    worker = worker_for(
        base,
        [
            [
                token(
                    '<tool_call>{"name":"update_scratchpad","arguments":{"content":"Plan"}}</tool_call>',
                    "stop",
                )
            ],
            [token("I will now delegate the research.", "stop")],
            [
                token(
                    '<tool_call>{"name":"delegate_research_task","arguments":{"task":"Find evidence","requirements":"Read a source"}}</tool_call>',
                    "stop",
                )
            ],
            [token("Candidate findings.", "stop")],
            [token(FINAL_REPORT, "stop")],
        ],
    )
    original_context = worker._set_up_context_window
    phase_by_turn = []

    async def context(**kwargs):
        messages = await original_context(**kwargs)
        worker._research_output_role = "supervisor"
        phase_by_turn.append(worker._research_finalizing)
        return messages

    async def scratchpad(**kwargs):
        assert kwargs["arguments_dict"] == {"content": "Plan"}
        assert not worker._native_exec_svc.synthesis
        yield json.dumps({"type": "scratchpad", "status": "success"})

    async def delegation(**kwargs):
        assert not worker._native_exec_svc.synthesis
        assert kwargs["arguments_dict"]["task"] == "Find evidence"
        await worker._native_exec_svc.research_control(
            "run", operation="retrieval", url=SOURCE_URL, success=True
        )
        yield json.dumps({"type": "research_status", "state": "complete"})

    worker._set_up_context_window = context
    worker.handle_update_scratchpad = scratchpad
    worker.handle_delegate_research_task = delegation

    async def execute():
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

    frames = asyncio.run(execute())
    assert worker._native_exec_svc.run.status == "completed", frames
    assert phase_by_turn == [False, False, False, False, True], frames
    assert worker.saved[-1] == FINAL_REPORT
    assert [name for name, _, _ in worker._native_exec_svc.admitted] == [
        "update_scratchpad",
        "delegate_research_task",
    ]
    if base is DeepSeekBaseWorker:
        tool_history = [text for text in worker.saved[:-1] if "<fc>" in text]
        assert any("update_scratchpad" in text for text in tool_history), worker.saved
        assert any(
            "delegate_research_task" in text for text in tool_history
        ), worker.saved
    assert (
        "".join(f["content"] for f in frames if f.get("type") == "content")
        == FINAL_REPORT
    )
