"""Replay the two observed synthesis failures through the existing adapter fixture."""

import asyncio
import json
import pytest

from tests.integration.test_research_adapter_lifecycle import (
    FINAL_REPORT,
    token,
    worker_for,
)
from src.api.entities_api.orchestration.workers.base_workers.deepseek_base import (
    DeepSeekBaseWorker,
)
from src.api.entities_api.orchestration.workers.base_workers.gpt_oss_base import (
    GptOssBaseWorker,
)

SEARCH = '<fc>{"name":"perform_web_search","arguments":{"query":"test"}}</fc>'
BAD_CALL = '<fc>{"name":"append_scratchpad","arguments":{"note":"Findings"}}</fc>'
BAD_REPORT = "Unverified source: https://example.com/not-retrieved"


@pytest.mark.parametrize("base", [DeepSeekBaseWorker, GptOssBaseWorker])
@pytest.mark.parametrize("invalid", [BAD_CALL, BAD_REPORT])
def test_synthesis_correction_never_reopens_research(base, invalid):
    worker = worker_for(
        base,
        [
            [token(SEARCH, "stop")],
            [token("Candidate findings.", "stop")],
            [token(invalid, "stop")],
            [token(FINAL_REPORT, "stop")],
        ],
    )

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
                max_turns=3,
            )
        ]

    frames = asyncio.run(execute())
    assert worker._native_exec_svc.run.status == "completed", frames
    assert len(worker.payloads) == 4
    assert len(worker.dispatched) == 1
    assert len(worker._native_exec_svc.admitted) == 1
    assert worker._native_exec_svc.synthesis
    assert (
        "".join(f["content"] for f in frames if f.get("type") == "content")
        == FINAL_REPORT
    )
    assert worker.saved[-1] == FINAL_REPORT


@pytest.mark.parametrize("base", [DeepSeekBaseWorker, GptOssBaseWorker])
def test_synthesis_correction_is_bounded(base):
    worker = worker_for(
        base,
        [
            [token(SEARCH, "stop")],
            [token("Candidate findings.", "stop")],
            [token(BAD_REPORT, "stop")],
            [token(BAD_REPORT, "stop")],
        ],
    )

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
                max_turns=3,
            )
        ]

    frames = asyncio.run(execute())
    assert worker._native_exec_svc.run.status == "failed", frames
    assert len(worker.payloads) == 4
    assert len(worker.dispatched) == 1
    assert not any(f.get("type") == "content" for f in frames)
