"""Exercise actual research context builders and native schema extraction offline.

No provider, database, or Redis traffic. Run in the Core repository.
"""

import asyncio
import time

import pytest

from src.api.entities_api.orchestration.mixins.context_mixin import ContextMixin


TOOL = {
    "type": "function",
    "function": {
        "name": "test_tool",
        "description": "A test tool",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
}


class Cache:
    async def retrieve(self, assistant_id):
        return {"instructions": "", "tools": [TOOL]}


class History:
    def get_history_sync(self, thread_id):
        return [{"role": "user", "content": "Research the test source."}]


class Native:
    async def research_control(self, run_id, *, operation="state"):
        return {"closed": False, "deadline": time.time() + 300, "evidence": []}


class Context(ContextMixin):
    _research_turn_number = 1
    _research_turn_ceiling = 20
    _research_turn_state_loaded = True
    _research_turn_state_persisted = True
    _active_run_id = "run_test"
    _research_force_synthesis = False
    _research_protocol_retries = 1
    _native_exec = Native()
    _message_cache = History()

    def get_assistant_cache(self):
        return Cache()

    async def _research_synthesis_notes(self, thread_id):
        return "Test evidence."


@pytest.mark.parametrize("role", ["supervisor", "worker"])
@pytest.mark.parametrize("native", [True, False])
def test_research_context_uses_one_tool_protocol(role, native):
    ctx = Context()
    messages = asyncio.run(
        ctx._set_up_context_window(
            assistant_id="assistant_test",
            thread_id="thread_test",
            trunk=False,
            structured_tool_call=native,
            native_research_tool_protocol=native,
            deep_research=role == "supervisor",
            research_worker=role == "worker",
        )
    )
    system = messages[0]["content"]
    assert ctx._research_output_role == role
    assert "tools:\n[" in system
    retry = messages[-1]["content"]
    assert "previous response did not advance" in retry
    if native:
        cleaned, schemas = ctx.prepare_native_tool_context(messages)
        assert schemas == [TOOL]
        assert "NATIVE TOOL PROTOCOL" in cleaned[0]["content"]
        assert "<fc>" not in cleaned[0]["content"]
        assert "FUNCTION CALL WRAPPING" not in cleaned[0]["content"]
        assert "STRICT TOOL USAGE PROTOCOL" not in cleaned[0]["content"]
        assert "native API tool call" in retry
        assert "<fc>" not in retry
    else:
        assert "<fc>" in system
        assert "<fc>" in retry
        assert "NATIVE TOOL PROTOCOL" not in system


@pytest.mark.parametrize("role", ["supervisor", "worker"])
def test_native_research_synthesis_remains_tool_free(role):
    ctx = Context()
    ctx._research_force_synthesis = True
    messages = asyncio.run(
        ctx._set_up_context_window(
            assistant_id="assistant_test",
            thread_id="thread_test",
            trunk=False,
            structured_tool_call=True,
            native_research_tool_protocol=True,
            deep_research=role == "supervisor",
            research_worker=role == "worker",
        )
    )
    cleaned, schemas = ctx.prepare_native_tool_context(messages)
    assert schemas is None
    assert ctx._research_finalizing
    assert "No tools are available" in cleaned[0]["content"]
    assert "Shared research notes" in cleaned[-1]["content"]
