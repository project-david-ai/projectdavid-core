"""Regression coverage for cancellation/closure of the research stream chain.

No real inference, network requests or database writes.
"""

import asyncio
import threading
import time
from contextlib import aclosing
from types import SimpleNamespace

import pytest

from src.api.entities_api.orchestration.engine.orchestrator_core import OrchestratorCore
from src.api.entities_api.orchestration.mixins.delegation_mixin import DelegationMixin


def test_worker_deadline_forces_synthesis_and_closes_tool_iterator():
    async def run():
        closed = asyncio.Event()

        async def tools(**kwargs):
            try:
                yield "started"
                await asyncio.Event().wait()
            finally:
                closed.set()

        worker = SimpleNamespace(
            _research_budget={"deadline": time.time() + 0.1},
            _research_output_role="worker",
            _research_force_synthesis=False,
            process_tool_calls=tools,
        )
        async with aclosing(
            OrchestratorCore._bounded_tool_calls(worker, run_id="run_test")
        ) as stream:
            assert [frame async for frame in stream] == ["started"]
        assert worker._research_force_synthesis is True
        assert closed.is_set()

    asyncio.run(run())


def test_supervisor_tool_batch_preserves_worker_synthesis_grace():
    async def run():
        async def tools(**kwargs):
            yield "worker findings"

        supervisor = SimpleNamespace(
            _research_budget={"deadline": time.time() - 1},
            _research_output_role="supervisor",
            _research_force_synthesis=False,
            process_tool_calls=tools,
        )
        async with aclosing(
            OrchestratorCore._bounded_tool_calls(supervisor, run_id="run_test")
        ) as stream:
            assert [frame async for frame in stream] == ["worker findings"]
        assert supervisor._research_force_synthesis is False

    asyncio.run(run())


def test_bridge_closes_blocked_sync_iterator_on_owning_thread_after_release():
    async def run():
        entered = threading.Event()
        release = threading.Event()
        closed = threading.Event()
        identities = []
        produced = []

        def generator():
            identities.append(threading.get_ident())
            try:
                produced.append(1)
                yield "first"
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("Test did not release producer")
                produced.append(2)
                yield "in-flight frame"
                produced.append(3)
                yield "must not be consumed"
            finally:
                identities.append(threading.get_ident())
                closed.set()

        try:
            async with aclosing(
                DelegationMixin._stream_sync_generator(None, generator)
            ) as stream:
                assert await asyncio.wait_for(anext(stream), 2) == "first"
                assert await asyncio.to_thread(entered.wait, 2)
            assert not closed.is_set()  # a Python thread cannot be forcibly interrupted
        finally:
            release.set()
        assert await asyncio.to_thread(closed.wait, 2)
        assert identities[0] == identities[1]
        assert produced == [1, 2]

    asyncio.run(run())


def test_bridge_propagates_producer_failure():
    async def run():
        def generator():
            yield "first"
            raise ValueError("simulated failure")

        async with aclosing(
            DelegationMixin._stream_sync_generator(None, generator)
        ) as stream:
            assert await asyncio.wait_for(anext(stream), 2) == "first"
            with pytest.raises(ValueError, match="simulated failure"):
                await asyncio.wait_for(anext(stream), 2)

    asyncio.run(run())


def test_external_close_unwinds_tool_iterator():
    async def run():
        closed = asyncio.Event()

        async def tools(**kwargs):
            try:
                yield "started"
                await asyncio.Event().wait()
            finally:
                closed.set()

        actor = SimpleNamespace(
            _research_budget={"deadline": time.time() + 10},
            _research_output_role="supervisor",
            _research_force_synthesis=False,
            process_tool_calls=tools,
        )
        async with aclosing(
            OrchestratorCore._bounded_tool_calls(actor, run_id="run_test")
        ) as stream:
            assert await anext(stream) == "started"
        assert closed.is_set()
        assert actor._research_force_synthesis is False

    asyncio.run(run())
