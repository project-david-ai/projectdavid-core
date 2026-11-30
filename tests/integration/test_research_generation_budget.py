"""Verify research generation budgets against the installed validation schema.

No database, network, provider calls or persisted assistants.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from projectdavid_common import ValidationInterface
from src.api.entities_api.services import native_execution_service as native_module
from src.api.entities_api.utilities.assistant_manager import (
    AssistantManager,
    RESEARCH_MAX_TOKENS,
)


def service_and_manager(monkeypatch):
    async def direct(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setattr(native_module, "run_tracked_sync", direct)
    service = object.__new__(native_module.NativeExecutionService)
    service.val_interface = ValidationInterface()
    service.assistant_svc = SimpleNamespace(
        create_assistant=Mock(side_effect=lambda request, user_id: request)
    )
    manager = AssistantManager()
    manager._native_exec_svc = service
    return service, manager


@pytest.mark.parametrize(
    "factory",
    [
        "create_ephemeral_research_supervisor",
        "create_ephemeral_worker_assistant",
    ],
)
def test_research_generation_allowance(monkeypatch, factory):
    service, manager = service_and_manager(monkeypatch)
    result = asyncio.run(getattr(manager, factory)(user_id="test-owner"))
    assert RESEARCH_MAX_TOKENS == 8192
    assert result.max_tokens == RESEARCH_MAX_TOKENS
    service.assistant_svc.create_assistant.assert_called_once()


@pytest.mark.parametrize(
    "factory",
    [
        "create_primary_assistant",
        "create_ephemeral_senior_engineer",
        "create_ephemeral_junior_engineer",
    ],
)
def test_nonresearch_generation_unchanged(monkeypatch, factory):
    service, manager = service_and_manager(monkeypatch)
    baseline = asyncio.run(
        service.create_assistant(user_id="test-owner", name="baseline")
    )
    result = asyncio.run(getattr(manager, factory)(user_id="test-owner"))
    assert result.max_tokens == baseline.max_tokens
