"""Agent retrieval uses the persisted run owner and shared publication boundary."""

import json
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy.engine import create_engine
from sqlalchemy.orm import sessionmaker

from src.api.entities_api.models.models import AccountErasure, User, VectorStore
from src.api.entities_api.services.ingestion.lifecycle import StoreStatus

mixin_module = import_module(
    "src.api.entities_api.orchestration.mixins.file_search_mixin"
)
native_module = import_module("src.api.entities_api.services.native_execution_service")


@pytest.fixture
def anyio_backend():
    return "asyncio"


async def inline_sync(fn, *args, **kwargs):
    return fn(*args, **kwargs)


@pytest.fixture
def agent(monkeypatch):
    worker = mixin_module.FileSearchMixin()
    worker._run_user_id = "owner"
    worker._resolve_vector_store_ids = AsyncMock(return_value=["store"])
    worker._native_exec = SimpleNamespace(
        get_vector_store=AsyncMock(return_value=SimpleNamespace(vector_size=384)),
        create_action=AsyncMock(return_value=SimpleNamespace(id="action")),
        submit_failed_tool_execution=AsyncMock(),
        submit_tool_output=AsyncMock(),
        update_action_status=AsyncMock(),
    )
    processor = Mock()
    processor.encode_text.return_value.tolist.return_value = [0.1] * 384
    worker.project_david_client = SimpleNamespace(
        vectors=SimpleNamespace(file_processor=processor)
    )
    manager = Mock()
    query = Mock(
        return_value=[
            {
                "id": "point",
                "score": 0.9,
                "text": "sample",
                "metadata": {"page": 2, "line_data": [1, 2]},
            }
        ]
    )
    monkeypatch.setattr(mixin_module, "VectorStoreManager", lambda: manager)
    monkeypatch.setattr(mixin_module, "query_text_store", query)
    monkeypatch.setattr(mixin_module, "run_tracked_sync", inline_sync)
    return SimpleNamespace(
        worker=worker,
        manager=manager,
        query=query,
        processor=processor,
        native=worker._native_exec,
    )


async def search(agent):
    await agent.worker.handle_file_search(
        "thread", "run", "assistant", {"query_text": "sample"}, "call"
    )


@pytest.mark.anyio
async def test_agent_uses_run_owner_and_publication(agent):
    await search(agent)
    agent.query.assert_called_once_with(
        agent.manager,
        owner_id="owner",
        store_id="store",
        data=mixin_module.TextSearch(query_text="sample", top_k=5),
    )
    agent.processor.encode_text.assert_not_called()
    agent.processor.encode_clip_text.assert_not_called()
    agent.manager.query_store.assert_not_called()
    output = agent.native.submit_tool_output.await_args.kwargs
    assert not output["is_error"]
    hits = json.loads(output["content"])
    assert hits[0]["store_id"] == "store"
    assert hits[0]["metadata"] == {"page": 2, "line_data": [1, 2]}
    agent.native.update_action_status.assert_awaited_once_with("action", "completed")


@pytest.mark.anyio
@pytest.mark.parametrize("owner", [None, "", " "])
async def test_agent_missing_owner_fails_closed(agent, owner):
    agent.worker._run_user_id = owner
    await search(agent)
    agent.native.submit_failed_tool_execution.assert_awaited_once()
    agent.native.create_action.assert_not_awaited()
    agent.native.get_vector_store.assert_not_awaited()
    agent.processor.encode_text.assert_not_called()
    agent.query.assert_not_called()


@pytest.mark.anyio
async def test_agent_unavailable_store_has_no_sdk_or_raw_fallback(agent):
    agent.query.side_effect = RuntimeError("Vector store unavailable.")
    await search(agent)
    agent.processor.encode_text.assert_not_called()
    agent.query.assert_called_once()
    agent.manager.query_store.assert_not_called()
    assert agent.native.submit_tool_output.await_args.kwargs["is_error"]
    agent.native.update_action_status.assert_awaited_once_with("action", "failed")


@pytest.mark.anyio
async def test_agent_publication_failure_has_no_raw_fallback(agent):
    agent.query.side_effect = RuntimeError("publication unavailable")
    await search(agent)
    agent.manager.query_store.assert_not_called()
    assert agent.native.submit_tool_output.await_args.kwargs["is_error"]
    agent.native.update_action_status.assert_awaited_once_with("action", "failed")


@pytest.fixture
def store_lookup(monkeypatch):
    engine = create_engine("sqlite://")
    try:
        for model in (User, AccountErasure, VectorStore):
            model.__table__.create(engine)
        sessions = sessionmaker(bind=engine)
        with sessions.begin() as db:
            db.add_all([User(id="owner"), User(id="other")])
            db.flush()
            for store_id, owner, deleted in (
                ("store", "owner", None),
                ("other_store", "other", None),
                ("deleted_store", "owner", 1800000000),
            ):
                db.add(
                    VectorStore(
                        id=store_id,
                        user_id=owner,
                        name=store_id,
                        collection_name=store_id,
                        vector_size=384,
                        distance_metric="COSINE",
                        status=StoreStatus.active,
                        deleted_at=deleted,
                        file_count=0,
                    )
                )
        monkeypatch.setattr(native_module, "SessionLocal", sessions)
        monkeypatch.setattr(native_module, "run_tracked_sync", inline_sync)
        yield object.__new__(native_module.NativeExecutionService), sessions
    finally:
        engine.dispose()


@pytest.mark.anyio
async def test_native_lookup_is_tenant_scoped(store_lookup):
    service, _ = store_lookup
    store = await service.get_vector_store("store", owner_id="owner")
    assert store is not None
    assert store.vector_size == 384
    assert await service.get_vector_store("other_store", owner_id="owner") is None
    assert await service.get_vector_store("deleted_store", owner_id="owner") is None
    assert await service.get_vector_store("missing", owner_id="owner") is None
    assert await service.get_vector_store("store", owner_id="") is None


@pytest.mark.anyio
async def test_native_lookup_quarantine(store_lookup):
    from fastapi import HTTPException

    from src.api.entities_api.services.erasure_state import subject_hash

    service, sessions = store_lookup
    with sessions.begin() as db:
        db.add(
            AccountErasure(
                subject_hash=subject_hash("owner"),
                state="pending",
                created_at=1800000000,
            )
        )
    with pytest.raises(HTTPException) as error:
        await service.get_vector_store("store", owner_id="owner")
    assert error.value.status_code == 409


@pytest.mark.anyio
async def test_agent_searches_each_distinct_store_through_native_boundary(agent):
    agent.worker._resolve_vector_store_ids.return_value = ["first", "second", "first"]
    await search(agent)
    assert [call.kwargs["store_id"] for call in agent.query.call_args_list] == [
        "first",
        "second",
    ]
    agent.processor.encode_text.assert_not_called()
    agent.processor.encode_clip_text.assert_not_called()
    agent.manager.query_store.assert_not_called()
