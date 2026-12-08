"""Accounting lineage at the real raw transport boundary (SQLite)."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace

import httpx
import pytest
from entities_api.clients.inference_accounting_context import (
    InferenceAccountingError,
    InferenceIdentity,
    bind_accounting_supervisor,
    current_accounting_scope,
    inference_accounting_scope,
    inference_accounting_turn,
)
from entities_api.clients.inference_usage_persistence import DurableInferenceAccounting
from entities_api.clients.unified_async_client import AsyncUnifiedInferenceClient
from projectdavid_orm import Action, InferenceUsageAttempt, Run, User
from projectdavid_orm.projectdavid_orm.execution_ledger import (
    ExecutionActor,
    RunDelegation,
    RunExecutionEpoch,
)
from sqlalchemy import select
from sqlalchemy.engine.create import create_engine
from sqlalchemy.orm import sessionmaker

from src.api.entities_api.services import inference_usage_service as ledger

_ROOT = InferenceIdentity(
    "owner",
    "together-ai/test",
    run_id="root",
    thread_id="thread",
    requested_assistant_id="original",
)
_WORKER = replace(_ROOT, run_id="child", requested_assistant_id="worker")
_PLAIN = replace(_ROOT, run_id="plain")
_BIND = dict(
    run_id="root",
    owner_user_id="owner",
    epoch_id="root_epoch",
    actor_id="supervisor_actor",
    assistant_id="supervisor",
)
_STREAM = 'data: {"id":"response","usage":{"prompt_tokens":8,"completion_tokens":2}}\n\ndata: [DONE]\n\n'


@pytest.fixture
def sessions(tmp_path, monkeypatch):
    monkeypatch.delenv("INFERENCE_USAGE_PERSISTENCE", raising=False)
    engine = create_engine(f"sqlite:///{tmp_path / 'lineage.db'}")
    for model in (
        User,
        Run,
        Action,
        RunExecutionEpoch,
        ExecutionActor,
        RunDelegation,
        InferenceUsageAttempt,
    ):
        model.__table__.create(engine)
    with engine.begin() as db:
        db.execute(User.__table__.insert(), [{"id": "owner"}, {"id": "other"}])
        db.execute(
            Run.__table__.insert(),
            [
                dict(
                    id=rid,
                    user_id="owner",
                    thread_id="thread",
                    assistant_id=aid,
                    object="thread.run",
                    status="queued",
                    meta_data={"root_run_id": "forged"},
                )
                for rid, aid in (
                    ("root", "original"),
                    ("child", "worker"),
                    ("plain", "original"),
                )
            ],
        )
        db.execute(
            RunExecutionEpoch.__table__.insert(),
            [
                dict(
                    id=eid,
                    run_id=rid,
                    root_run_id="root",
                    owner_user_id="owner",
                    epoch_number=1,
                    state="running",
                )
                for eid, rid in (("root_epoch", "root"), ("child_epoch", "child"))
            ],
        )
        db.execute(
            ExecutionActor.__table__.insert(),
            [
                dict(
                    id=aid,
                    epoch_id=eid,
                    slot=slot,
                    execution_role=role,
                    assistant_id_snapshot=assistant,
                    state="active",
                )
                for aid, eid, slot, role, assistant in (
                    (
                        "supervisor_actor",
                        "root_epoch",
                        "supervisor",
                        "research_supervisor",
                        "supervisor",
                    ),
                    (
                        "worker_actor",
                        "child_epoch",
                        "research_worker",
                        "research_worker",
                        "worker",
                    ),
                )
            ],
        )
        db.execute(Action.__table__.insert(), dict(id="action", run_id="root"))
        db.execute(
            RunDelegation.__table__.insert(),
            dict(
                id="edge",
                parent_epoch_id="root_epoch",
                child_epoch_id="child_epoch",
                parent_action_id="action",
                initiating_actor_id="supervisor_actor",
            ),
        )
    monkeypatch.setattr(ledger, "require_mutable_user", lambda db, owner: None)
    try:
        yield sessionmaker(bind=engine)
    finally:
        engine.dispose()


def _rows(sessions):
    with sessions() as db:
        return db.execute(select(InferenceUsageAttempt)).scalars().all()


@asynccontextmanager
async def _client(handler):
    client = AsyncUnifiedInferenceClient("synthetic-key", "https://example.invalid/v1")
    await client.client.aclose()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        yield client
    finally:
        await client.aclose()


async def _consume(client):
    return [frame async for frame in client.stream_chat_completion([], "test")]


def test_supervisor_and_worker_tree_accounted_once(sessions):
    async def main():
        def handler(_):
            active = [
                row for row in _rows(sessions) if row.transport_status == "streaming"
            ]
            assert len(active) == 1
            assert active[0].root_run_id == "root"
            assert active[0].execution_actor_id is not None
            return httpx.Response(200, text=_STREAM)

        writer = DurableInferenceAccounting(sessions)
        async with _client(handler) as client:
            async with inference_accounting_scope(_ROOT, writer=writer) as scope:
                for _ in range(2):
                    async with inference_accounting_turn():
                        bind_accounting_supervisor(**_BIND)
                        await _consume(client)
                    assert scope.identity == _ROOT
            async with inference_accounting_scope(_WORKER, writer=writer):
                async with inference_accounting_turn():
                    await _consume(client)
            # A new HTTP continuation has its own logical request ID.
            async with inference_accounting_scope(_ROOT, writer=writer):
                async with inference_accounting_turn():
                    bind_accounting_supervisor(**_BIND)
                    await _consume(client)

    asyncio.run(main())
    rows = _rows(sessions)
    assert len(rows) == len({row.attempt_id for row in rows}) == 4
    assert sum(row.total_tokens for row in rows) == 40
    assert all(row.root_run_id == "root" for row in rows)
    roots = [row for row in rows if row.run_id == "root"]
    assert len(roots) == 3
    assert len({row.logical_request_id for row in roots}) == 2
    assert all(row.requested_assistant_id == "original" for row in roots)
    assert all(row.effective_assistant_id == "supervisor" for row in roots)
    assert all(row.execution_epoch_id == "root_epoch" for row in roots)
    assert all(row.execution_actor_id == "supervisor_actor" for row in roots)
    (worker,) = [row for row in rows if row.run_id == "child"]
    assert worker.requested_assistant_id == worker.effective_assistant_id == "worker"
    assert worker.execution_epoch_id == "child_epoch"
    assert worker.execution_actor_id == "worker_actor"
    assert worker.logical_request_id not in {row.logical_request_id for row in roots}


def test_ordinary_run_ignores_forged_metadata(sessions):
    async def main():
        async with _client(lambda _: httpx.Response(200, text=_STREAM)) as client:
            async with inference_accounting_scope(
                _PLAIN, writer=DurableInferenceAccounting(sessions)
            ):
                await _consume(client)

    asyncio.run(main())
    (row,) = _rows(sessions)
    assert row.run_id == "plain"
    assert row.root_run_id is row.execution_epoch_id is row.execution_actor_id is None
    assert row.effective_assistant_id == row.requested_assistant_id == "original"


@pytest.mark.parametrize(
    "case",
    [
        "missing_binding",
        "wrong_supervisor",
        "wrong_epoch",
        "foreign_owner",
        "retired_supervisor",
        "terminal_epoch",
        "superseded_epoch",
        "missing_edge",
        "wrong_action",
        "foreign_parent",
        "retired_worker",
        "wrong_worker",
    ],
)
def test_invalid_lineage_prevents_dispatch(sessions, case):
    identity = _ROOT
    binding = dict(_BIND)
    with sessions.begin() as db:
        if case == "missing_binding":
            binding = None
        elif case == "wrong_supervisor":
            binding["assistant_id"] = "forged"
        elif case == "wrong_epoch":
            binding["epoch_id"] = "child_epoch"
        elif case == "foreign_owner":
            identity = replace(_ROOT, owner_user_id="other")
            binding["owner_user_id"] = "other"
        elif case == "retired_supervisor":
            db.get(ExecutionActor, "supervisor_actor").state = "retired"
        elif case == "terminal_epoch":
            db.get(RunExecutionEpoch, "root_epoch").state = "completed"
        elif case == "superseded_epoch":
            db.add(
                RunExecutionEpoch(
                    id="new_epoch",
                    run_id="root",
                    root_run_id="root",
                    owner_user_id="owner",
                    epoch_number=2,
                    state="running",
                )
            )
        else:
            identity = _WORKER
            binding = None
            if case == "missing_edge":
                db.delete(db.get(RunDelegation, "edge"))
            elif case == "wrong_action":
                db.get(Action, "action").run_id = "plain"
            elif case == "foreign_parent":
                db.get(RunExecutionEpoch, "root_epoch").owner_user_id = "other"
            elif case == "retired_worker":
                db.get(ExecutionActor, "worker_actor").state = "retired"
            elif case == "wrong_worker":
                db.get(ExecutionActor, "worker_actor").assistant_id_snapshot = "forged"

    async def main():
        async with _client(
            lambda _: pytest.fail("Provider dispatched with invalid lineage")
        ) as client:
            with pytest.raises(InferenceAccountingError):
                async with inference_accounting_scope(
                    identity, writer=DurableInferenceAccounting(sessions)
                ):
                    async with inference_accounting_turn():
                        if binding is not None:
                            bind_accounting_supervisor(**binding)
                        await _consume(client)

    asyncio.run(main())
    assert _rows(sessions) == []


def test_binding_is_turn_local_and_cannot_change_after_dispatch():
    async def main():
        bind_accounting_supervisor(**_BIND)  # No scope: legacy/non-accounted path.
        async with _client(lambda _: httpx.Response(200, text=_STREAM)) as client:
            async with inference_accounting_scope(_ROOT) as parent:
                async with inference_accounting_turn():
                    with pytest.raises(InferenceAccountingError):
                        bind_accounting_supervisor(
                            **{**_BIND, "owner_user_id": "other"}
                        )
                    bind_accounting_supervisor(**_BIND)
                    assert (
                        current_accounting_scope().identity.effective_assistant_id
                        == "supervisor"
                    )
                    await _consume(client)
                    with pytest.raises(InferenceAccountingError):
                        bind_accounting_supervisor(**_BIND)
                assert parent.identity == _ROOT

    asyncio.run(main())
