"""Raw HTTP transport + transactional writer using real SQLite sessions."""

import asyncio
import threading
from contextlib import asynccontextmanager

import httpx
import pytest
from entities_api.clients.inference_accounting_context import (
    InferenceAccountingError,
    InferenceIdentity,
    inference_accounting_scope,
    inference_accounting_turn,
)
from entities_api.clients.inference_usage_persistence import DurableInferenceAccounting
from entities_api.clients.unified_async_client import AsyncUnifiedInferenceClient
from projectdavid_orm import InferenceUsageAttempt, User
from sqlalchemy import select
from sqlalchemy.engine.create import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from src.api.entities_api.services import inference_usage_service as ledger

_IDENTITY = InferenceIdentity("owner_a", "together-ai/test")
_STREAM = (
    'data: {"id":"response","choices":[{"delta":{"content":"hello"}}]}\n\n'
    'data: {"id":"response","usage":{"prompt_tokens":8,"completion_tokens":2}}\n\n'
    "data: [DONE]\n\n"
)


@pytest.fixture
def sessions(tmp_path, monkeypatch):
    monkeypatch.delenv("INFERENCE_USAGE_PERSISTENCE", raising=False)
    engine = create_engine(f"sqlite:///{tmp_path / 'usage.db'}")
    User.__table__.create(engine)
    InferenceUsageAttempt.__table__.create(engine)
    with engine.begin() as db:
        db.execute(User.__table__.insert(), [{"id": "owner_a"}, {"id": "owner_b"}])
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


def test_claim_is_committed_before_http_and_final_before_done(sessions):
    async def main():
        def handler(request):
            (row,) = _rows(sessions)
            assert row.transport_status == "streaming"
            assert row.started_at_us is not None
            assert row.total_tokens is None
            return httpx.Response(200, text=_STREAM)

        async with _client(handler) as client:
            async with inference_accounting_scope(
                _IDENTITY, writer=DurableInferenceAccounting(sessions)
            ):
                stream = client.stream_chat_completion([], "test")
                async for frame in stream:
                    if frame.get("_projectdavid_sse_done"):
                        (row,) = _rows(sessions)
                        assert row.transport_status == "completed"
                        assert row.total_tokens == 10
                        assert row.usage_is_final is None
                        break
                await stream.aclose()

    asyncio.run(main())
    assert len(_rows(sessions)) == 1


def test_claim_failure_never_dispatches(sessions, monkeypatch):
    writer = DurableInferenceAccounting(sessions)

    def reject(*args, **kwargs):
        raise ledger.UsageConflict("private details")

    monkeypatch.setattr(writer._service, "claim_attempt", reject)

    async def main():
        async with _client(lambda _: pytest.fail("HTTP dispatched")) as client:
            with pytest.raises(InferenceAccountingError):
                async with inference_accounting_scope(_IDENTITY, writer=writer):
                    await _consume(client)

    asyncio.run(main())
    assert _rows(sessions) == []


def test_terminal_failure_is_not_swallowed_by_turn_cleanup(sessions, monkeypatch):
    writer = DurableInferenceAccounting(sessions)

    def reject(*args, **kwargs):
        raise ledger.UsageConflict("private details")

    monkeypatch.setattr(writer._service, "finalize_attempt", reject)

    async def main():
        async with _client(lambda _: httpx.Response(200, text=_STREAM)) as client:
            with pytest.raises(InferenceAccountingError):
                async with inference_accounting_scope(_IDENTITY, writer=writer):
                    with pytest.raises(InferenceAccountingError):
                        async with inference_accounting_turn():
                            stream = client.stream_chat_completion([], "test")
                            await anext(stream)
                            # Turn cleanup must surface the failed durable write.
                    await stream.aclose()

    asyncio.run(main())
    (row,) = _rows(sessions)
    assert row.transport_status == "streaming"
    assert row.total_tokens is None


def test_failed_finalization_never_emits_done(sessions, monkeypatch):
    writer = DurableInferenceAccounting(sessions)
    frames = []

    def reject(*args, **kwargs):
        raise ledger.UsageConflict("private details")

    monkeypatch.setattr(writer._service, "finalize_attempt", reject)

    async def main():
        async with _client(lambda _: httpx.Response(200, text=_STREAM)) as client:
            with pytest.raises(InferenceAccountingError):
                async with inference_accounting_scope(_IDENTITY, writer=writer):
                    async for frame in client.stream_chat_completion([], "test"):
                        frames.append(frame)

    asyncio.run(main())
    assert frames
    assert not any(frame.get("_projectdavid_sse_done") for frame in frames)


def test_ambiguous_final_commit_replays_without_second_dispatch(sessions, monkeypatch):
    writer = DurableInferenceAccounting(sessions)
    original = writer._finalize
    writes = []
    dispatches = []

    def uncertain(*args):
        original(*args)
        writes.append(args)
        if len(writes) == 1:
            raise OperationalError(None, None, RuntimeError("ack lost"))

    monkeypatch.setattr(writer, "_finalize", uncertain)

    def handler(request):
        dispatches.append(request)
        return httpx.Response(200, text=_STREAM)

    async def main():
        async with _client(handler) as client:
            async with inference_accounting_scope(_IDENTITY, writer=writer):
                assert (await _consume(client))[-1]["_projectdavid_sse_done"]

    asyncio.run(main())
    assert len(dispatches) == 1
    assert len(writes) == 2 and writes[0] == writes[1]
    (row,) = _rows(sessions)
    assert row.total_tokens == 10


def test_direct_cancel_during_claim_finishes_without_dispatch(sessions, monkeypatch):
    writer = DurableInferenceAccounting(sessions)
    original = writer._claim
    entered = threading.Event()
    release = threading.Event()

    def blocked(reservation):
        entered.set()
        assert release.wait(5)
        original(reservation)

    monkeypatch.setattr(writer, "_claim", blocked)

    async def main():
        async with _client(lambda _: pytest.fail("HTTP dispatched")) as client:

            async def request():
                async with inference_accounting_scope(_IDENTITY, writer=writer):
                    await _consume(client)

            task = asyncio.create_task(request())
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                task.cancel()
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(main())
    (row,) = _rows(sessions)
    assert row.transport_status == "cancelled"
    assert row.total_tokens is None


def test_direct_cancel_during_finalization_waits_for_commit(sessions, monkeypatch):
    writer = DurableInferenceAccounting(sessions)
    original = writer._finalize
    entered = threading.Event()
    release = threading.Event()

    def blocked(*args):
        entered.set()
        assert release.wait(5)
        original(*args)

    monkeypatch.setattr(writer, "_finalize", blocked)

    async def main():
        async with _client(lambda _: httpx.Response(200, text=_STREAM)) as client:

            async def request():
                async with inference_accounting_scope(_IDENTITY, writer=writer):
                    await _consume(client)

            task = asyncio.create_task(request())
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                task.cancel()
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(main())
    (row,) = _rows(sessions)
    assert row.transport_status == "completed"
    assert row.total_tokens == 10


def test_turns_share_request_identity_but_not_attempt_identity(sessions):
    async def main():
        async with _client(lambda _: httpx.Response(200, text=_STREAM)) as client:
            async with inference_accounting_scope(
                _IDENTITY, writer=DurableInferenceAccounting(sessions)
            ):
                for _ in range(2):
                    async with inference_accounting_turn():
                        await _consume(client)

    asyncio.run(main())
    rows = _rows(sessions)
    assert len(rows) == 2
    assert len({row.attempt_id for row in rows}) == 2
    assert len({row.logical_request_id for row in rows}) == 1
    assert rows[0].logical_request_id is not None
    assert sum(row.total_tokens for row in rows) == 20


@pytest.mark.parametrize(
    "body,status,authority,total,conflict",
    [
        (
            _STREAM.replace('"id":"response","usage"', '"id":"other","usage"'),
            "completed",
            "unavailable",
            None,
            True,
        ),
        (
            _STREAM.replace("data: [DONE]\n\n", ""),
            "incomplete",
            "provider_reported",
            10,
            False,
        ),
        ("data: [DONE]\n\n", "completed", "unavailable", None, False),
        (
            _STREAM.replace('"prompt_tokens":8', '"prompt_tokens":9223372036854775808'),
            "completed",
            "unavailable",
            None,
            False,
        ),
    ],
)
def test_uncertain_measurements(sessions, body, status, authority, total, conflict):
    async def main():
        async with _client(lambda _: httpx.Response(200, text=body)) as client:
            async with inference_accounting_scope(
                _IDENTITY, writer=DurableInferenceAccounting(sessions)
            ):
                await _consume(client)

    asyncio.run(main())
    (row,) = _rows(sessions)
    assert (row.transport_status, row.authority, row.total_tokens) == (
        status,
        authority,
        total,
    )
    assert row.conflicting_response_ids is conflict
    assert row.usage_is_final is None


def test_diagnostic_default_does_not_write(sessions):
    async def main():
        async with _client(lambda _: httpx.Response(200, text=_STREAM)) as client:
            async with inference_accounting_scope(_IDENTITY):
                await _consume(client)

    asyncio.run(main())
    assert _rows(sessions) == []


def test_ambiguous_claim_commit_never_dispatches_or_retries(sessions, monkeypatch):
    writer = DurableInferenceAccounting(sessions)
    original = writer._claim
    claims = []

    def uncertain(reservation):
        claims.append(reservation)
        original(reservation)
        raise OperationalError(None, None, RuntimeError("ack lost"))

    monkeypatch.setattr(writer, "_claim", uncertain)

    async def main():
        async with _client(lambda _: pytest.fail("HTTP dispatched")) as client:
            with pytest.raises(InferenceAccountingError):
                async with inference_accounting_scope(_IDENTITY, writer=writer):
                    await _consume(client)

    asyncio.run(main())
    assert len(claims) == 1
    (row,) = _rows(sessions)
    assert row.transport_status == "streaming"
    assert row.total_tokens is None


def test_http_error_preserves_claimed_attempt(sessions):
    async def main():
        async with _client(lambda _: httpx.Response(429, text="rejected")) as client:
            with pytest.raises(httpx.HTTPStatusError):
                async with inference_accounting_scope(
                    _IDENTITY, writer=DurableInferenceAccounting(sessions)
                ):
                    await _consume(client)

    asyncio.run(main())
    (row,) = _rows(sessions)
    assert row.transport_status == "failed"
    assert row.total_tokens is None


def test_scope_cleanup_persists_partial_usage(sessions):
    async def main():
        async with _client(lambda _: httpx.Response(200, text=_STREAM)) as client:
            async with inference_accounting_scope(
                _IDENTITY, writer=DurableInferenceAccounting(sessions)
            ):
                async with inference_accounting_turn():
                    stream = client.stream_chat_completion([], "test")
                    await anext(stream)
                    await anext(stream)
                await stream.aclose()

    asyncio.run(main())
    (row,) = _rows(sessions)
    assert row.transport_status == "closed"
    assert row.total_tokens == 10
    assert row.usage_is_final is None


def test_shared_client_keeps_tenant_writes_separate(sessions):
    async def main():
        async with _client(lambda _: httpx.Response(200, text=_STREAM)) as client:

            async def request(owner):
                async with inference_accounting_scope(
                    InferenceIdentity(owner, "together-ai/test"),
                    writer=DurableInferenceAccounting(sessions),
                ):
                    await _consume(client)

            await asyncio.gather(request("owner_a"), request("owner_b"))

    asyncio.run(main())
    rows = _rows(sessions)
    assert {row.owner_user_id for row in rows} == {"owner_a", "owner_b"}
    assert len({row.logical_request_id for row in rows}) == 2
    assert all(row.total_tokens == 10 for row in rows)
