"""Sequential state-transition tests; MySQL concurrency is a separate gate."""

from datetime import datetime

import pytest
from sqlalchemy.engine import Engine, create_engine
from sqlalchemy.orm import sessionmaker

from src.api.entities_api.models.models import (
    AccountErasure,
    File,
    User,
    VectorStore,
    VectorStoreFile,
)
from src.api.entities_api.services.erasure_state import subject_hash
from src.api.entities_api.services.ingestion.embeddings import (
    MODEL_IDENTITY,
    VECTOR_SIZE,
)
from src.api.entities_api.services.ingestion.lifecycle import (
    IngestionConflict,
    IngestionLifecycle,
    Status,
    StoreStatus,
)


@pytest.fixture
def state():
    # Import from sqlalchemy.engine to bypass the global
    # sqlalchemy.create_engine mock in tests/conftest.py.
    engine = create_engine("sqlite://")
    assert isinstance(engine, Engine)

    for model in (User, File, VectorStore, VectorStoreFile, AccountErasure):
        model.__table__.create(engine)

    sessions = sessionmaker(bind=engine)

    with sessions.begin() as db:
        db.add_all([User(id="user_a"), User(id="user_b")])
        db.flush()

        db.add_all(
            [
                File(
                    id="file_a",
                    user_id="user_a",
                    filename="a.txt",
                    bytes=10,
                    purpose="assistants",
                    created_at=datetime.utcnow(),
                ),
                File(
                    id="file_b",
                    user_id="user_b",
                    filename="b.txt",
                    bytes=10,
                    purpose="assistants",
                    created_at=datetime.utcnow(),
                ),
                VectorStore(
                    id="store_a",
                    user_id="user_a",
                    name="a",
                    collection_name="store_a",
                    vector_size=VECTOR_SIZE,
                    distance_metric="COSINE",
                    status=StoreStatus.active,
                    embedding_model=MODEL_IDENTITY,
                    file_count=0,
                ),
            ]
        )

    clock = [1800000000]

    lifecycle = IngestionLifecycle(
        sessions,
        clock=lambda: clock[0],
        lease_seconds=10,
        max_attempts=2,
    )

    try:
        yield lifecycle, sessions, clock
    finally:
        engine.dispose()


def test_idempotent_admission(state):
    lifecycle, sessions, _ = state

    identifier = lifecycle.admit("user_a", "store_a", "file_a")

    assert lifecycle.admit("user_a", "store_a", "file_a") == identifier

    with sessions() as db:
        assert db.get(VectorStore, "store_a").file_count == 1
        assert db.get(VectorStoreFile, identifier).status == Status.queued

    assert lifecycle.due_candidates() == [("user_a", identifier)]


def test_cross_tenant_source_rejected(state):
    lifecycle, _, _ = state

    with pytest.raises(IngestionConflict):
        lifecycle.admit("user_a", "store_a", "file_b")


def test_expired_generation_cannot_complete(state):
    lifecycle, sessions, clock = state

    identifier = lifecycle.admit("user_a", "store_a", "file_a")

    first = lifecycle.claim("user_a", identifier)

    assert lifecycle.claim("user_a", identifier) is None

    clock[0] += 11

    second = lifecycle.claim("user_a", identifier)

    assert first.generation != second.generation

    with pytest.raises(IngestionConflict):
        lifecycle.complete(first, 4, lambda _: 4)

    with pytest.raises(IngestionConflict):
        lifecycle.complete(second, 4, lambda _: 3)

    lifecycle.complete(second, 4, lambda _: 4)

    with sessions() as db:
        row = db.get(VectorStoreFile, identifier)

        assert row.status == Status.completed
        assert row.ingestion_generation == second.generation
        assert row.indexed_chunk_count == 4
        assert row.lease_expires_at is None


def test_bounded_retry(state):
    lifecycle, sessions, clock = state

    identifier = lifecycle.admit("user_a", "store_a", "file_a")

    first = lifecycle.claim("user_a", identifier)

    lifecycle.fail(first, retryable=True)

    assert lifecycle.claim("user_a", identifier) is None

    clock[0] += 30

    second = lifecycle.claim("user_a", identifier)

    lifecycle.fail(second, retryable=True)

    with sessions() as db:
        assert db.get(VectorStoreFile, identifier).status == Status.failed

    assert not lifecycle.due_candidates()


def test_deleted_source_blocks_fence(state):
    lifecycle, sessions, clock = state

    identifier = lifecycle.admit("user_a", "store_a", "file_a")

    claim = lifecycle.claim("user_a", identifier)

    with sessions.begin() as db:
        db.get(File, "file_a").deleted_at = clock[0]

    with pytest.raises(IngestionConflict):
        lifecycle.heartbeat(claim)


def test_quarantine_blocks_fence(state):
    from fastapi import HTTPException

    lifecycle, sessions, clock = state

    identifier = lifecycle.admit("user_a", "store_a", "file_a")

    claim = lifecycle.claim("user_a", identifier)

    with sessions.begin() as db:
        db.add(
            AccountErasure(
                subject_hash=subject_hash("user_a"),
                state="pending",
                created_at=clock[0],
            )
        )

    with pytest.raises(HTTPException) as error:
        lifecycle.heartbeat(claim)

    assert error.value.status_code == 409


@pytest.mark.parametrize(
    "field,value",
    [
        ("vector_size", 384),
        (
            "embedding_model",
            "sentence-transformers/paraphrase-MiniLM-L6-v2@" + "a" * 40,
        ),
        ("distance_metric", "DOT"),
    ],
)
def test_incompatible_store_cannot_enter_native_ingestion(state, field, value):
    lifecycle, sessions, _ = state
    with sessions.begin() as db:
        setattr(db.get(VectorStore, "store_a"), field, value)
    with pytest.raises(IngestionConflict):
        lifecycle.admit("user_a", "store_a", "file_a")
    with sessions() as db:
        assert db.get(VectorStore, "store_a").file_count == 0
