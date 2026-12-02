"""Missing-source cleanup keeps durable locators even after a successful sweep."""

from datetime import datetime, timedelta
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from qdrant_client import QdrantClient, models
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
from src.api.entities_api.services.ingestion.lifecycle import Status, StoreStatus
from src.api.entities_api.services.ingestion.payload_contract import MANAGED_MARKER
from src.api.entities_api.services.ingestion.source_reconciliation import (
    SourceReconciler,
)


@pytest.fixture
def state():
    engine = create_engine("sqlite://")
    assert isinstance(engine, Engine)
    try:
        for model in (User, File, VectorStore, VectorStoreFile, AccountErasure):
            model.__table__.create(engine)
        sessions = sessionmaker(bind=engine)
        now = datetime.utcnow()
        with sessions.begin() as db:
            db.add_all([User(id="owner"), User(id="other")])
            db.flush()
            db.add(
                VectorStore(
                    id="store",
                    user_id="owner",
                    name="store",
                    collection_name="collection",
                    vector_size=384,
                    distance_metric="COSINE",
                    status=StoreStatus.active,
                    embedding_model="test@revision",
                    file_count=5,
                )
            )
            for source_id, deleted_at, expiry in (
                ("live", None, None),
                ("soft", 1, None),
                ("expired", None, now - timedelta(days=1)),
            ):
                db.add(
                    File(
                        id=source_id,
                        user_id="owner",
                        filename="a.txt",
                        bytes=10,
                        purpose="assistants",
                        created_at=now,
                        deleted_at=deleted_at,
                        expires_at=expiry,
                    )
                )
            db.flush()
            for identifier, source_id in (
                ("missing", "gone"),
                ("live", "live"),
                ("soft", "soft"),
                ("expired", "expired"),
                ("raw", None),
            ):
                db.add(
                    VectorStoreFile(
                        id=identifier,
                        vector_store_id="store",
                        source_file_id=source_id,
                        file_name="a.txt",
                        file_path=source_id or "legacy",
                        status=(
                            Status.processing
                            if identifier == "missing"
                            else Status.completed
                        ),
                        ingestion_generation="gen",
                        indexed_chunk_count=1,
                        lease_expires_at=1800000010,
                        next_attempt_at=1800000000,
                    )
                )
        yield sessions
    finally:
        engine.dispose()


def test_candidates_only_permanently_missing(state):
    reconciler = SourceReconciler(Mock(), state)
    assert reconciler.candidates() == [("owner", "missing")]
    assert reconciler.candidates(after_id="missing") == []


@pytest.mark.parametrize("identifier", ["live", "soft", "expired", "raw"])
def test_preserves_existing_sources_and_raw_associations(state, identifier):
    client = Mock()
    reconciler = SourceReconciler(client, state)
    assert reconciler.reconcile("owner", identifier) is False
    assert not client.mock_calls
    with state() as db:
        assert db.get(VectorStoreFile, identifier).status == Status.completed
        assert db.get(VectorStore, "store").file_count == 5


def test_tombstone_is_idempotent_and_retains_locator(state):
    reconciler = SourceReconciler(Mock(), state, clock=lambda: 1800000000)
    assert reconciler.tombstone("owner", "missing")
    assert reconciler.tombstone("owner", "missing")
    with state() as db:
        row = db.get(VectorStoreFile, "missing")
        assert row.status == Status.deleted
        assert row.source_file_id == "gone"
        assert row.ingestion_generation == "gen"
        assert row.lease_expires_at is None
        assert row.next_attempt_at is None
        assert db.get(VectorStore, "store").file_count == 4
    assert reconciler.candidates() == [("owner", "missing")]


def test_cross_tenant_and_quarantined_owner(state):
    client = Mock()
    reconciler = SourceReconciler(client, state)
    assert not reconciler.reconcile("other", "missing")
    with state.begin() as db:
        db.add(
            AccountErasure(
                subject_hash=subject_hash("owner"),
                state="pending",
                created_at=1800000000,
            )
        )
    with pytest.raises(HTTPException) as exc:
        reconciler.reconcile("owner", "missing")
    assert exc.value.status_code == 409
    assert not client.mock_calls


@pytest.mark.parametrize("failure", ["exception", "unconfirmed", "residual"])
def test_cleanup_failure_preserves_committed_tombstone(state, failure):
    client = Mock()
    client.collection_exists.return_value = True
    client.count.return_value.count = 1
    client.delete.return_value.status = models.UpdateStatus.COMPLETED
    if failure == "exception":
        client.delete.side_effect = RuntimeError("network failure")
    elif failure == "unconfirmed":
        client.delete.return_value.status = models.UpdateStatus.ACKNOWLEDGED
    reconciler = SourceReconciler(client, state)
    with pytest.raises(RuntimeError):
        reconciler.reconcile("owner", "missing")
    with state() as db:
        row = db.get(VectorStoreFile, "missing")
        assert row.status == Status.deleted
        assert row.source_file_id == "gone"
        assert db.get(VectorStore, "store").file_count == 4


def test_reclaim_requires_tombstone(state):
    client = Mock()
    assert SourceReconciler(client, state).reclaim("owner", "missing") is False
    assert not client.mock_calls


def test_local_qdrant_sweeps_all_generations_and_late_writes(state):
    client = QdrantClient(":memory:")
    try:
        client.create_collection(
            "collection",
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )

        def point(
            index, generation, *, association="missing", source="gone", managed=True
        ):
            payload = {
                "file_id": association,
                "source_file_id": source,
                "ingestion_generation": generation,
            }
            if managed:
                payload[MANAGED_MARKER] = True
            return models.PointStruct(id=index, vector=[1.0, 0.0], payload=payload)

        client.upsert(
            "collection",
            [
                point(1, "old"),
                point(2, "gen"),
                point(3, "gen", managed=False),
                point(4, "gen", association="other"),
                point(5, "gen", source="other"),
            ],
            wait=True,
        )
        reconciler = SourceReconciler(client, state)
        assert reconciler.reconcile("owner", "missing")
        assert {p.id for p in client.scroll("collection")[0]} == {3, 4, 5}
        client.upsert("collection", [point(6, "late")], wait=True)
        assert reconciler.reconcile("owner", "missing")
        assert {p.id for p in client.scroll("collection")[0]} == {3, 4, 5}
        with state() as db:
            assert db.get(VectorStoreFile, "missing").status == Status.deleted
            assert db.get(VectorStore, "store").file_count == 4
    finally:
        client.close()
