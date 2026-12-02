"""Association detach, reattach and abandoned generation cleanup."""

from datetime import datetime
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from qdrant_client import QdrantClient, models
from sqlalchemy.engine import Engine, create_engine
from sqlalchemy.orm import sessionmaker

from src.api.entities_api.models.models import (
    AccountErasure,
    File,
    FileStorage,
    User,
    VectorStore,
    VectorStoreFile,
)
from src.api.entities_api.services.erasure_state import subject_hash
from src.api.entities_api.services.ingestion.association_reconciliation import (
    AssociationReconciler,
    detach_association,
)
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
from src.api.entities_api.services.ingestion.payload_contract import MANAGED_MARKER


@pytest.fixture
def state():
    engine = create_engine("sqlite://")
    assert isinstance(engine, Engine)
    try:
        for model in (
            User,
            File,
            FileStorage,
            VectorStore,
            VectorStoreFile,
            AccountErasure,
        ):
            model.__table__.create(engine)
        sessions = sessionmaker(bind=engine)
        with sessions.begin() as db:
            db.add_all([User(id="owner"), User(id="other")])
            db.flush()
            db.add(
                File(
                    id="file",
                    user_id="owner",
                    filename="a.txt",
                    purpose="assistants",
                    bytes=10,
                    created_at=datetime.utcnow(),
                )
            )
            for store_id in ("s1", "s2"):
                db.add(
                    VectorStore(
                        id=store_id,
                        user_id="owner",
                        name=store_id,
                        collection_name=store_id,
                        vector_size=VECTOR_SIZE,
                        distance_metric="COSINE",
                        status=StoreStatus.active,
                        embedding_model=MODEL_IDENTITY,
                        file_count=2 if store_id == "s1" else 1,
                    )
                )
            db.flush()
            db.add_all(
                [
                    FileStorage(file_id="file", storage_path="a.txt"),
                    FileStorage(file_id="file", storage_path="b.txt"),
                ]
            )
            for store_id in ("s1", "s2"):
                db.add(
                    VectorStoreFile(
                        id=store_id,
                        vector_store_id=store_id,
                        source_file_id="file",
                        file_name="a.txt",
                        file_path="file",
                        status=Status.processing,
                        ingestion_generation="gen",
                        lease_expires_at=1800000010,
                        next_attempt_at=1800000000,
                    )
                )
            db.add(
                VectorStoreFile(
                    id="raw",
                    vector_store_id="s1",
                    file_name="a.txt",
                    file_path="file",
                    status=Status.completed,
                )
            )
        yield sessions
    finally:
        engine.dispose()


def test_detach_retains_source_and_other_store(state):
    with state.begin() as db:
        assert detach_association(db, "owner", "s1", "s1")
        assert detach_association(db, "owner", "s1", "s1")
    with state() as db:
        assert db.get(File, "file") is not None
        assert db.query(FileStorage).count() == 2
        assert db.get(VectorStoreFile, "s1").status == Status.deleted
        assert db.get(VectorStoreFile, "s1").ingestion_generation == "gen"
        assert db.get(VectorStoreFile, "s1").lease_expires_at is None
        assert db.get(VectorStore, "s1").file_count == 1
        assert db.get(VectorStoreFile, "s2").status == Status.processing
        assert db.get(VectorStoreFile, "raw").status == Status.completed


def test_detach_wrong_owner_store_and_raw(state):
    with state.begin() as db:
        assert not detach_association(db, "owner", "s2", "s1")
        assert not detach_association(db, "owner", "s1", "raw")
    with pytest.raises(IngestionConflict):
        with state.begin() as db:
            detach_association(db, "other", "s1", "s1")


def test_detach_quarantine(state):
    with state.begin() as db:
        db.add(
            AccountErasure(
                subject_hash=subject_hash("owner"), state="pending", created_at=1
            )
        )
    with pytest.raises(HTTPException) as exc:
        with state.begin() as db:
            detach_association(db, "owner", "s1", "s1")
    assert exc.value.status_code == 409


def test_reattach_reuses_locator_but_not_generation(state):
    life = IngestionLifecycle(state, clock=lambda: 1800000000)
    with state.begin() as db:
        row = db.get(VectorStoreFile, "s1")
        row.status = Status.queued
        row.next_attempt_at = None
    old = life.claim("owner", "s1")
    with state.begin() as db:
        assert detach_association(db, "owner", "s1", "s1")
    with pytest.raises(IngestionConflict):
        life.heartbeat(old)
    assert life.admit("owner", "s1", "file") == "s1"
    assert life.admit("owner", "s1", "file") == "s1"
    new = life.claim("owner", "s1")
    assert new.generation != old.generation
    assert new.attempt == 1
    with pytest.raises(IngestionConflict):
        life.heartbeat(old)
    with state() as db:
        assert db.get(VectorStore, "s1").file_count == 2


@pytest.mark.parametrize(
    "status",
    [Status.processing, Status.completed, Status.queued, Status.failed, Status.deleted],
)
def test_sweep_preserves_only_current_generation(state, status):
    with state.begin() as db:
        row = db.get(VectorStoreFile, "s1")
        row.status = status
    client = QdrantClient(":memory:")
    try:
        client.create_collection(
            "s1",
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )

        def point(index, generation, managed=True, association="s1", source="file"):
            payload = {
                "file_id": association,
                "source_file_id": source,
                "ingestion_generation": generation,
            }
            if managed:
                payload[MANAGED_MARKER] = True
            return models.PointStruct(id=index, vector=[1.0, 0.0], payload=payload)

        client.upsert(
            "s1",
            [
                point(1, "gen"),
                point(2, "old"),
                point(3, "gen", managed=False),
                point(4, "old", association="other"),
                point(5, "old", source="other"),
            ],
            wait=True,
        )
        reconciler = AssociationReconciler(client, state)
        assert reconciler.reclaim("owner", "s1", "s1")
        expected = {3, 4, 5}
        if status in (Status.processing, Status.completed):
            expected.add(1)
        assert {p.id for p in client.scroll("s1")[0]} == expected
        client.upsert("s1", [point(6, "late")], wait=True)
        assert reconciler.reclaim("owner", "s1", "s1")
        assert {p.id for p in client.scroll("s1")[0]} == expected
        with state() as db:
            assert db.get(VectorStoreFile, "s1").status == status
            assert db.get(VectorStoreFile, "s1").source_file_id == "file"
    finally:
        client.close()


def test_unconfirmed_cleanup_retains_locator(state):
    client = Mock()
    client.collection_exists.return_value = True
    client.scroll.return_value = ([Mock(id=17)], None)
    client.count.return_value.count = 1
    client.delete.return_value.status = models.UpdateStatus.ACKNOWLEDGED
    with state.begin() as db:
        assert detach_association(db, "owner", "s1", "s1")
    with pytest.raises(RuntimeError):
        AssociationReconciler(client, state).reclaim("owner", "s1", "s1")
    with state() as db:
        assert db.get(VectorStoreFile, "s1").status == Status.deleted
        assert db.get(VectorStoreFile, "s1").source_file_id == "file"
    assert client.delete.call_args.kwargs["points_selector"].points == [17]


def test_sweep_discovery_is_bounded_and_excludes_raw(state):
    reconciler = AssociationReconciler(Mock(), state)
    assert reconciler.candidates(limit=1) == [("owner", "s1", "s1")]
    assert reconciler.candidates(after_id="s1") == [("owner", "s2", "s2")]


def test_raw_path_delete_never_removes_managed_points():
    from src.api.entities_api.services.vector_runtime.vector_store_manager import (
        VectorStoreManager,
    )

    client = QdrantClient(":memory:")
    try:
        client.create_collection(
            "s1",
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )
        client.upsert(
            "s1",
            [
                models.PointStruct(
                    id=1, vector=[1.0, 0.0], payload={"file_path": "file"}
                ),
                models.PointStruct(
                    id=2,
                    vector=[1.0, 0.0],
                    payload={"file_path": "file", MANAGED_MARKER: True},
                ),
            ],
            wait=True,
        )
        manager = VectorStoreManager.__new__(VectorStoreManager)
        manager.client = client
        manager.delete_file_from_store("s1", "file")
        assert {p.id for p in client.scroll("s1")[0]} == {2}
    finally:
        client.close()
