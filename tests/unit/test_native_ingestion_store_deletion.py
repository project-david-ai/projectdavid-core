"""Whole-store deletion intent, physical identity and recovery boundaries."""

from datetime import datetime
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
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
from src.api.entities_api.services.ingestion.store_deletion import (
    PURGE_INTENT,
    StoreDeletionError,
    begin_store_deletion,
    finish_store_deletion,
    new_collection_name,
    purge_started,
    validate_store_config,
)


@pytest.fixture
def state():
    engine = create_engine("sqlite://")
    assert isinstance(engine, Engine)
    try:
        for model in (User, File, VectorStore, VectorStoreFile, AccountErasure):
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
                    bytes=10,
                    purpose="assistants",
                    created_at=datetime.utcnow(),
                )
            )
            for sid in ("s1", "s2"):
                db.add(
                    VectorStore(
                        id=sid,
                        user_id="owner",
                        name=sid,
                        collection_name=f"physical_{sid}",
                        vector_size=VECTOR_SIZE,
                        distance_metric="COSINE",
                        status=StoreStatus.active,
                        embedding_model=MODEL_IDENTITY,
                        file_count=1,
                        config={"custom": True},
                    )
                )
            db.flush()
            for sid in ("s1", "s2"):
                db.add(
                    VectorStoreFile(
                        id=sid,
                        vector_store_id=sid,
                        source_file_id="file",
                        file_name="a.txt",
                        file_path="file",
                        status=Status.queued,
                        attempt_count=0,
                    )
                )
        yield sessions
    finally:
        engine.dispose()


def begin(db, *, permanent=True, cutoff=None, dry_run=False):
    return begin_store_deletion(
        db,
        "owner",
        "s1",
        "physical_s1",
        permanent=permanent,
        cutoff=cutoff,
        dry_run=dry_run,
        clock=lambda: 100,
    )


def finish(db, remover):
    return finish_store_deletion(
        db, "owner", "s1", "physical_s1", remove_collection=remover
    )


def test_soft_delete_fences_worker_without_destroying_associations(state):
    lifecycle = IngestionLifecycle(state, clock=lambda: 100)
    claim = lifecycle.claim("owner", "s1")
    with state.begin() as db:
        assert begin(db, permanent=False)
    with pytest.raises(IngestionConflict):
        lifecycle.heartbeat(claim)
    with state() as db:
        store = db.get(VectorStore, "s1")
        assert store.status == StoreStatus.deleted
        assert store.deleted_at == 100
        assert not purge_started(store)
        assert db.get(VectorStoreFile, "s1").ingestion_generation == claim.generation
        assert db.get(File, "file") is not None


def test_soft_intent_cannot_authorize_finish(state):
    remover = Mock(return_value=True)
    with state.begin() as db:
        assert begin(db, permanent=False)
    with pytest.raises(IngestionConflict):
        with state.begin() as db:
            finish(db, remover)
    remover.assert_not_called()


@pytest.mark.parametrize("result", [False, RuntimeError("timeout")])
def test_failed_permanent_cleanup_retains_hidden_store_and_locators(state, result):
    with state.begin() as db:
        assert begin(db)
    remover = Mock()
    if isinstance(result, Exception):
        remover.side_effect = result
    else:
        remover.return_value = result
    with pytest.raises((StoreDeletionError, RuntimeError)):
        with state.begin() as db:
            finish(db, remover)
    with state() as db:
        store = db.get(VectorStore, "s1")
        assert store.status == StoreStatus.deleted
        assert store.deleted_at == 100
        assert purge_started(store)
        assert store.config["custom"] is True
        assert db.get(VectorStoreFile, "s1") is not None
    # A failed hard purge does not need to wait out the grace period.
    with state.begin() as db:
        assert begin(db, cutoff=50)
    with state.begin() as db:
        assert finish(db, Mock(return_value=True))
    with state() as db:
        assert db.get(VectorStore, "s1") is None
        assert db.get(VectorStoreFile, "s1") is None
        assert db.get(VectorStore, "s2") is not None
        assert db.get(VectorStoreFile, "s2") is not None
        assert db.get(File, "file") is not None


def test_grace_and_changed_state_rechecked_under_lock(state):
    with state.begin() as db:
        assert not begin(db, cutoff=200)  # active candidate was restored or stale
        assert begin(db, permanent=False)
    with state.begin() as db:
        assert not begin(db, cutoff=100)
        assert begin(db, cutoff=101)
    with state() as db:
        assert purge_started(db.get(VectorStore, "s1"))


def test_dry_run_leaves_soft_delete_reversible(state):
    with state.begin() as db:
        assert begin(db, permanent=False)
    with state.begin() as db:
        assert begin(db, cutoff=101, dry_run=True)
    with state() as db:
        assert not purge_started(db.get(VectorStore, "s1"))


def test_stale_physical_identity_and_wrong_tenant_never_delete(state):
    remover = Mock(return_value=True)
    with state.begin() as db:
        assert not begin_store_deletion(
            db, "other", "s1", "physical_s1", permanent=True
        )
        assert not begin_store_deletion(
            db, "owner", "s1", "old_collection", permanent=True
        )
        assert not finish_store_deletion(
            db, "owner", "s1", "old_collection", remove_collection=remover
        )
        assert not finish_store_deletion(
            db, "other", "s1", "physical_s1", remove_collection=remover
        )
    remover.assert_not_called()


def test_quarantine_blocks_normal_store_deletion(state):
    with state.begin() as db:
        db.add(
            AccountErasure(
                subject_hash=subject_hash("owner"), state="pending", created_at=1
            )
        )
    with pytest.raises(HTTPException) as error:
        with state.begin() as db:
            begin(db)
    assert error.value.status_code == 409


def test_collection_names_are_independent_of_public_ids():
    names = {new_collection_name() for _ in range(100)}
    assert len(names) == 100
    assert all(name.startswith("pdvs_") and len(name) == 37 for name in names)
    validate_store_config({"custom": True})
    with pytest.raises(ValueError):
        validate_store_config({PURGE_INTENT: False})


def test_daemon_retries_recent_permanent_intent(state, monkeypatch):
    daemon = import_module(
        "src.api.entities_api.daemons.purge_soft_deleted_vector_stores"
    )
    monkeypatch.setattr(daemon, "DRY_RUN", False)
    monkeypatch.setattr(daemon, "GRACE_HOURS", 48)
    with state.begin() as db:
        assert begin(db)
        db.get(VectorStore, "s1").deleted_at = int(daemon.time.time())
    remover = Mock(return_value=True)
    monkeypatch.setattr(daemon, "delete_qdrant_collection", remover)
    with state() as db:
        assert daemon.purge_soft_deleted(db) == (1, 1)
    remover.assert_called_once_with("physical_s1")


def test_http_create_passes_physical_name_not_public_id(monkeypatch):
    routes = import_module("src.api.entities_api.routers.vectors_router")
    service = Mock()
    service.get_vector_store_by_id.return_value = None
    runtime = Mock()
    monkeypatch.setattr(routes, "VectorStoreDBService", lambda _: service)
    monkeypatch.setattr(routes, "get_vector_runtime", lambda: runtime)
    monkeypatch.setattr(routes, "require_mutable_user", Mock())
    data = SimpleNamespace(
        shared_id="public",
        name="store",
        vector_size=384,
        distance_metric="COSINE",
        config={},
    )
    routes.create_vector_store(data, None, Mock(), SimpleNamespace(user_id="owner"))
    physical = runtime.create_store.call_args.kwargs["store_name"]
    assert physical != data.shared_id
    assert service.create_vector_store.call_args.kwargs["shared_id"] == data.shared_id
    assert service.create_vector_store.call_args.kwargs["collection_name"] == physical


def test_http_raw_upsert_revalidates_store_before_storage(monkeypatch):
    routes = import_module("src.api.entities_api.routers.vectors_router")
    service = Mock()
    store = SimpleNamespace(
        user_id="owner", collection_name="old", status=StoreStatus.active
    )
    service.get_vector_store_by_id.return_value = store
    runtime = Mock()
    monkeypatch.setattr(routes, "VectorStoreDBService", lambda _: service)
    monkeypatch.setattr(routes, "get_vector_runtime", lambda: runtime)
    monkeypatch.setattr(
        routes,
        "lock_active_store",
        Mock(return_value=SimpleNamespace(collection_name="new")),
    )
    with pytest.raises(HTTPException) as error:
        routes.upsert_vectors(
            SimpleNamespace(), "public", Mock(), SimpleNamespace(user_id="owner")
        )
    assert error.value.status_code == 404
    runtime.add_to_store.assert_not_called()
