"""Deletion transactions, failure retention and exact Samba removal."""

from unittest.mock import Mock

import pytest
from fastapi import HTTPException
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
from src.api.entities_api.services.ingestion.lifecycle import Status, StoreStatus
from src.api.entities_api.services.ingestion.source_deletion import (
    SourceDeletionError,
    delete_source,
    remove_samba_replicas,
    soft_delete_source,
)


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
                )
            )
            for store_id in ("s1", "s2"):
                db.add(
                    VectorStore(
                        id=store_id,
                        user_id="owner",
                        name=store_id,
                        collection_name=store_id,
                        vector_size=384,
                        distance_metric="COSINE",
                        status=StoreStatus.active,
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


def remove(db, callback, owner="owner", eligible=lambda source, replicas: True):
    return delete_source(db, owner, "file", eligible=eligible, remove_replicas=callback)


def test_source_removal_tombstones_all_managed_associations(state):
    callback = Mock(return_value=True)
    with state.begin() as db:
        assert remove(db, callback)
    callback.assert_called_once_with(("a.txt", "b.txt"))
    with state() as db:
        assert db.get(File, "file") is None
        assert db.query(FileStorage).count() == 0
        for store_id in ("s1", "s2"):
            row = db.get(VectorStoreFile, store_id)
            assert row.status == Status.deleted
            assert row.source_file_id == "file"
            assert row.ingestion_generation == "gen"
            assert row.lease_expires_at is None
            assert row.next_attempt_at is None
            assert db.get(VectorStore, store_id).file_count == (
                1 if store_id == "s1" else 0
            )
        assert db.get(VectorStoreFile, "raw").status == Status.completed
    with state.begin() as db:
        assert not remove(db, callback)
    assert callback.call_count == 1


@pytest.mark.parametrize("failure", [False, RuntimeError("storage error")])
def test_source_removal_failure_preserves_locators(state, failure):
    callback = Mock(return_value=False)
    if isinstance(failure, Exception):
        callback.side_effect = failure
    with pytest.raises(RuntimeError):
        with state.begin() as db:
            remove(db, callback)
    with state() as db:
        assert db.get(File, "file") is not None
        assert db.query(FileStorage).count() == 2
        assert db.get(VectorStoreFile, "s1").status == Status.processing
        assert db.get(VectorStore, "s1").file_count == 2


def test_wrong_tenant_and_changed_eligibility_do_not_delete(state):
    callback = Mock()
    with state.begin() as db:
        assert not remove(db, callback, owner="other")
        assert not remove(db, callback, eligible=lambda source, replicas: False)
    callback.assert_not_called()


def test_quarantine_blocks_source_mutation(state):
    with state.begin() as db:
        db.add(
            AccountErasure(
                subject_hash=subject_hash("owner"), state="pending", created_at=1
            )
        )
    callback = Mock()
    with pytest.raises(HTTPException) as exc:
        with state.begin() as db:
            remove(db, callback)
    assert exc.value.status_code == 409
    callback.assert_not_called()


def test_soft_delete_keeps_recovery_locators_and_associations(state):
    with state.begin() as db:
        assert soft_delete_source(db, "owner", "file")
    with state.begin() as db:
        assert not soft_delete_source(db, "owner", "file")
        assert db.get(File, "file").deleted_at is not None
        assert db.query(FileStorage).count() == 2
        assert db.get(VectorStoreFile, "s1").status == Status.processing


def test_samba_retries_confirm_absence_and_closes_connection():
    client = Mock()
    client.list_files.side_effect = [["A.TXT"], [], [], []]
    assert remove_samba_replicas(("a.txt", "b.txt"), client_factory=lambda: client)
    client.delete_file.assert_called_once_with("a.txt")
    client.conn.close.assert_called_once_with()


def test_samba_unconfirmed_absence_fails_closed():
    client = Mock()
    client.list_files.return_value = ["a.txt"]
    with pytest.raises(SourceDeletionError):
        remove_samba_replicas(("a.txt",), client_factory=lambda: client)
    client.conn.close.assert_called_once_with()


@pytest.mark.parametrize("path", ["../escape.txt", "*.txt", "/root.txt"])
def test_samba_validates_every_locator_before_connecting(path):
    factory = Mock()
    with pytest.raises(SourceDeletionError):
        remove_samba_replicas(("valid.txt", path), client_factory=factory)
    factory.assert_not_called()
