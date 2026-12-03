"""Purge failures must retain storage locators for a later retry."""

import importlib.util
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.engine import create_engine
from sqlalchemy.orm import sessionmaker

from src.api.entities_api.models.models import (
    AccountErasure,
    File,
    FileStorage,
    User,
    VectorStore,
    VectorStoreFile,
)
from src.api.entities_api.services.ingestion.lifecycle import Status, StoreStatus

ROOT = Path(__file__).resolve().parents[2]


def load_cli(monkeypatch, name):
    # The unchanged vector-store daemon still uses the short bootstrap path.
    if name == "purge_soft_deleted_vector_stores":
        stub = ModuleType("entities_api.db.database")
        stub.SessionLocal = Mock()
        stub.wait_for_databases = Mock()
        monkeypatch.setitem(sys.modules, stub.__name__, stub)
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "src/api/entities_api/daemons" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "DRY_RUN", False)
    return module


@pytest.fixture
def sessions():
    engine = create_engine("sqlite://")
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
            db.add(User(id="owner"))
            db.flush()
            db.add(
                File(
                    id="f",
                    user_id="owner",
                    filename="file.txt",
                    bytes=4,
                    expires_at=datetime(2000, 1, 1),
                    purpose="assistants",
                    deleted_at=1,
                )
            )
            db.add(
                VectorStore(
                    id="s",
                    user_id="owner",
                    name="store",
                    collection_name="collection",
                    vector_size=384,
                    distance_metric="COSINE",
                    deleted_at=1,
                    status=StoreStatus.deleted,
                    file_count=1,
                )
            )
            db.flush()
            db.add_all(
                [
                    FileStorage(file_id="f", storage_path="first.txt"),
                    FileStorage(file_id="f", storage_path="second.txt"),
                    VectorStoreFile(
                        id="a",
                        vector_store_id="s",
                        source_file_id="f",
                        file_name="file.txt",
                        file_path="f",
                        status=Status.completed,
                        ingestion_generation="gen",
                        indexed_chunk_count=1,
                    ),
                ]
            )
        yield sessions
    finally:
        engine.dispose()


@pytest.fixture(params=["purge_expired_files", "purge_soft_deleted_files"])
def file_purger(request, monkeypatch, tmp_path):
    module = load_cli(monkeypatch, request.param)
    monkeypatch.setattr(module, "SHARED_PATH", str(tmp_path))
    purge = getattr(
        module,
        (
            "purge_expired"
            if request.param == "purge_expired_files"
            else "purge_soft_deleted"
        ),
    )
    return module, purge


def counts(db, *tables):
    queries = {
        "files": "SELECT COUNT(*) FROM files",
        "file_storage": "SELECT COUNT(*) FROM file_storage",
        "vector_stores": "SELECT COUNT(*) FROM vector_stores",
        "vector_store_files": "SELECT COUNT(*) FROM vector_store_files",
    }
    return tuple(db.execute(text(queries[table])).scalar_one() for table in tables)


def test_file_replica_failure_retains_all_locators(file_purger, sessions, tmp_path):
    module, purge = file_purger
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("first")
    second.mkdir()  # unlink must fail; this simulates an inaccessible replica.
    with sessions() as db:
        assert purge(db) == (1, 0)
        assert counts(db, "files", "file_storage") == (1, 2)
        assert not first.exists()
        assert second.exists()
        assert db.get(VectorStoreFile, "a").status == Status.completed
        second.rmdir()
        second.write_text("second")
        assert purge(db) == (1, 1)
        assert counts(db, "files", "file_storage") == (0, 0)
        assert not second.exists()
        row = db.get(VectorStoreFile, "a")
        assert row.status == Status.deleted
        assert row.source_file_id == "f"
        assert row.ingestion_generation == "gen"
        assert db.get(VectorStore, "s").file_count == 0


def test_file_dry_run(file_purger, sessions, monkeypatch, tmp_path):
    module, purge = file_purger
    monkeypatch.setattr(module, "DRY_RUN", True)
    for name in ("first.txt", "second.txt"):
        (tmp_path / name).write_text("data")
    with sessions() as db:
        assert purge(db) == (1, 1)
        assert counts(db, "files", "file_storage") == (1, 2)
        assert (tmp_path / "first.txt").exists()
        assert (tmp_path / "second.txt").exists()


def test_file_rejects_escaping_locator(file_purger, sessions, tmp_path):
    module, purge = file_purger
    (tmp_path / "first.txt").write_text("data")
    with sessions() as db:
        db.execute(
            text(
                "UPDATE file_storage SET storage_path = '../escape.txt' WHERE storage_path = 'second.txt'"
            )
        )
        db.commit()
        assert purge(db) == (1, 0)
        assert counts(db, "files", "file_storage") == (1, 2)
        assert (tmp_path / "first.txt").exists()


def test_expiry_protects_all_model_replicas(monkeypatch, sessions, tmp_path):
    module = load_cli(monkeypatch, "purge_expired_files")
    monkeypatch.setattr(module, "SHARED_PATH", str(tmp_path))
    (tmp_path / "first.txt").write_text("data")
    with sessions() as db:
        db.execute(
            text(
                "UPDATE file_storage SET storage_path = 'models/second.txt' WHERE storage_path = 'second.txt'"
            )
        )
        db.commit()
        assert module.purge_expired(db) == (0, 0)
        assert counts(db, "files", "file_storage") == (1, 2)
        assert (tmp_path / "first.txt").exists()


def test_collection_failure_retains_locators(monkeypatch, sessions):
    module = load_cli(monkeypatch, "purge_soft_deleted_vector_stores")
    delete = Mock(return_value=httpx.Response(200, json={"result": True}))
    get = Mock(return_value=httpx.Response(200))
    monkeypatch.setattr(httpx, "delete", delete)
    monkeypatch.setattr(httpx, "get", get)
    with sessions() as db:
        assert module.purge_soft_deleted(db) == (1, 0)
        assert counts(db, "vector_stores", "vector_store_files") == (1, 1)
        get.return_value = httpx.Response(404)
        assert module.purge_soft_deleted(db) == (1, 1)
        assert counts(db, "vector_stores", "vector_store_files") == (0, 0)


@pytest.mark.parametrize(
    "response", [httpx.Response(500), httpx.Response(200, json={"result": False})]
)
def test_collection_rejects_unconfirmed_delete(monkeypatch, response):
    module = load_cli(monkeypatch, "purge_soft_deleted_vector_stores")
    monkeypatch.setattr(httpx, "delete", Mock(return_value=response))
    get = Mock()
    monkeypatch.setattr(httpx, "get", get)
    assert not module.delete_qdrant_collection("collection")
    get.assert_not_called()


def test_collection_already_absent(monkeypatch):
    module = load_cli(monkeypatch, "purge_soft_deleted_vector_stores")
    monkeypatch.setattr(httpx, "delete", Mock(return_value=httpx.Response(404)))
    monkeypatch.setattr(httpx, "get", Mock(return_value=httpx.Response(404)))
    assert module.delete_qdrant_collection("collection")


def test_missing_share_retains_locators(file_purger, sessions, monkeypatch, tmp_path):
    module, purge = file_purger
    monkeypatch.setattr(module, "SHARED_PATH", str(tmp_path / "missing"))
    with sessions() as db:
        assert purge(db) == (1, 0)
        assert counts(db, "files", "file_storage") == (1, 2)
