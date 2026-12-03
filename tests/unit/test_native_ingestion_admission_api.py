"""Native API admission and read contract with real SQL transactions."""

from datetime import datetime, timezone
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError
from sqlalchemy.engine import create_engine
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
    Status,
    StoreStatus,
)
from src.api.entities_api.services.ingestion.native_api import (
    NativeAttachmentCreate,
    RawAttachmentCreate,
    admit_attachment,
    read_attachments,
    validate_embedding_model,
)

MODEL = MODEL_IDENTITY


@pytest.fixture
def state(monkeypatch):
    monkeypatch.setenv("INGESTION_EMBEDDING_MODEL", MODEL)
    engine = create_engine("sqlite://")
    for model in (User, File, VectorStore, VectorStoreFile, AccountErasure):
        model.__table__.create(engine)
    sessions = sessionmaker(bind=engine, autoflush=False)
    with sessions.begin() as db:
        db.add_all([User(id="owner"), User(id="other")])
        db.flush()
        db.add_all(
            [
                File(
                    id="source",
                    user_id="owner",
                    filename="a.txt",
                    bytes=10,
                    purpose="assistants",
                    created_at=datetime.now(timezone.utc).replace(tzinfo=None),
                ),
                File(
                    id="other_file",
                    user_id="other",
                    filename="b.txt",
                    bytes=10,
                    purpose="assistants",
                    created_at=datetime.now(timezone.utc).replace(tzinfo=None),
                ),
                VectorStore(
                    id="store",
                    user_id="owner",
                    name="store",
                    collection_name="physical",
                    vector_size=VECTOR_SIZE,
                    distance_metric="COSINE",
                    embedding_model=MODEL,
                    status=StoreStatus.active,
                    file_count=0,
                ),
            ]
        )
    yield sessions
    engine.dispose()


def attach(db, file_id="source"):
    return admit_attachment(db, "owner", "store", file_id, collection_name="physical")


def test_native_admission_is_idempotent_and_returns_authoritative_status(state):
    with state.begin() as db:
        first = attach(db)
        second = attach(db)
        assert first.id == second.id
        assert first.source_file_id == "source"
        assert first.status == Status.queued
        assert first.indexed_chunk_count is None
        assert first.source_available is True
        assert db.get(VectorStore, "store").file_count == 1
    with state.begin() as db:
        assert (
            read_attachments(db, "owner", "store", association_id=first.id).id
            == first.id
        )
        assert [r.id for r in read_attachments(db, "owner", "store")] == [first.id]


def test_native_admission_rolls_back_with_caller(state):
    with state() as db:
        first = attach(db)
        db.rollback()
    with state() as db:
        assert db.get(VectorStoreFile, first.id) is None
        assert db.get(VectorStore, "store").file_count == 0


def test_native_admission_rejects_wrong_tenant_and_physical_identity(state):
    with pytest.raises(IngestionConflict):
        with state.begin() as db:
            attach(db, "other_file")
    with pytest.raises(IngestionConflict):
        with state.begin() as db:
            admit_attachment(db, "owner", "store", "source", collection_name="stale")
    with state() as db:
        assert db.get(VectorStore, "store").file_count == 0


def test_native_admission_rejects_raw_store(state):
    with state.begin() as db:
        db.get(VectorStore, "store").embedding_model = None
    with pytest.raises(HTTPException) as error:
        with state.begin() as db:
            attach(db)
    assert error.value.status_code == 409


def test_native_admission_rejects_unsupported_suffix_without_queueing(state):
    with state.begin() as db:
        db.get(File, "source").filename = "unsupported.exe"
    with pytest.raises(ValueError):
        with state.begin() as db:
            attach(db)
    with state() as db:
        assert db.get(VectorStore, "store").file_count == 0


def test_native_read_reports_unavailable_source_and_hides_tombstone(state):
    with state.begin() as db:
        attachment = attach(db)
    with state.begin() as db:
        db.get(File, "source").deleted_at = 1
        db.get(VectorStoreFile, attachment.id).status = Status.completed
        db.flush()
        result = read_attachments(db, "owner", "store", association_id=attachment.id)
        assert result.source_available is False
        assert result.status == Status.completed
        db.get(VectorStoreFile, attachment.id).status = Status.deleted
        db.flush()
        assert read_attachments(db, "owner", "store") == []
        with pytest.raises(HTTPException) as error:
            read_attachments(db, "owner", "store", association_id=attachment.id)
        assert error.value.status_code == 404


def test_native_read_and_admission_respect_quarantine(state):
    with state.begin() as db:
        db.add(
            AccountErasure(
                subject_hash=subject_hash("owner"), state="pending", created_at=1
            )
        )
    for op in (attach, lambda db: read_attachments(db, "owner", "store")):
        with pytest.raises(HTTPException) as error:
            with state.begin() as db:
                op(db)
        assert error.value.status_code == 409


def test_model_identity_and_dimensions_are_explicit(state, monkeypatch):
    validate_embedding_model(None, 384, "COSINE")
    validate_embedding_model(None, 2, "DOT")
    with pytest.raises(ValueError):
        validate_embedding_model(MODEL, 384, "COSINE")
    validate_embedding_model(MODEL, VECTOR_SIZE, "cosine")
    with pytest.raises(ValueError):
        validate_embedding_model(MODEL, 3, "COSINE")
    with pytest.raises(ValueError):
        validate_embedding_model(MODEL, VECTOR_SIZE, "DOT")
    with pytest.raises(ValueError):
        validate_embedding_model(MODEL.split("@")[0], VECTOR_SIZE, "COSINE")
    monkeypatch.delenv("INGESTION_EMBEDDING_MODEL")
    with pytest.raises(HTTPException) as error:
        validate_embedding_model(MODEL, VECTOR_SIZE, "COSINE")
    assert error.value.status_code == 503


def test_native_request_cannot_supply_status_or_mix_raw_fields():
    adapter = TypeAdapter(NativeAttachmentCreate | RawAttachmentCreate)
    assert isinstance(
        adapter.validate_python({"source_file_id": "source"}), NativeAttachmentCreate
    )
    with pytest.raises(ValidationError):
        adapter.validate_python(
            {
                "source_file_id": "source",
                "status": "completed",
                "file_id": "fake",
                "file_path": "x",
                "file_name": "x",
            }
        )


def test_http_admission_uses_store_owner_and_commits(monkeypatch):
    routes = import_module("src.api.entities_api.routers.vectors_router")
    store = SimpleNamespace(
        user_id="owner", status=StoreStatus.active, collection_name="physical"
    )
    service = Mock()
    service.get_vector_store_by_id.return_value = store
    monkeypatch.setattr(routes, "VectorStoreDBService", lambda _: service)
    monkeypatch.setattr(routes, "_is_admin", Mock(return_value=True))
    native = Mock(return_value="result")
    monkeypatch.setattr(routes, "admit_attachment", native)
    db = Mock()
    assert (
        routes.add_file(
            NativeAttachmentCreate(source_file_id="source"),
            "store",
            db,
            SimpleNamespace(user_id="admin"),
        )
        == "result"
    )
    native.assert_called_once_with(
        db, "owner", "store", "source", collection_name="physical"
    )
    db.commit.assert_called_once()
    service.create_vector_store_file.assert_not_called()


def test_http_raw_upsert_rejects_native_store(monkeypatch):
    routes = import_module("src.api.entities_api.routers.vectors_router")
    store = SimpleNamespace(
        user_id="owner",
        status=StoreStatus.active,
        collection_name="physical",
        embedding_model=MODEL,
    )
    service = Mock()
    service.get_vector_store_by_id.return_value = store
    monkeypatch.setattr(routes, "VectorStoreDBService", lambda _: service)
    monkeypatch.setattr(routes, "lock_active_store", Mock(return_value=store))
    runtime = Mock()
    monkeypatch.setattr(routes, "get_vector_runtime", runtime)
    with pytest.raises(HTTPException) as error:
        routes.upsert_vectors(
            SimpleNamespace(), "store", Mock(), SimpleNamespace(user_id="owner")
        )
    assert error.value.status_code == 409
    runtime.assert_not_called()


def test_http_create_persists_native_model(state, monkeypatch):
    routes = import_module("src.api.entities_api.routers.vectors_router")
    service = Mock()
    service.get_vector_store_by_id.return_value = None
    monkeypatch.setattr(routes, "VectorStoreDBService", lambda _: service)
    monkeypatch.setattr(routes, "require_mutable_user", Mock())
    runtime = Mock()
    monkeypatch.setattr(routes, "get_vector_runtime", lambda: runtime)
    data = SimpleNamespace(
        shared_id="new",
        name="new",
        vector_size=VECTOR_SIZE,
        distance_metric="COSINE",
        config={},
        embedding_model=MODEL,
    )
    routes.create_vector_store(data, None, Mock(), SimpleNamespace(user_id="owner"))
    assert service.create_vector_store.call_args.kwargs["embedding_model"] == MODEL
