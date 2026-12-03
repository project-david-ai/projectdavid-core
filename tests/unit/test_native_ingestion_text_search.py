"""Public and agent text search share the same tenant and publication fence."""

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
from src.api.entities_api.services.ingestion import text_search as search
from src.api.entities_api.services.ingestion.embeddings import (
    MODEL_IDENTITY,
    MODEL_NAME,
    VECTOR_SIZE,
)
from src.api.entities_api.services.ingestion.lifecycle import (
    IngestionConflict,
    Status,
    StoreStatus,
)
from src.api.entities_api.services.ingestion.visibility import visibility_filter

MODEL = MODEL_IDENTITY


@pytest.fixture
def state(monkeypatch):
    engine = create_engine("sqlite://")
    try:
        for model in (User, AccountErasure, File, VectorStore, VectorStoreFile):
            model.__table__.create(engine)
        sessions = sessionmaker(bind=engine)
        with sessions.begin() as db:
            db.add_all([User(id="owner"), User(id="other")])
            db.flush()
            db.add(
                VectorStore(
                    id="store",
                    user_id="owner",
                    name="store",
                    collection_name="collection",
                    vector_size=VECTOR_SIZE,
                    distance_metric="COSINE",
                    status=StoreStatus.active,
                    embedding_model=MODEL,
                    file_count=0,
                )
            )
        encoder = Mock(return_value=[0.1] * VECTOR_SIZE)
        manager = Mock()
        manager.query_store.return_value = [{"id": "point"}]
        monkeypatch.setattr(search, "encode_query", encoder)
        yield SimpleNamespace(sessions=sessions, manager=manager, encoder=encoder)
    finally:
        engine.dispose()


def query(state, owner="owner", **options):
    return search.query_text_store(
        state.manager,
        owner_id=owner,
        store_id="store",
        data=search.TextSearch(query_text="sample", top_k=3, filters={"must": []}),
        session_factory=state.sessions,
        **options,
    )


def test_text_search_uses_store_model_and_publication(state):
    assert query(state) == [{"id": "point"}]
    state.encoder.assert_called_once_with(
        owner_id="owner", embedding_model=MODEL, text="sample"
    )
    state.manager.query_store.assert_called_once_with(
        store_name="collection",
        query_vector=[0.1] * VECTOR_SIZE,
        filters=visibility_filter([], {"must": []}),
        top_k=3,
        score_threshold=0.0,
        offset=0,
    )


def test_text_search_other_tenant_never_encodes(state):
    with pytest.raises(IngestionConflict):
        query(state, owner="other")
    state.encoder.assert_not_called()
    state.manager.query_store.assert_not_called()


def test_text_search_initial_physical_identity_mismatch(state):
    with pytest.raises(IngestionConflict):
        query(state, expected_collection="old_collection")
    state.encoder.assert_not_called()
    state.manager.query_store.assert_not_called()


@pytest.mark.parametrize(
    "field,value,code",
    [
        ("embedding_model", None, 422),
        ("vector_size", 2, 409),
        ("embedding_model", "invalid", 503),
    ],
)
def test_text_search_rejects_unverified_or_incompatible_model(
    state, field, value, code
):
    with state.sessions.begin() as db:
        setattr(db.get(VectorStore, "store"), field, value)
    with pytest.raises(HTTPException) as error:
        query(state)
    assert error.value.status_code == code
    state.encoder.assert_not_called()
    state.manager.query_store.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("collection_name", "replacement"),
        ("embedding_model", MODEL_NAME + "@" + "b" * 40),
        ("vector_size", 2),
        ("status", StoreStatus.deleted),
    ],
)
def test_text_search_rechecks_identity_after_encoding(state, field, value):
    def encode(**kwargs):
        with state.sessions.begin() as db:
            setattr(db.get(VectorStore, "store"), field, value)
        return [0.1] * VECTOR_SIZE

    state.encoder.side_effect = encode
    with pytest.raises(IngestionConflict):
        query(state)
    state.manager.query_store.assert_not_called()


def test_text_search_quarantine_after_encoding(state):
    def encode(**kwargs):
        with state.sessions.begin() as db:
            db.add(
                AccountErasure(
                    subject_hash=subject_hash("owner"), state="pending", created_at=1
                )
            )
        return [0.1] * VECTOR_SIZE

    state.encoder.side_effect = encode
    with pytest.raises(HTTPException) as error:
        query(state)
    assert error.value.status_code == 409
    state.manager.query_store.assert_not_called()


def test_text_search_rechecks_publication_after_encoding(state):
    with state.sessions.begin() as db:
        db.add(
            File(
                id="source",
                user_id="owner",
                filename="a.txt",
                bytes=10,
                purpose="assistants",
                created_at=datetime.now(timezone.utc).replace(tzinfo=None),
            )
        )
        db.flush()
        db.add(
            VectorStoreFile(
                id="association",
                vector_store_id="store",
                source_file_id="source",
                file_name="a.txt",
                file_path="source",
                status=Status.completed,
                ingestion_generation="generation",
                indexed_chunk_count=1,
            )
        )
    assert query(state) == [{"id": "point"}]
    assert state.manager.query_store.call_args.kwargs["filters"] == visibility_filter(
        [("association", "generation", "source")], {"must": []}
    )

    def encode(**kwargs):
        with state.sessions.begin() as db:
            db.get(VectorStoreFile, "association").status = Status.deleted
        return [0.1] * VECTOR_SIZE

    state.encoder.side_effect = encode
    assert query(state) == [{"id": "point"}]
    assert state.manager.query_store.call_args.kwargs["filters"] == visibility_filter(
        [], {"must": []}
    )


def test_text_search_transport_failure_never_queries_storage(state):
    state.encoder.side_effect = HTTPException(status_code=503, detail="Unavailable.")
    with pytest.raises(HTTPException) as error:
        query(state)
    assert error.value.status_code == 503
    state.manager.query_store.assert_not_called()


@pytest.mark.parametrize(
    "fields",
    [
        {"query_text": " "},
        {"query_text": "x" * 4097},
        {"query_text": "sample", "top_k": 101},
        {"query_text": "sample", "filters": {"large": "x" * 65536}},
        {"query_text": "sample", "embedding_model": MODEL},
    ],
)
def test_text_search_input_bounds(fields):
    with pytest.raises(ValidationError):
        search.TextSearch(**fields)


def test_public_search_union_rejects_ambiguous_request():
    from src.api.entities_api.services.vector_runtime.schemas import VectorSearch

    contract = TypeAdapter(VectorSearch | search.TextSearch)
    assert isinstance(
        contract.validate_python({"query_text": "sample"}), search.TextSearch
    )
    assert isinstance(contract.validate_python({"query_vector": [1.0]}), VectorSearch)
    with pytest.raises(ValidationError):
        contract.validate_python({"query_text": "sample", "query_vector": [1.0]})


@pytest.mark.parametrize("requester", ["owner", "admin", "other"])
def test_public_text_search_uses_authorized_owner_and_physical_collection(
    monkeypatch, requester
):
    routes = import_module("src.api.entities_api.routers.vectors_router")
    store = SimpleNamespace(
        user_id="owner", collection_name="collection", status=StoreStatus.active
    )
    service = Mock()
    service.get_vector_store_by_id.return_value = store
    db = Mock()
    manager = Mock()
    native = Mock(return_value=[{"id": "point", "metadata": {}, "score": 0.9}])
    monkeypatch.setattr(routes, "VectorStoreDBService", lambda _: service)
    monkeypatch.setattr(routes, "_is_admin", lambda user, _: user == "admin")
    monkeypatch.setattr(routes, "get_vector_runtime", lambda: manager)
    monkeypatch.setattr(routes, "query_text_store", native)
    data = search.TextSearch(query_text="sample")
    if requester == "other":
        with pytest.raises(HTTPException) as error:
            routes.search_vectors(data, "store", db, SimpleNamespace(user_id=requester))
        assert error.value.status_code == 404
        native.assert_not_called()
        return
    result = routes.search_vectors(
        data, "store", db, SimpleNamespace(user_id=requester)
    )
    db.rollback.assert_called_once()
    native.assert_called_once_with(
        manager,
        owner_id="owner",
        store_id="store",
        data=data,
        expected_collection="collection",
    )
    assert result[0]["vector_id"] == "point"
    assert result[0]["store_id"] == "store"
