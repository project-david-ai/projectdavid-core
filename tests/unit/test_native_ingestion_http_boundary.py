"""HTTP boundary wiring; the actual visibility filter has its own tests."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException

from src.api.entities_api.services.ingestion.lifecycle import (
    IngestionConflict,
    Status,
    StoreStatus,
)
from src.api.entities_api.services.vector_runtime.schemas import VectorSearch

routes = import_module("src.api.entities_api.routers.vectors_router")


@pytest.fixture
def boundary(monkeypatch):
    store = SimpleNamespace(
        user_id="owner",
        collection_name="collection",
        vector_size=2,
        status=StoreStatus.active,
        deleted_at=None,
    )

    service = Mock()
    service.get_vector_store_by_id.return_value = store

    runtime = Mock()
    db = Mock()

    visible = Mock(
        return_value=[{"id": "point", "score": 0.9, "text": "x", "metadata": {}}]
    )

    admin = Mock(return_value=False)
    lock = Mock()

    monkeypatch.setattr(routes, "VectorStoreDBService", lambda _: service)
    monkeypatch.setattr(routes, "get_vector_runtime", lambda: runtime)
    monkeypatch.setattr(routes, "query_visible_store", visible)
    monkeypatch.setattr(routes, "_is_admin", admin)
    monkeypatch.setattr(routes, "require_mutable_user", lock)

    return SimpleNamespace(
        store=store,
        service=service,
        runtime=runtime,
        db=db,
        visible=visible,
        admin=admin,
        lock=lock,
    )


def search(boundary, user="owner", vector=None):
    data = VectorSearch(
        query_vector=vector if vector is not None else [1.0, 0.0],
        filters={"must": []},
        top_k=3,
    )

    return routes.search_vectors(
        data,
        "store",
        boundary.db,
        SimpleNamespace(user_id=user),
    )


@pytest.mark.parametrize("user", ["owner", "admin"])
def test_search_uses_authorized_store_owner(boundary, user):
    boundary.admin.return_value = user == "admin"

    result = search(boundary, user)

    boundary.visible.assert_called_once_with(
        boundary.runtime,
        owner_id="owner",
        store_id="store",
        query_vector=[1.0, 0.0],
        filters={"must": []},
        top_k=3,
        vector_field=None,
        score_threshold=0.0,
        offset=0,
    )

    boundary.runtime.query_store.assert_not_called()

    assert result[0]["store_id"] == "store"
    assert result[0]["vector_id"] == "point"
    assert result[0]["meta_data"] == {}


def test_search_rejects_other_tenant(boundary):
    with pytest.raises(HTTPException) as exc:
        search(boundary, "other")

    assert exc.value.status_code == 404
    boundary.visible.assert_not_called()


def test_search_rejects_wrong_dimensions(boundary):
    with pytest.raises(HTTPException) as exc:
        search(boundary, vector=[1.0])

    assert exc.value.status_code == 422
    boundary.visible.assert_not_called()


@pytest.mark.parametrize(
    "failure, code",
    [
        (IngestionConflict("unavailable"), 404),
        (HTTPException(status_code=409, detail="Account deletion is pending."), 409),
        (RuntimeError("storage failure"), 503),
    ],
)
def test_search_fails_closed(boundary, failure, code):
    boundary.visible.side_effect = failure

    with pytest.raises(HTTPException) as exc:
        search(boundary)

    assert exc.value.status_code == code
    boundary.runtime.query_store.assert_not_called()


@pytest.mark.parametrize("source_id", ["source", None])
def test_only_legacy_status_can_be_changed(boundary, source_id):
    row = SimpleNamespace(
        source_file_id=source_id,
        status=Status.queued,
    )

    boundary.db.execute.return_value.scalar_one_or_none.side_effect = [
        boundary.store,
        row,
    ]

    data = SimpleNamespace(
        status=Status.completed,
        error_message=None,
    )

    def update():
        return routes.update_file_status(
            data,
            "store",
            "association",
            boundary.db,
            SimpleNamespace(user_id="owner"),
        )

    if source_id is not None:
        with pytest.raises(HTTPException) as exc:
            update()

        assert exc.value.status_code == 409
        boundary.service.update_vector_store_file_status.assert_not_called()
    else:
        update()

        boundary.service.update_vector_store_file_status.assert_called_once_with(
            "association",
            Status.completed,
            None,
        )

    boundary.lock.assert_called_once_with(boundary.db, "owner")
