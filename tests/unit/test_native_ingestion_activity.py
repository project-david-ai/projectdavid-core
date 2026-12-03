"""Detached worker drain; SQLite tests do not establish MySQL concurrency."""

from dataclasses import replace

import pytest
from fastapi import HTTPException
from projectdavid_orm import IngestionActivity
from sqlalchemy import delete, event, select
from sqlalchemy.engine import Engine, create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from src.api.entities_api.models.models import AccountErasure, User
from src.api.entities_api.services.erasure_state import lock_user, subject_hash
from src.api.entities_api.services.ingestion.activity import (
    acknowledge_activity,
    register_activity,
    require_ingestion_drain,
)


@pytest.fixture
def sessions():
    engine = create_engine("sqlite://")
    assert isinstance(engine, Engine)

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")

    for model in (User, AccountErasure, IngestionActivity):
        model.__table__.create(engine)
    factory = sessionmaker(bind=engine)
    with factory.begin() as db:
        db.add_all([User(id="owner"), User(id="other")])
    try:
        yield factory
    finally:
        engine.dispose()


def admit(sessions, user="owner", worker="worker-a", kind="document", clock=lambda: 1):
    return register_activity(
        sessions, user_id=user, worker_id=worker, kind=kind, clock=clock
    )


def drain(sessions, user="owner"):
    with sessions.begin() as db:
        lock_user(db, user)
        require_ingestion_drain(db, user)


def quarantine(sessions):
    with sessions.begin() as db:
        lock_user(db, "owner")
        db.add(
            AccountErasure(
                subject_hash=subject_hash("owner"), state="pending", created_at=1
            )
        )


def test_durable_activity_blocks_drain_until_acknowledged(sessions):
    activity = admit(sessions)
    with sessions() as db:
        assert db.get(IngestionActivity, activity.id).worker_id == "worker-a"
    with pytest.raises(HTTPException) as error:
        drain(sessions)
    assert error.value.status_code == 409
    assert acknowledge_activity(sessions, activity)
    drain(sessions)
    assert not acknowledge_activity(sessions, activity)


def test_old_activity_and_new_attempt_are_independent(sessions):
    old = admit(sessions, clock=lambda: 1)
    new = admit(sessions, worker="worker-b", clock=lambda: 2_000_000_000)
    assert old.id != new.id
    assert acknowledge_activity(sessions, new)
    with pytest.raises(HTTPException):
        drain(sessions)
    assert acknowledge_activity(sessions, old)
    drain(sessions)


def test_wrong_worker_or_tenant_cannot_acknowledge(sessions):
    activity = admit(sessions)
    assert not acknowledge_activity(sessions, replace(activity, worker_id="worker-b"))
    assert not acknowledge_activity(sessions, replace(activity, user_id="other"))
    with pytest.raises(HTTPException):
        drain(sessions)
    drain(sessions, "other")


def test_quarantine_blocks_new_activity_but_allows_acknowledgement(sessions):
    activity = admit(sessions)
    quarantine(sessions)
    with pytest.raises(HTTPException) as error:
        admit(sessions)
    assert error.value.status_code == 409
    with pytest.raises(HTTPException):
        drain(sessions)
    assert acknowledge_activity(sessions, activity)
    drain(sessions)


def test_query_activity_also_blocks_erasure(sessions):
    activity = admit(sessions, kind="query")
    with pytest.raises(HTTPException):
        drain(sessions)
    assert acknowledge_activity(sessions, activity)
    drain(sessions)


def test_invalid_kind_and_missing_user_never_register(sessions):
    with pytest.raises(ValueError):
        admit(sessions, kind="invalid")
    with pytest.raises(HTTPException) as error:
        admit(sessions, user="missing")
    assert error.value.status_code == 404
    with sessions() as db:
        assert db.execute(select(IngestionActivity.id)).first() is None


def test_foreign_key_restricts_user_deletion_while_activity_exists(sessions):
    activity = admit(sessions)
    with pytest.raises(IntegrityError):
        with sessions.begin() as db:
            db.execute(delete(User).where(User.id == "owner"))
    assert acknowledge_activity(sessions, activity)
    drain(sessions)


def test_account_coordinator_blocks_before_physical_cleanup(monkeypatch):
    from importlib import import_module
    from unittest.mock import MagicMock, Mock

    coordinator = import_module("src.api.entities_api.services.account_erasure")
    db = MagicMock()
    storage = Mock()
    monkeypatch.setattr(coordinator, "begin_erasure", Mock(return_value="pending"))
    monkeypatch.setattr(
        coordinator, "request_activity", Mock(active_count=Mock(return_value=0))
    )
    monkeypatch.setattr(coordinator, "SessionLocal", lambda: db)
    monkeypatch.setattr(coordinator, "lock_user", Mock(return_value=object()))
    monkeypatch.setattr(coordinator, "erasure_state", Mock(return_value="pending"))
    guard = Mock(side_effect=HTTPException(status_code=409, detail="Ingestion active"))
    monkeypatch.setattr(coordinator, "require_ingestion_drain", guard)
    with pytest.raises(HTTPException) as error:
        coordinator.erase_user(storage, "owner")
    assert error.value.status_code == 409
    guard.assert_called_once_with(db.__enter__.return_value, "owner")
    storage._erase_physical_files.assert_not_called()
    storage._erase_vector_store_collections.assert_not_called()
