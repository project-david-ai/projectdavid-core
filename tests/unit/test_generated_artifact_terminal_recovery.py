from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from fastapi import HTTPException
from projectdavid_common.validation import StatusEnum
from projectdavid_orm import Action, File, GeneratedArtifact, Message, Run, Thread, User
from sqlalchemy import event, func, select
from sqlalchemy.engine.create import create_engine
from sqlalchemy.orm import Session

from src.api.entities_api.services import message_service, runs_service
from src.api.entities_api.services.generated_artifact_history import (
    RECOVERY_METADATA_KEY,
    is_artifact_recovery_message,
    project_generated_attachments,
)


@pytest.fixture
def database():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")

    try:
        User.metadata.create_all(
            engine,
            tables=[
                User.__table__,
                Thread.__table__,
                Run.__table__,
                Action.__table__,
                File.__table__,
                Message.__table__,
                GeneratedArtifact.__table__,
            ],
        )
        with Session(engine) as db:
            db.execute(User.__table__.insert(), [{"id": "owner"}, {"id": "other"}])
            for thread_id, owner_id in [("thread", "owner"), ("other_thread", "other")]:
                db.execute(
                    Thread.__table__.insert(),
                    dict(
                        id=thread_id, owner_id=owner_id, created_at=1, object="thread"
                    ),
                )
            for run_id, thread_id, owner_id in [
                ("run_a", "thread", "owner"),
                ("run_b", "thread", "owner"),
                ("run_c", "other_thread", "other"),
            ]:
                db.execute(
                    Run.__table__.insert(),
                    dict(
                        id=run_id,
                        thread_id=thread_id,
                        user_id=owner_id,
                        assistant_id="assistant",
                        status="in_progress",
                        object="thread.run",
                    ),
                )
            db.commit()
            yield db
    finally:
        engine.dispose()


def add_artifact(
    db,
    file_id="file_a",
    *,
    action_id="action_a",
    run_id="run_a",
    owner_id="owner",
    message_id=None,
    deleted_at=None,
    expires_at=None,
    tool_name="code_interpreter",
):
    if db.get(Action, action_id) is None:
        db.add(Action(id=action_id, run_id=run_id, tool_name=tool_name))
    if db.get(File, file_id) is None:
        db.add(
            File(
                id=file_id,
                user_id=owner_id,
                filename=f"{file_id}.csv",
                mime_type="text/csv",
                purpose="assistants",
                bytes=12,
                deleted_at=deleted_at,
                expires_at=expires_at,
            )
        )
    db.flush()
    db.add(
        GeneratedArtifact(action_id=action_id, file_id=file_id, message_id=message_id)
    )
    db.flush()


def reply(message_id="message_a", *, run_id="run_a", sequence_no=1, **kwargs):
    values = dict(
        id=message_id,
        run_id=run_id,
        thread_id="thread",
        assistant_id="assistant",
        role="assistant",
        content="Here are your files.",
        sequence_no=sequence_no,
        created_at=1,
        completed_at=1,
        object="message",
        attachments=[],
        meta_data={},
    )
    values.update(kwargs)
    return Message(**values)


def project(db, *messages, owner="owner", thread="thread"):
    return project_generated_attachments(db, messages, thread_id=thread, owner_id=owner)


@pytest.fixture(autouse=True)
def sqlite_message_sequence(monkeypatch):
    def assign_sequence(mapper, connection, target):
        if target.sequence_no is None:
            target.sequence_no = connection.execute(
                select(func.coalesce(func.max(Message.sequence_no), 0) + 1)
            ).scalar_one()

    event.listen(Message, "before_insert", assign_sequence)
    from src.api.entities_api.services import generated_artifact_history as history

    monkeypatch.setattr(
        history.UtilsInterface.IdentifierService,
        "generate_message_id",
        lambda: f"msg_{uuid4().hex}",
    )
    try:
        yield
    finally:
        event.remove(Message, "before_insert", assign_sequence)


def recover(db, status=StatusEnum.cancelled):
    run = db.get(Run, "run_a")
    runs_service.RunService._transition_with_artifact_recovery(db, run, status)
    return run


@pytest.mark.parametrize(
    "status",
    [StatusEnum.completed, StatusEnum.failed, StatusEnum.cancelled, StatusEnum.expired],
)
def test_terminal_recovery_is_atomic_idempotent_and_visible(database, status):
    db = database
    add_artifact(db)
    add_artifact(db, "file_b", action_id="action_b")
    db.commit()
    recover(db, status)
    db.commit()
    carrier = db.query(Message).one()
    assert is_artifact_recovery_message(carrier)
    assert carrier.attachments == []
    assert carrier.run_id == "run_a"
    assert db.get(Run, "run_a").status == status
    assert {item["file_id"] for item in project(db, carrier)[carrier.id]} == {
        "file_a",
        "file_b",
    }
    recover(db, status)
    db.commit()
    assert db.query(Message).count() == 1


def test_recovery_and_status_rollback_together(database):
    db = database
    add_artifact(db)
    db.commit()
    recover(db)
    db.flush()
    db.rollback()
    assert db.get(Run, "run_a").status == StatusEnum.in_progress
    assert db.query(Message).count() == 0
    assert db.get(GeneratedArtifact, ("action_a", "file_a")).message_id is None


def test_no_empty_carrier_for_active_or_artifact_free_run(database):
    db = database
    recover(db, StatusEnum.completed)
    db.commit()
    assert db.query(Message).count() == 0
    add_artifact(db)
    recover(db, StatusEnum.in_progress)
    db.commit()
    assert db.query(Message).count() == 0


def test_recovery_does_not_steal_or_expose_other_artifacts(database):
    db = database
    existing = reply()
    db.add(existing)
    db.flush()
    add_artifact(db, "bound", message_id=existing.id)
    add_artifact(db, "valid")
    add_artifact(db, "foreign", owner_id="other")
    add_artifact(db, "other_run", action_id="action_b", run_id="run_b")
    add_artifact(db, "deleted", deleted_at=1)
    add_artifact(
        db,
        "expired",
        expires_at=datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=1),
    )
    add_artifact(db, "computer", action_id="action_c", tool_name="computer")
    db.commit()
    recover(db)
    db.commit()
    carrier = db.query(Message).filter(Message.id != existing.id).one()
    assert [a["file_id"] for a in project(db, carrier)[carrier.id]] == ["valid"]
    assert db.get(GeneratedArtifact, ("action_a", "bound")).message_id == existing.id
    assert project(db, carrier, owner="other") == {}


def test_recovery_message_public_only(database, monkeypatch):
    db = database
    add_artifact(db)
    recover(db)
    db.commit()
    carrier = db.query(Message).one()
    monkeypatch.setattr(message_service, "SessionLocal", lambda: Session(db.get_bind()))
    service = message_service.MessageService()
    assert (
        service.list_messages("thread", "owner").data[0].attachments[0]["file_id"]
        == "file_a"
    )
    assert (
        service.retrieve_message(carrier.id, "owner").attachments[0]["file_id"]
        == "file_a"
    )
    assert service.get_raw_messages_internal("thread") == []
    assert service.get_formatted_messages_internal("thread") == []
    with pytest.raises(HTTPException) as exc:
        service._reject_reserved_metadata(
            message_service.validator.MessageCreate(
                thread_id="thread",
                assistant_id="assistant",
                role="assistant",
                content="fake",
                meta_data={RECOVERY_METADATA_KEY: True},
            )
        )
    assert exc.value.status_code == 422


@pytest.mark.parametrize("method", ["cancel_run", "update_run_status"])
def test_run_service_terminal_paths(database, monkeypatch, method):
    db = database
    add_artifact(db)
    db.commit()
    monkeypatch.setattr(runs_service, "SessionLocal", lambda: Session(db.get_bind()))
    service = runs_service.RunService()
    monkeypatch.setattr(service, "_to_read_model", lambda run: run.status)
    if method == "cancel_run":
        with pytest.raises(HTTPException) as exc:
            service.cancel_run("run_a", user_id="other")
        assert exc.value.status_code == 403
        assert db.query(Message).count() == 0
        assert service.cancel_run("run_a", user_id="owner") == StatusEnum.cancelled
    else:
        assert service.update_run_status("run_a", "failed") == StatusEnum.failed
    db.expire_all()
    assert db.query(Message).count() == 1
    assert db.get(GeneratedArtifact, ("action_a", "file_a")).message_id is not None


def test_resumed_epoch_recovery_only_claims_new_artifacts(database):
    db = database
    add_artifact(db)
    recover(db, StatusEnum.failed)
    db.commit()
    first_id = db.query(Message).one().id
    recover(db, StatusEnum.in_progress)
    add_artifact(db, "later", action_id="action_b")
    recover(db, StatusEnum.completed)
    db.commit()
    assert db.query(Message).count() == 2
    assert db.get(GeneratedArtifact, ("action_a", "file_a")).message_id == first_id
    assert db.get(GeneratedArtifact, ("action_b", "later")).message_id != first_id
