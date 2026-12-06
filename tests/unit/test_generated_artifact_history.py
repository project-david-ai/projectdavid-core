from datetime import datetime, timedelta, timezone

import pytest
from projectdavid_orm import Action, File, GeneratedArtifact, Message, Run, Thread, User
from sqlalchemy import event
from sqlalchemy.engine.create import create_engine
from sqlalchemy.orm import Session

from src.api.entities_api.services import message_service
from src.api.entities_api.services.generated_artifact_history import (
    bind_pending_generated_artifacts,
    is_conversational_reply,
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


def test_binding_is_atomic_and_historical_projection_is_lean(database):
    db = database
    add_artifact(db)
    db.commit()
    message = reply()
    bind_pending_generated_artifacts(db, message)
    db.commit()
    assert db.get(GeneratedArtifact, ("action_a", "file_a")).message_id == message.id
    assert db.get(Message, message.id).attachments == []
    assert project(db, message) == {
        message.id: [
            {
                "type": "file",
                "file_id": "file_a",
                "filename": "file_a.csv",
                "mime_type": "text/csv",
            }
        ]
    }


def test_rollback_preserves_pending_association(database):
    db = database
    add_artifact(db)
    db.commit()
    bind_pending_generated_artifacts(db, reply())
    db.flush()
    db.rollback()
    assert db.get(Message, "message_a") is None
    assert db.get(GeneratedArtifact, ("action_a", "file_a")).message_id is None


def test_multiple_actions_and_replies_do_not_steal_artifacts(database):
    db = database
    add_artifact(db)
    add_artifact(db, "file_b", action_id="action_b")
    add_artifact(db, "foreign_run_file", action_id="action_other", run_id="run_b")
    first = reply()
    bind_pending_generated_artifacts(db, first)
    db.commit()
    add_artifact(db, "file_c", action_id="action_c")
    second = reply("message_b", sequence_no=2)
    bind_pending_generated_artifacts(db, second)
    db.commit()
    assert {x["file_id"] for x in project(db, first)[first.id]} == {"file_a", "file_b"}
    assert [x["file_id"] for x in project(db, second)[second.id]] == ["file_c"]
    assert (
        db.get(GeneratedArtifact, ("action_other", "foreign_run_file")).message_id
        is None
    )


@pytest.mark.parametrize(
    "values",
    [
        {"role": "tool"},
        {"content": '<fc>{"name":"code_interpreter"}</fc>'},
        {"content": '[{"function":{"name":"code_interpreter"}}]'},
        {"content": '{"tool_calls":[{"id":"call_a"}]}'},
        {"tool_calls": [{"function": {"name": "code_interpreter"}}]},
        {"tool_call_id": "call_a"},
        {"content": ""},
    ],
)
def test_internal_messages_never_claim_pending_artifacts(database, values):
    db = database
    add_artifact(db)
    message = reply(**values)
    assert not is_conversational_reply(message)
    bind_pending_generated_artifacts(db, message)
    db.commit()
    assert db.get(GeneratedArtifact, ("action_a", "file_a")).message_id is None
    assert project(db, message) == {}


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled", "expired"])
def test_terminal_run_retains_bound_artifacts(database, status):
    db = database
    add_artifact(db)
    message = reply()
    bind_pending_generated_artifacts(db, message)
    db.get(Run, "run_a").status = status
    if status == "cancelled":
        db.get(Run, "run_a").cancelled_at = 1
    db.commit()
    assert project(db, message)[message.id][0]["file_id"] == "file_a"


def test_project_rejects_corrupt_provenance_and_unavailable_files(database):
    db = database
    message = reply()
    db.add(message)
    db.flush()
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    add_artifact(db, "valid", message_id=message.id)
    add_artifact(db, "deleted", message_id=message.id, deleted_at=1)
    add_artifact(
        db, "expired", message_id=message.id, expires_at=now - timedelta(days=1)
    )
    add_artifact(db, "foreign_owner", owner_id="other", message_id=message.id)
    add_artifact(
        db, "wrong_run", action_id="action_b", run_id="run_b", message_id=message.id
    )
    add_artifact(
        db,
        "wrong_thread",
        action_id="action_c",
        run_id="run_c",
        owner_id="other",
        message_id=message.id,
    )
    add_artifact(
        db,
        "wrong_tool",
        action_id="action_d",
        tool_name="computer",
        message_id=message.id,
    )
    db.commit()
    assert [x["file_id"] for x in project(db, message)[message.id]] == ["valid"]
    assert project(db, message, owner="other") == {}
    assert project(db, message, thread="other_thread") == {}


@pytest.mark.parametrize(
    "values", [{"thread_id": "other_thread"}, {"assistant_id": "other"}]
)
def test_binding_rejects_mismatched_message_context(database, values):
    db = database
    add_artifact(db)
    with pytest.raises(ValueError, match="does not match"):
        bind_pending_generated_artifacts(db, reply(**values))
    assert db.get(Message, "message_a") is None


def test_projection_deduplicates_files_but_preserves_actions(database):
    db = database
    message = reply()
    db.add(message)
    db.flush()
    add_artifact(db, message_id=message.id)
    add_artifact(db, action_id="action_b", message_id=message.id)
    db.commit()
    assert len(project(db, message)[message.id]) == 1
    assert db.query(GeneratedArtifact).count() == 2


def test_public_history_merges_metadata_without_mutating_persisted_json(
    database, monkeypatch
):
    db = database
    message = reply(attachments=[{"type": "image", "file_id": "existing"}])
    db.add(message)
    db.flush()
    add_artifact(db, message_id=message.id)
    db.commit()
    # Use a new real Session per request, as production does.
    engine = db.get_bind()
    monkeypatch.setattr(message_service, "SessionLocal", lambda: Session(engine))
    service = message_service.MessageService()
    read = service.retrieve_message(message.id, "owner")
    listed = service.list_messages("thread", "owner").data[0]
    assert read.attachments == listed.attachments
    assert [item["file_id"] for item in read.attachments] == ["existing", "file_a"]
    assert all("url" not in item for item in read.attachments)
    assert db.get(Message, message.id).attachments == [
        {"type": "image", "file_id": "existing"}
    ]
    assert service.get_raw_messages_internal("thread") == [
        {"role": "assistant", "content": message.content}
    ]


def test_public_binding_flag_is_not_available_to_customer():
    service = message_service.MessageService()
    with pytest.raises(ValueError, match="internal assistant"):
        service.save_assistant_message_chunk(
            "thread",
            "reply",
            "assistant",
            "assistant",
            "assistant",
            True,
            run_id="run_a",
            user_id="owner",
            bind_generated_artifacts=True,
        )
