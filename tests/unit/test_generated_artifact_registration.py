import io
import time
from types import SimpleNamespace
from unittest.mock import Mock

import jwt
import pytest
from fastapi import HTTPException
from projectdavid_orm import (
    Action,
    Base,
    File,
    FileStorage,
    GeneratedArtifact,
    Message,
    Run,
    User,
)
from projectdavid_services import FileService
from sqlalchemy import event
from sqlalchemy.engine.create import create_engine
from sqlalchemy.orm import Session

from src.api.entities_api.services.generated_artifact_registration import (
    UPLOAD_AUDIENCE,
    ArtifactExecution,
    decode_artifact_upload_token,
    mint_artifact_upload_token,
    register_execution_artifact,
)

EXECUTION = ArtifactExecution("user_test", "run_test", "action_test")


@pytest.fixture(autouse=True)
def secret(monkeypatch):
    monkeypatch.setenv("SANDBOX_AUTH_SECRET", "test-only-key-32-bytes-long-12345")


@pytest.fixture
def context():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(
        engine,
        tables=[
            User.__table__,
            Run.__table__,
            Action.__table__,
            File.__table__,
            FileStorage.__table__,
            Message.__table__,
            GeneratedArtifact.__table__,
        ],
    )
    try:
        with Session(engine) as db:
            db.execute(User.__table__.insert(), {"id": EXECUTION.owner_id})
            db.execute(
                Run.__table__.insert(),
                {
                    "id": EXECUTION.run_id,
                    "user_id": EXECUTION.owner_id,
                    "assistant_id": "asst_test",
                    "thread_id": "thread_test",
                    "object": "thread.run",
                    "status": "in_progress",
                },
            )
            db.execute(
                Action.__table__.insert(),
                {
                    "id": EXECUTION.action_id,
                    "run_id": EXECUTION.run_id,
                    "tool_name": "code_interpreter",
                    "status": "pending",
                },
            )
            db.commit()
            service = FileService.__new__(FileService)
            service.db = db
            service.identifier_service = Mock()
            service.identifier_service.generate_file_id.return_value = "file_test"
            service.samba_client = Mock()
            service.samba_client.download_file_to_bytes.return_value = b"x\n1\n"
            yield db, service
    finally:
        engine.dispose()


def upload(data=b"x\n1\n"):
    return SimpleNamespace(
        filename="sales.csv", content_type="text/csv", file=io.BytesIO(data)
    )


def test_upload_capability_is_distinct_and_longer_lived():
    token = mint_artifact_upload_token(EXECUTION)
    assert decode_artifact_upload_token(token) == EXECUTION
    claims = jwt.decode(token, options={"verify_signature": False})
    assert claims["aud"] == UPLOAD_AUDIENCE
    assert claims["exp"] - claims["iat"] > 60


@pytest.mark.parametrize("change", ["aud", "type", "expired", "signature"])
def test_invalid_capability_rejected(change):
    token = mint_artifact_upload_token(EXECUTION)
    claims = jwt.decode(token, options={"verify_signature": False})
    key = "test-only-key-32-bytes-long-12345"
    if change == "expired":
        claims["iat"] = int(time.time()) - 3600
        claims["exp"] = int(time.time()) - 1
    elif change == "signature":
        key = "different-test-key-32-bytes-long"
    else:
        claims[change] = "incorrect"
    with pytest.raises(HTTPException) as exc:
        decode_artifact_upload_token(jwt.encode(claims, key, algorithm="HS256"))
    assert exc.value.status_code == 403


def test_file_and_provenance_commit_together(context):
    db, service = context
    created = register_execution_artifact(db, service, EXECUTION, upload())
    association = db.query(GeneratedArtifact).one()
    assert association.action_id == EXECUTION.action_id
    assert association.file_id == created.id
    assert association.message_id is None
    assert created.user_id == EXECUTION.owner_id
    assert db.query(FileStorage).count() == 1


def test_identical_retry_reuses_file(context):
    db, service = context
    first = register_execution_artifact(db, service, EXECUTION, upload())
    second = register_execution_artifact(db, service, EXECUTION, upload())
    assert first.id == second.id
    assert db.query(GeneratedArtifact).count() == 1
    service.samba_client.upload_file.assert_called_once()


def test_changed_retry_is_conflict(context):
    db, service = context
    register_execution_artifact(db, service, EXECUTION, upload())
    with pytest.raises(HTTPException) as exc:
        register_execution_artifact(db, service, EXECUTION, upload(b"x\n2\n"))
    assert exc.value.status_code == 409
    assert db.query(GeneratedArtifact).count() == 1
    service.samba_client.upload_file.assert_called_once()


@pytest.mark.parametrize(
    "case", ["owner", "run", "action", "tool", "cancel", "terminal"]
)
def test_wrong_or_inactive_execution_rejected(context, case):
    db, service = context
    execution = EXECUTION
    if case == "owner":
        execution = ArtifactExecution("other", EXECUTION.run_id, EXECUTION.action_id)
    elif case == "run":
        execution = ArtifactExecution(
            EXECUTION.owner_id, "missing", EXECUTION.action_id
        )
    elif case == "action":
        execution = ArtifactExecution(EXECUTION.owner_id, EXECUTION.run_id, "missing")
    elif case == "tool":
        db.get(Action, EXECUTION.action_id).tool_name = "computer"
    elif case == "cancel":
        db.get(Run, EXECUTION.run_id).cancelled_at = 1
    else:
        db.get(Action, EXECUTION.action_id).status = "completed"
    db.commit()
    with pytest.raises(HTTPException) as exc:
        register_execution_artifact(db, service, execution, upload())
    assert exc.value.status_code == 403
    assert db.query(File).count() == 0
    service.samba_client.upload_file.assert_not_called()


def test_storage_failure_rolls_back_provenance(context):
    db, service = context
    service.samba_client.upload_file.side_effect = OSError("storage unavailable")
    with pytest.raises(HTTPException) as exc:
        register_execution_artifact(db, service, EXECUTION, upload())
    assert exc.value.status_code == 500
    assert db.query(File).count() == 0
    assert db.query(FileStorage).count() == 0
    assert db.query(GeneratedArtifact).count() == 0
