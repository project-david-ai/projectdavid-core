import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import jwt
import pytest
from fastapi import HTTPException
from projectdavid_orm import Action, Base, File, GeneratedArtifact, Message, Run, User
from sqlalchemy.engine.create import create_engine
from sqlalchemy.orm import Session


@pytest.fixture
def transport(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "src" / "api")
    )
    from sandbox.services import core_artifacts

    return core_artifacts


@pytest.mark.parametrize("scoped", [False, True])
def test_transport_selects_endpoint_without_client_owner_in_scoped_upload(
    transport, monkeypatch, tmp_path, scoped
):
    response = SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: {"id": "file_1"}
    )
    post = AsyncMock(return_value=response)
    connection = AsyncMock()
    connection.__aenter__.return_value = SimpleNamespace(post=post)
    monkeypatch.setattr(transport, "_connection", lambda: connection)
    artifact = tmp_path / "sales.csv"
    artifact.write_text("x\n1\n")
    kwargs = {"upload_token": "capability"} if scoped else {}
    result = asyncio.run(
        transport.upload_artifact("owner", artifact.name, str(artifact), **kwargs)
    )
    assert result == {"id": "file_1"}
    args, request = post.await_args
    assert args[0] == (
        "/v1/internal/sandbox/execution-artifacts"
        if scoped
        else "/v1/internal/sandbox/artifacts"
    )
    assert request["data"] == (
        {"upload_token": "capability"} if scoped else {"owner_id": "owner"}
    )


@pytest.mark.parametrize("capability", [None, "capability"])
def test_admission_context_preserves_legacy_owner(transport, monkeypatch, capability):
    result = {"owner_id": "owner"}
    if capability is not None:
        result["artifact_upload_token"] = capability
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: result)
    connection = AsyncMock()
    connection.__aenter__.return_value = SimpleNamespace(
        post=AsyncMock(return_value=response)
    )
    monkeypatch.setattr(transport, "_connection", lambda: connection)
    admission = asyncio.run(transport.admit_session_context("ticket", mode="execute"))
    assert admission.owner_id == "owner"
    assert admission.artifact_upload_token == capability
    assert asyncio.run(transport.admit_session("ticket", mode="execute")) == "owner"


def test_scoped_upload_failure_never_falls_back(transport, monkeypatch, tmp_path):
    from sandbox.services import code_execution_service as module

    handler = module.StreamingCodeExecutionHandler.__new__(
        module.StreamingCodeExecutionHandler
    )
    handler.generated_files_dir = str(tmp_path)
    handler.last_executed_script_path = None
    handler.artifact_upload_token = "capability"
    handler.artifact_upload_failed = False
    handler.logging_utility = SimpleNamespace(warning=lambda *args: None)
    (tmp_path / "sales.csv").write_text("x\n1\n")
    upload = AsyncMock(side_effect=RuntimeError("upload rejected"))
    monkeypatch.setattr(module, "upload_artifact", upload)
    assert asyncio.run(handler._upload_generated_files("owner")) == []
    assert handler.artifact_upload_failed
    upload.assert_awaited_once_with(
        "owner", "sales.csv", str(tmp_path / "sales.csv"), upload_token="capability"
    )


def test_core_admission_ticket_binds_action(monkeypatch):
    from src.api.entities_api.orchestration.mixins.code_interpreter_mixin import (
        CodeInterpreterMixin,
    )

    secret = "test-only-secret-long-enough-for-hs256"
    monkeypatch.setenv("SANDBOX_AUTH_SECRET", secret)
    token = CodeInterpreterMixin()._generate_sandbox_token(
        "run_run_1", action_id="action_1"
    )
    claims = jwt.decode(token, secret, algorithms=["HS256"])
    assert claims["sub"] == "run_run_1"
    assert claims["action_id"] == "action_1"
    assert claims["exp"] - claims["iat"] == 60


@pytest.mark.parametrize("registered", [True, False])
def test_core_emits_only_verified_canonical_artifacts(monkeypatch, registered):
    from src.api.entities_api.orchestration.mixins import (
        code_interpreter_mixin as module,
    )

    async def tracked(func, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(module, "run_tracked_sync", tracked)
    monkeypatch.setenv("SANDBOX_AUTH_SECRET", "test-only-secret-long-enough-for-hs256")
    monkeypatch.setattr(
        module,
        "ToolValidator",
        lambda: SimpleNamespace(validate_args=lambda *args: None),
    )
    mixin = module.CodeInterpreterMixin()
    mixin._native_exec = SimpleNamespace(
        create_action=AsyncMock(return_value=SimpleNamespace(id="action_1")),
        submit_tool_output=AsyncMock(),
        update_action_status=AsyncMock(),
    )
    manifest = {
        "type": "status",
        "content": "complete",
        "uploaded_files": [
            {
                "id": "file_1",
                "filename": "fake.csv",
                "url": "https://invalid.test/secret",
            }
        ]
        * 2,
    }
    mixin.code_execution_client = SimpleNamespace(
        stream_output=lambda *args, **kwargs: iter([json.dumps(manifest)])
    )
    canonical = {
        "type": "code_interpreter_file",
        "file_id": "file_1",
        "filename": "real.csv",
        "url": "https://example.test/signed",
        "mime_type": "text/csv",
        "base64": None,
    }
    calls = []

    def resolve(run, action, file_id):
        calls.append((run, action, file_id))
        if not registered:
            raise RuntimeError("unregistered")
        return canonical

    monkeypatch.setattr(mixin, "_resolve_registered_artifact", resolve)

    async def exercise():
        return [
            json.loads(event)
            async for event in mixin.handle_code_interpreter_action(
                "thread_1", "run_1", "asst_1", {"code": "print(1)"}
            )
        ]

    events = asyncio.run(exercise())
    files = [
        event["chunk"]
        for event in events
        if event.get("chunk", {}).get("type") == "code_interpreter_file"
    ]
    assert files == ([canonical] if registered else [])
    assert calls == [("run_1", "action_1", "file_1")]
    assert mixin._native_exec.submit_tool_output.await_args.kwargs["is_error"] is (
        not registered
    )


@pytest.mark.parametrize(
    "variant",
    [
        "valid",
        "unregistered",
        "wrong_run",
        "wrong_action",
        "wrong_owner",
        "deleted",
        "expired",
        "cancelled",
    ],
)
def test_delivery_lookup_requires_exact_committed_provenance(variant):
    from src.api.entities_api.services.generated_artifact_registration import (
        read_registered_execution_artifact,
    )

    engine = create_engine("sqlite:///:memory:")
    try:
        Base.metadata.create_all(
            engine,
            tables=[
                User.__table__,
                Run.__table__,
                Action.__table__,
                File.__table__,
                Message.__table__,
                GeneratedArtifact.__table__,
            ],
        )
        with Session(engine) as db:
            db.execute(User.__table__.insert(), [{"id": "owner"}, {"id": "other"}])
            db.execute(
                Run.__table__.insert(),
                {
                    "id": "run_1",
                    "user_id": "owner",
                    "assistant_id": "asst_1",
                    "thread_id": "thread_1",
                    "object": "thread.run",
                    "status": "in_progress",
                    "cancelled_at": 1 if variant == "cancelled" else None,
                },
            )
            db.execute(
                Action.__table__.insert(),
                {
                    "id": "action_1",
                    "run_id": "run_1",
                    "tool_name": "code_interpreter",
                    "status": "pending",
                },
            )
            db.execute(
                File.__table__.insert(),
                {
                    "id": "file_1",
                    "object": "file",
                    "bytes": 1,
                    "created_at": datetime.now(),
                    "filename": "real.csv",
                    "purpose": "assistants",
                    "mime_type": "text/csv",
                    "user_id": "other" if variant == "wrong_owner" else "owner",
                    "deleted_at": 1 if variant == "deleted" else None,
                    "expires_at": (
                        datetime.now() - timedelta(days=1)
                        if variant == "expired"
                        else None
                    ),
                },
            )
            if variant != "unregistered":
                db.execute(
                    GeneratedArtifact.__table__.insert(),
                    {"action_id": "action_1", "file_id": "file_1"},
                )
            db.commit()
        with Session(engine) as db:
            kwargs = {
                "run_id": "other" if variant == "wrong_run" else "run_1",
                "action_id": "other" if variant == "wrong_action" else "action_1",
                "file_id": "file_1",
            }
            if variant == "valid":
                assert (
                    read_registered_execution_artifact(db, **kwargs).filename
                    == "real.csv"
                )
            else:
                with pytest.raises(HTTPException) as exc:
                    read_registered_execution_artifact(db, **kwargs)
                assert exc.value.status_code == 403
    finally:
        engine.dispose()


@pytest.mark.parametrize("mode,capability", [("execute", ""), ("computer", "cap")])
def test_invalid_admission_capability_rejected(
    transport, monkeypatch, mode, capability
):
    response = SimpleNamespace(
        raise_for_status=lambda: None,
        json=lambda: {"owner_id": "owner", "artifact_upload_token": capability},
    )
    connection = AsyncMock()
    connection.__aenter__.return_value = SimpleNamespace(
        post=AsyncMock(return_value=response)
    )
    monkeypatch.setattr(transport, "_connection", lambda: connection)
    with pytest.raises(RuntimeError, match="Invalid execution artifact capability"):
        asyncio.run(transport.admit_session_context("ticket", mode=mode))


def test_subprocess_environment_and_partial_registration(
    transport, monkeypatch, tmp_path
):
    from sandbox.services import code_execution_service as module

    monkeypatch.setenv("ADMIN_API_KEY", "never-in-child")
    monkeypatch.setenv("SANDBOX_AUTH_SECRET", "never-in-child")
    monkeypatch.setenv("DISABLE_FIREJAIL", "true")
    monkeypatch.chdir(tmp_path)
    handler = module.StreamingCodeExecutionHandler(
        "owner", framed_stdout=True, artifact_upload_token="capability"
    )
    proc = SimpleNamespace(
        stdout=SimpleNamespace(readline=AsyncMock(return_value=b"")),
        wait=AsyncMock(return_value=0),
    )
    create = AsyncMock(return_value=proc)
    monkeypatch.setattr(module.asyncio, "create_subprocess_exec", create)
    (Path(handler.generated_files_dir) / "success.csv").write_text("x\n1\n")
    (Path(handler.generated_files_dir) / "failure.csv").write_text("x\n2\n")

    async def upload(owner, filename, path, *, upload_token):
        assert owner == "owner"
        assert upload_token == "capability"
        if filename == "failure.csv":
            raise RuntimeError("registration failed")
        return {"id": "file_1", "filename": filename}

    monkeypatch.setattr(module, "upload_artifact", upload)
    socket = SimpleNamespace(send_json=AsyncMock(), close=AsyncMock())
    asyncio.run(handler.execute_code_streaming(socket, "print(1)", "owner"))
    child_env = create.await_args.kwargs["env"]
    assert "ADMIN_API_KEY" not in child_env
    assert "SANDBOX_AUTH_SECRET" not in child_env
    assert "capability" not in child_env.values()
    frames = [call.args[0] for call in socket.send_json.await_args_list]
    assert frames[-2] == {
        "error": "One or more generated artifacts could not be registered."
    }
    assert frames[-1]["uploaded_files"] == [{"id": "file_1", "filename": "success.csv"}]
