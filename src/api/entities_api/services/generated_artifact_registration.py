"""Execution-scoped authorization and transactional artifact registration."""

import hashlib
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import BinaryIO

import jwt
from fastapi import HTTPException
from projectdavid_orm import Action, File, GeneratedArtifact, Run
from sqlalchemy import or_
from sqlalchemy.orm import Session

UPLOAD_AUDIENCE = "projectdavid:sandbox-artifact-upload"
UPLOAD_TOKEN_TTL_SECONDS = 3600


@dataclass(frozen=True)
class ArtifactExecution:
    owner_id: str
    run_id: str
    action_id: str


def _deny():
    raise HTTPException(403, "Sandbox artifact access denied.")


def _secret() -> str:
    secret = os.getenv("SANDBOX_AUTH_SECRET")
    if not secret:
        raise HTTPException(503, "Sandbox authentication unavailable.")
    return secret


def mint_artifact_upload_token(execution: ArtifactExecution) -> str:
    """Only the trusted admission endpoint may issue this capability."""
    now = int(time.time())
    return jwt.encode(
        {
            "sub": execution.owner_id,
            "run_id": execution.run_id,
            "action_id": execution.action_id,
            "aud": UPLOAD_AUDIENCE,
            "type": "sandbox_artifact_upload",
            "iat": now,
            "exp": now + UPLOAD_TOKEN_TTL_SECONDS,
        },
        _secret(),
        algorithm="HS256",
    )


def decode_artifact_upload_token(token: str) -> ArtifactExecution:
    secret = _secret()
    try:
        claims = jwt.decode(
            token,
            secret,
            algorithms=["HS256"],
            audience=UPLOAD_AUDIENCE,
            options={"require": ["sub", "run_id", "action_id", "aud", "iat", "exp"]},
        )
    except jwt.InvalidTokenError:
        _deny()
    if claims.get("type") != "sandbox_artifact_upload":
        _deny()
    ids = [claims.get(key) for key in ("sub", "run_id", "action_id")]
    if any(not isinstance(value, str) or not value or len(value) > 64 for value in ids):
        _deny()
    if (
        type(claims["exp"]) is not int
        or type(claims["iat"]) is not int
        or not 0 < claims["exp"] - claims["iat"] <= UPLOAD_TOKEN_TTL_SECONDS
    ):
        _deny()
    return ArtifactExecution(*ids)


def validate_artifact_execution(db: Session, execution: ArtifactExecution) -> None:
    """Lock run then action, keeping registration serialized until commit.

    Refresh cached ORM objects so authorization does not use stale status.
    A cancelled or terminal run/action cannot accept a new artifact.
    """
    run = (
        db.query(Run)
        .filter(Run.id == execution.run_id)
        .populate_existing()
        .with_for_update()
        .one_or_none()
    )
    if (
        run is None
        or run.user_id != execution.owner_id
        or run.cancelled_at is not None
        or str(getattr(run.status, "value", run.status))
        not in {"in_progress", "action_required"}
    ):
        _deny()
    action = (
        db.query(Action)
        .filter(Action.id == execution.action_id)
        .populate_existing()
        .with_for_update()
        .one_or_none()
    )
    if (
        action is None
        or action.run_id != run.id
        or action.tool_name != "code_interpreter"
        or action.status not in {"pending", "in_progress"}
    ):
        _deny()


def _digest(stream: BinaryIO) -> bytes:
    stream.seek(0)
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    stream.seek(0)
    return digest.digest()


def register_execution_artifact(
    db: Session, service, execution: ArtifactExecution, upload
) -> File:
    """Create file and provenance together, or replay an identical upload.

    The trusted sandbox emits one final file per filename for each action.
    Replaying that filename with different bytes is a conflict, not a new file.
    Run/action locks serialize retries; no client-selected file ID is accepted.
    """
    try:
        validate_artifact_execution(db, execution)
        existing = (
            db.query(File)
            .join(GeneratedArtifact, GeneratedArtifact.file_id == File.id)
            .filter(
                GeneratedArtifact.action_id == execution.action_id,
                File.filename == upload.filename,
            )
            .with_for_update()
            .one_or_none()
        )
        if existing is not None:
            if (
                existing.user_id != execution.owner_id
                or existing.deleted_at is not None
                or existing.filename != upload.filename
            ):
                _deny()
            service.validate_file_type(upload.filename, upload.content_type)
            with service.get_file_as_object(
                existing.id, user_id=execution.owner_id
            ) as stored:
                if _digest(stored) != _digest(upload.file):
                    raise HTTPException(409, "Artifact filename already registered.")
            db.commit()
            return existing

        def stage(session: Session, file_record: File) -> None:
            if session is not db or file_record.user_id != execution.owner_id:
                _deny()
            session.add(
                GeneratedArtifact(action_id=execution.action_id, file_id=file_record.id)
            )

        return service.upload_file(
            file=upload,
            request=SimpleNamespace(purpose="assistants", user_id=execution.owner_id),
            before_commit=stage,
        )
    except Exception:
        db.rollback()
        raise
    finally:
        # FileService also closes its input; close is idempotent.
        upload.file.close()


def read_registered_execution_artifact(
    db: Session, *, run_id: str, action_id: str, file_id: str
) -> File:
    """Only a committed, owned artifact of this exact action may be delivered."""
    file_record = (
        db.query(File)
        .join(GeneratedArtifact, GeneratedArtifact.file_id == File.id)
        .join(Action, Action.id == GeneratedArtifact.action_id)
        .join(Run, Run.id == Action.run_id)
        .filter(
            File.id == file_id,
            Action.id == action_id,
            Action.tool_name == "code_interpreter",
            Run.id == run_id,
            Run.user_id == File.user_id,
            Run.cancelled_at.is_(None),
            File.deleted_at.is_(None),
            or_(
                File.expires_at.is_(None),
                File.expires_at > datetime.now(timezone.utc).replace(tzinfo=None),
            ),
        )
        .one_or_none()
    )
    if file_record is None:
        _deny()
    return file_record
