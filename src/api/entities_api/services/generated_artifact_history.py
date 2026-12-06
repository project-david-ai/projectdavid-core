"""Bind generated files to assistant replies; project them on public reads only."""

import json
import time
from datetime import datetime, timezone

from projectdavid_common import UtilsInterface
from projectdavid_orm import Action, File, GeneratedArtifact, Message, Run, Thread
from sqlalchemy import or_
from sqlalchemy.orm import Session

RECOVERY_METADATA_KEY = "generated_artifact_recovery"


def is_artifact_recovery_message(message: Message) -> bool:
    """History-only carrier, never an assistant utterance for model context."""
    metadata = getattr(message, "meta_data", None)
    return bool(
        getattr(message, "run_id", None)
        and message.role == "assistant"
        and isinstance(metadata, dict)
        and metadata.get(RECOVERY_METADATA_KEY) is True
    )


def recover_terminal_generated_artifacts(db: Session, run: Run) -> None:
    """Stage a history-only carrier for still-unbound, available artifacts.

    Caller holds the Run row lock and owns the terminal transition transaction.
    Registration uses the same lock. Repeated transitions find no pending rows;
    a resumed execution epoch can produce a new carrier for its new artifacts.
    Do not mutate status, commit, cache, sign URLs, or reassign bound artifacts.
    """
    if (
        str(getattr(run.status, "value", run.status))
        not in {"completed", "failed", "cancelled", "expired"}
        or not run.user_id
    ):
        return

    # Current locking read: a transaction may already have a consistent-read
    # snapshot from before an upload committed while we waited for the Run lock.
    with db.no_autoflush:
        pending = (
            db.query(GeneratedArtifact)
            .join(Action, Action.id == GeneratedArtifact.action_id)
            .join(File, File.id == GeneratedArtifact.file_id)
            .filter(
                Action.run_id == run.id,
                Action.tool_name == "code_interpreter",
                File.user_id == run.user_id,
                File.deleted_at.is_(None),
                or_(
                    File.expires_at.is_(None),
                    File.expires_at > datetime.now(timezone.utc).replace(tzinfo=None),
                ),
                GeneratedArtifact.message_id.is_(None),
            )
            .populate_existing()
            .with_for_update()
            .all()
        )
        if not pending:
            return
        thread = db.get(Thread, run.thread_id)
        if thread is None or thread.owner_id != run.user_id:
            return

    now = int(time.time())
    message = Message(
        id=UtilsInterface.IdentifierService.generate_message_id(),
        assistant_id=run.assistant_id,
        sender_id=run.assistant_id,
        thread_id=run.thread_id,
        run_id=run.id,
        role="assistant",
        object="message",
        content="Generated files.",
        attachments=[],
        meta_data={RECOVERY_METADATA_KEY: True},
        created_at=now,
        completed_at=now,
    )
    db.add(message)
    db.flush()
    for artifact in pending:
        artifact.message_id = message.id


def is_conversational_reply(message: Message) -> bool:
    """The assistant role alone is not sufficient: tool envelopes use it too."""
    if message.role != "assistant" or not message.run_id:
        return False
    if getattr(message, "tool_calls", None) or getattr(message, "tool_call_id", None):
        return False
    content = message.content
    if not isinstance(content, str) or not content.strip() or "<fc>" in content:
        return False
    try:
        parsed = json.loads(content)
    except (TypeError, ValueError):
        return True
    if isinstance(parsed, list) and any(
        isinstance(item, dict) and ("function" in item or "tool_calls" in item)
        for item in parsed
    ):
        return False
    if isinstance(parsed, dict) and ("tool_calls" in parsed or "function" in parsed):
        return False
    return True


def bind_pending_generated_artifacts(db: Session, message: Message) -> None:
    """Stage a reply and its pending artifacts in one caller-owned transaction.

    Registration and binding acquire the Run lock first. Never steal an artifact
    already assigned to another reply. No file bytes or URLs are copied.
    """
    if not is_conversational_reply(message):
        db.add(message)
        return

    with db.no_autoflush:
        run = (
            db.query(Run)
            .filter(Run.id == message.run_id)
            .populate_existing()
            .with_for_update()
            .one_or_none()
        )
        thread = db.get(Thread, message.thread_id)
        if (
            run is None
            or thread is None
            or not run.user_id
            or run.user_id != thread.owner_id
            or run.thread_id != message.thread_id
            or run.assistant_id != message.assistant_id
        ):
            raise ValueError("Artifact binding does not match its Run and thread")
        pending = (
            db.query(GeneratedArtifact)
            .join(Action, Action.id == GeneratedArtifact.action_id)
            .join(File, File.id == GeneratedArtifact.file_id)
            .filter(
                Action.run_id == run.id,
                Action.tool_name == "code_interpreter",
                File.user_id == run.user_id,
                GeneratedArtifact.message_id.is_(None),
            )
            .populate_existing()
            .with_for_update()
            .all()
        )
    db.add(message)
    if pending:
        db.flush()
        for artifact in pending:
            artifact.message_id = message.id


def project_generated_attachments(
    db: Session, messages, *, thread_id: str, owner_id: str
) -> dict[str, list[dict]]:
    """Return current metadata from committed associations, not Message JSON.

    Historical reads deliberately do not require active execution status.
    The caller authorizes the thread, and the query independently enforces
    tenant, run, assistant, and thread provenance. No mutation or signing.
    """
    message_ids = [
        message.id for message in messages if is_conversational_reply(message)
    ]
    if not message_ids or not owner_id:
        return {}
    rows = (
        db.query(GeneratedArtifact.message_id, File)
        .join(File, File.id == GeneratedArtifact.file_id)
        .join(Action, Action.id == GeneratedArtifact.action_id)
        .join(Run, Run.id == Action.run_id)
        .join(Message, Message.id == GeneratedArtifact.message_id)
        .join(Thread, Thread.id == Message.thread_id)
        .filter(
            Message.id.in_(message_ids),
            Message.role == "assistant",
            Message.thread_id == thread_id,
            Thread.owner_id == owner_id,
            Run.thread_id == Message.thread_id,
            Run.id == Message.run_id,
            Run.assistant_id == Message.assistant_id,
            Run.user_id == owner_id,
            Action.tool_name == "code_interpreter",
            File.user_id == owner_id,
            File.deleted_at.is_(None),
            or_(
                File.expires_at.is_(None),
                File.expires_at > datetime.now(timezone.utc).replace(tzinfo=None),
            ),
        )
        .order_by(GeneratedArtifact.created_at, GeneratedArtifact.action_id, File.id)
        .all()
    )
    projected: dict[str, list[dict]] = {}
    seen: set[tuple[str, str]] = set()
    for message_id, file_record in rows:
        key = (message_id, file_record.id)
        if key in seen:
            continue
        seen.add(key)
        projected.setdefault(message_id, []).append(
            {
                "type": "file",
                "file_id": file_record.id,
                "filename": file_record.filename,
                "mime_type": file_record.mime_type or "application/octet-stream",
            }
        )
    return projected
