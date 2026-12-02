"""Source deletion under the same tenant lock used by ingestion and search.

The caller owns the transaction. Storage removal is fallible and cannot be
rolled back; preserve all SQL recovery locators until it is confirmed. Managed
association tombstones remain until a separate generation cleanup/drain phase.
"""

import os
from datetime import datetime, timezone
from pathlib import PurePosixPath

from sqlalchemy import select

from src.api.entities_api.models.models import (
    File,
    FileStorage,
    VectorStore,
    VectorStoreFile,
)
from src.api.entities_api.services.erasure_state import require_mutable_user

Status = VectorStoreFile.__table__.c.status.type.enum_class


class SourceDeletionError(RuntimeError):
    """Permanent removal cannot be confirmed; retain recovery locators."""


def mark_association_deleted(store, row, now):
    if row.status != Status.deleted:
        store.file_count = max(store.file_count - 1, 0)
        store.updated_at = now
    row.status = Status.deleted
    row.lease_expires_at = None
    row.next_attempt_at = None
    row.indexed_chunk_count = None
    row.error_message = None
    # Retain source_file_id, generation, store and association ID.


def delete_source(db, owner_id, file_id, *, eligible, remove_replicas, dry_run=False):
    """Remove an eligible owned source. No commit or rollback inside this helper.

    Returns False when absent or no longer eligible. Raises on any unconfirmed
    removal. Every caller must roll back on failure. The owner lock serializes
    admission, publication, batch writes and deletion for the entire tenant.
    """
    require_mutable_user(db, owner_id)
    associations = db.execute(
        select(VectorStore, VectorStoreFile)
        .join(VectorStoreFile, VectorStoreFile.vector_store_id == VectorStore.id)
        .where(
            VectorStore.user_id == owner_id, VectorStoreFile.source_file_id == file_id
        )
        .order_by(VectorStore.id, VectorStoreFile.id)
        .with_for_update()
        .execution_options(populate_existing=True)
    ).all()
    source = db.execute(
        select(File)
        .where(File.id == file_id, File.user_id == owner_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    ).scalar_one_or_none()
    if source is None:
        return False
    replicas = list(
        db.execute(
            select(FileStorage)
            .where(FileStorage.file_id == file_id)
            .order_by(FileStorage.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        ).scalars()
    )
    if not eligible(source, replicas):
        return False
    if not replicas or any(
        r.storage_system != "samba" or not r.storage_path for r in replicas
    ):
        raise SourceDeletionError(
            "Source storage locators are incomplete or unsupported."
        )
    paths = tuple(dict.fromkeys(r.storage_path for r in replicas))
    if dry_run:
        return True
    if remove_replicas(paths) is not True:
        raise SourceDeletionError("Physical source deletion was not confirmed.")
    now = int(datetime.now(timezone.utc).timestamp())
    for store, row in associations:
        mark_association_deleted(store, row, now)
    # File.storage_locations has delete-orphan and the SQL FK has ON DELETE CASCADE.
    db.delete(source)
    db.flush()
    return True


def soft_delete_source(db, owner_id, file_id):
    """Hide the source without deleting bytes or cancelling a restorable record."""
    require_mutable_user(db, owner_id)
    source = db.execute(
        select(File)
        .where(File.id == file_id, File.user_id == owner_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    ).scalar_one_or_none()
    if source is None or source.deleted_at is not None:
        return False
    source.deleted_at = int(datetime.now(timezone.utc).timestamp())
    return True


def samba_locator(path):
    """Reject ambiguous or wildcard SMB paths before any destructive operation."""
    if (
        not isinstance(path, str)
        or not path
        or any(c in path for c in ("\\", "*", "?", "\x00", ":", "<", ">", '"'))
    ):
        raise SourceDeletionError("Invalid Samba storage locator.")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise SourceDeletionError("Invalid Samba storage locator.")
    remote = PurePosixPath(path)
    return (
        "" if remote.parent == PurePosixPath(".") else str(remote.parent),
        remote.name,
    )


def remove_samba_replicas(paths, *, client_factory=None):
    """Confirm exact file absence via the existing Samba client's directory listing.

    Listing errors are not absence. Repeated deletes are safe when a previous
    attempt removed a file but could not commit SQL. Validate every path first.
    """
    locators = [(path, *samba_locator(path)) for path in paths]
    if client_factory is None:
        from projectdavid_services.utilities.samba_client import SambaClient

        def client_factory():
            return SambaClient(
                os.getenv("SMBCLIENT_SERVER"),
                os.getenv("SMBCLIENT_SHARE"),
                os.getenv("SMBCLIENT_USERNAME"),
                os.getenv("SMBCLIENT_PASSWORD"),
            )

    client = client_factory()
    try:
        for path, parent, name in locators:
            if any(
                item.casefold() == name.casefold() for item in client.list_files(parent)
            ):
                client.delete_file(path)
            if any(
                item.casefold() == name.casefold() for item in client.list_files(parent)
            ):
                raise SourceDeletionError("Samba source deletion was not confirmed.")
        return True
    finally:
        if client.conn is not None:
            client.conn.close()
