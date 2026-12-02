"""Whole-store deletion: commit the irreversible intent before remote cleanup.

Collection names are physical identities, never reused for a new store. A
failed purge is retried against the same hidden SQL locator. A worker cannot
create a collection, and the canonical tenant lock fences its batch writes.
This is not a certificate that detached execution has drained.
"""

from uuid import uuid4

from sqlalchemy import delete

from src.api.entities_api.models.models import VectorStore, VectorStoreFile
from src.api.entities_api.services.erasure_state import require_mutable_user
from src.api.entities_api.services.ingestion.lifecycle import (
    IngestionConflict,
    StoreStatus,
    _locked,
    _now,
)

PURGE_INTENT = "_pd_permanent_delete"


class StoreDeletionError(RuntimeError):
    """The collection removal could not be confirmed."""


def new_collection_name():
    return f"pdvs_{uuid4().hex}"


def validate_store_config(config):
    if config is not None and PURGE_INTENT in config:
        raise ValueError("Reserved vector store configuration key.")


def purge_started(store):
    return (store.config or {}).get(PURGE_INTENT) is True


def begin_store_deletion(
    db,
    owner_id,
    store_id,
    collection_name,
    *,
    permanent,
    cutoff=None,
    clock=_now,
    dry_run=False,
):
    """Caller commits before remote deletion. Recheck identity and grace under lock.

    cutoff is supplied by the daemon, never by explicit user deletion. A prior
    permanent intent is eligible immediately, including after remote failure.
    """
    require_mutable_user(db, owner_id)
    store = _locked(db, VectorStore, store_id)
    if (
        store is None
        or store.user_id != owner_id
        or store.collection_name != collection_name
    ):
        return False
    if cutoff is not None and (
        store.status != StoreStatus.deleted
        or store.deleted_at is None
        or (store.deleted_at >= cutoff and not purge_started(store))
    ):
        return False
    if dry_run:
        return True
    now = clock()
    if store.deleted_at is None:
        store.deleted_at = now
    store.status = StoreStatus.deleted
    store.updated_at = now
    if permanent:
        store.config = {**(store.config or {}), PURGE_INTENT: True}
    return True


def finish_store_deletion(
    db, owner_id, store_id, collection_name, *, remove_collection
):
    """Only a committed permanent intent is eligible for destructive cleanup.

    The caller must have committed begin_store_deletion in a previous
    transaction. Do not remove SQL locators until physical absence is confirmed.
    """
    require_mutable_user(db, owner_id)
    store = _locked(db, VectorStore, store_id)
    if (
        store is None
        or store.user_id != owner_id
        or store.collection_name != collection_name
    ):
        return False
    if (
        store.status != StoreStatus.deleted
        or store.deleted_at is None
        or not purge_started(store)
    ):
        raise IngestionConflict("Permanent deletion intent missing.")
    if remove_collection(collection_name) is not True:
        raise StoreDeletionError("Collection deletion was not confirmed.")
    db.execute(
        delete(VectorStoreFile).where(VectorStoreFile.vector_store_id == store_id)
    )
    db.delete(store)
    db.flush()
    return True
