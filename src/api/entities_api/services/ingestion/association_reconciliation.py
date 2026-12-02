"""Detach and reclaim managed associations without deleting source documents.

Retain locators across uncertain remote operations. A sweep is not a worker
shutdown certificate. Only the current processing or published generation is
protected from reclamation. All operations share the canonical tenant lock.
"""

from sqlalchemy import select

from src.api.entities_api.db.database import SessionLocal
from src.api.entities_api.models.models import VectorStore, VectorStoreFile
from src.api.entities_api.services.erasure_state import require_mutable_user
from src.api.entities_api.services.ingestion.lifecycle import (
    IngestionConflict,
    Status,
    StoreStatus,
    _locked,
    _now,
)
from src.api.entities_api.services.ingestion.source_deletion import (
    mark_association_deleted,
)
from src.api.entities_api.services.ingestion.source_reconciliation import (
    missing_source_filter,
)


def lock_active_store(db, owner_id, store_id):
    require_mutable_user(db, owner_id)
    store = _locked(db, VectorStore, store_id)
    if (
        store is None
        or store.user_id != owner_id
        or store.status != StoreStatus.active
        or store.deleted_at is not None
    ):
        raise IngestionConflict("Vector store unavailable.")
    return store


def detach_association(db, owner_id, store_id, association_id, *, clock=_now):
    """Caller commits; do not delete the source or the durable association row."""
    store = lock_active_store(db, owner_id, store_id)
    row = _locked(db, VectorStoreFile, association_id)
    if row is None or row.vector_store_id != store.id or row.source_file_id is None:
        return False
    mark_association_deleted(store, row, clock())
    return True


def reclaim_filter(row):
    """Use the same exact managed identity as missing-source cleanup."""
    from qdrant_client import models

    predicate = missing_source_filter(row.id, row.source_file_id)
    if row.status in (Status.processing, Status.completed):
        if not row.ingestion_generation:
            raise IngestionConflict("Current generation is missing.")
        predicate.must_not = [
            models.FieldCondition(
                key="ingestion_generation",
                match=models.MatchValue(value=row.ingestion_generation),
            )
        ]
    elif row.status not in (Status.queued, Status.failed, Status.deleted):
        raise IngestionConflict("Unknown managed association state.")
    return predicate


class AssociationReconciler:
    def __init__(self, client, session_factory=SessionLocal):
        self.client = client
        self.sessions = session_factory

    def candidates(self, *, after_id="", limit=100):
        """Bounded scan, including tombstones to catch late remote writes."""
        if not 1 <= limit <= 1000:
            raise ValueError("Invalid reconciliation limit.")
        with self.sessions() as db:
            return list(
                db.execute(
                    select(VectorStore.user_id, VectorStore.id, VectorStoreFile.id)
                    .join(
                        VectorStoreFile,
                        VectorStoreFile.vector_store_id == VectorStore.id,
                    )
                    .where(
                        VectorStoreFile.id > after_id,
                        VectorStoreFile.source_file_id.is_not(None),
                        VectorStore.deleted_at.is_(None),
                        VectorStore.status == StoreStatus.active,
                    )
                    .order_by(VectorStoreFile.id)
                    .limit(limit)
                ).tuples()
            )

    def reclaim(self, owner_id, store_id, association_id):
        from qdrant_client import models

        with self.sessions.begin() as db:
            store = lock_active_store(db, owner_id, store_id)
            row = _locked(db, VectorStoreFile, association_id)
            if (
                row is None
                or row.vector_store_id != store.id
                or row.source_file_id is None
            ):
                return False
            predicate = reclaim_filter(row)
            if not self.client.collection_exists(store.collection_name):
                # Absence of a live collection is not successful cleanup of a
                # published document. Do not mutate the SQL publication state.
                if row.status != Status.deleted:
                    raise RuntimeError("Managed vector collection unavailable.")
                return True
            # Never send a broad deletion predicate. An uncertain remote
            # operation could be applied after reattachment and match a new
            # generation. Delete only the observed immutable point IDs.
            points, _ = self.client.scroll(
                collection_name=store.collection_name,
                scroll_filter=predicate,
                limit=256,
                with_payload=False,
                with_vectors=False,
            )
            if points:
                result = self.client.delete(
                    collection_name=store.collection_name,
                    points_selector=models.PointIdsList(
                        points=[point.id for point in points]
                    ),
                    wait=True,
                )
                if result.status != models.UpdateStatus.COMPLETED:
                    raise RuntimeError("Abandoned vector cleanup was not confirmed.")
            # False means work remains; keep the locator and revisit on a
            # later bounded sweep. Never discard the row after zero count.
            return (
                self.client.count(
                    collection_name=store.collection_name,
                    count_filter=predicate,
                    exact=True,
                ).count
                == 0
            )
