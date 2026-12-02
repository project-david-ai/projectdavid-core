"""Reconcile permanently missing sources without discarding recovery locators.

Discovery is advisory. Recheck under the tenant lock before every mutation.
A tombstone remains even after a confirmed zero-count sweep: a previous remote
write may have an uncertain outcome. This is not a worker-drain certificate.
"""

from sqlalchemy import select

from src.api.entities_api.db.database import SessionLocal
from src.api.entities_api.models.models import File, VectorStore, VectorStoreFile
from src.api.entities_api.services.erasure_state import require_mutable_user
from src.api.entities_api.services.ingestion.lifecycle import (
    Status,
    StoreStatus,
    _locked,
    _now,
)
from src.api.entities_api.services.ingestion.payload_contract import MANAGED_MARKER


def missing_source_filter(association_id, source_id):
    """Every generation of this managed association, never unmanaged points."""
    from qdrant_client import models

    return models.Filter(
        must=[
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in (
                (MANAGED_MARKER, True),
                ("file_id", association_id),
                ("source_file_id", source_id),
            )
        ]
    )


class SourceReconciler:
    def __init__(self, client, session_factory=SessionLocal, clock=_now):
        self.client = client
        self.sessions = session_factory
        self.clock = clock

    def candidates(self, *, after_id="", limit=100):
        """Include existing tombstones on later passes to catch late writes."""
        if not 1 <= limit <= 1000:
            raise ValueError("Invalid reconciliation limit.")
        with self.sessions() as db:
            return list(
                db.execute(
                    select(VectorStore.user_id, VectorStoreFile.id)
                    .join(
                        VectorStore, VectorStore.id == VectorStoreFile.vector_store_id
                    )
                    .outerjoin(File, File.id == VectorStoreFile.source_file_id)
                    .where(
                        VectorStoreFile.id > after_id,
                        VectorStoreFile.source_file_id.is_not(None),
                        File.id.is_(None),
                        VectorStore.deleted_at.is_(None),
                        VectorStore.status == StoreStatus.active,
                    )
                    .order_by(VectorStoreFile.id)
                    .limit(limit)
                ).tuples()
            )

    @staticmethod
    def _missing(db, owner_id, association_id):
        require_mutable_user(db, owner_id)
        locator = db.execute(
            select(VectorStoreFile.vector_store_id, VectorStoreFile.source_file_id)
            .join(VectorStore, VectorStore.id == VectorStoreFile.vector_store_id)
            .where(
                VectorStoreFile.id == association_id, VectorStore.user_id == owner_id
            )
        ).one_or_none()
        if locator is None or locator.source_file_id is None:
            return None
        store = _locked(db, VectorStore, locator.vector_store_id)
        if (
            store is None
            or store.user_id != owner_id
            or store.deleted_at is not None
            or store.status != StoreStatus.active
        ):
            return None
        # Do not reclaim a source which still exists, including soft-deleted
        # and expired sources. Physical source retention is a separate policy.
        if _locked(db, File, locator.source_file_id) is not None:
            return None
        row = _locked(db, VectorStoreFile, association_id)
        if (
            row is None
            or row.vector_store_id != store.id
            or row.source_file_id != locator.source_file_id
        ):
            return None
        return store, row

    def tombstone(self, owner_id, association_id):
        """Commit cancellation before attempting fallible external cleanup."""
        with self.sessions.begin() as db:
            resources = self._missing(db, owner_id, association_id)
            if resources is None:
                return False
            store, row = resources
            if row.status != Status.deleted:
                store.file_count = max(store.file_count - 1, 0)
                store.updated_at = self.clock()
            row.status = Status.deleted
            row.lease_expires_at = None
            row.next_attempt_at = None
            row.indexed_chunk_count = None
            row.error_message = None
            # Keep the association, source ID and generation for reconciliation.
            return True

    def reclaim(self, owner_id, association_id):
        """Sweep a committed tombstone; retain it even after confirmed absence."""
        from qdrant_client import models

        with self.sessions.begin() as db:
            resources = self._missing(db, owner_id, association_id)
            if resources is None:
                return False
            store, row = resources
            if row.status != Status.deleted:
                return False
            if not self.client.collection_exists(store.collection_name):
                return True
            predicate = missing_source_filter(row.id, row.source_file_id)
            if self.client.count(
                collection_name=store.collection_name,
                count_filter=predicate,
                exact=True,
            ).count:
                result = self.client.delete(
                    collection_name=store.collection_name,
                    points_selector=models.FilterSelector(filter=predicate),
                    wait=True,
                )
                if result.status != models.UpdateStatus.COMPLETED:
                    raise RuntimeError("Managed vector cleanup was not confirmed.")
            if (
                self.client.count(
                    collection_name=store.collection_name,
                    count_filter=predicate,
                    exact=True,
                ).count
                != 0
            ):
                raise RuntimeError("Managed vector cleanup is incomplete.")
            return True

    def reconcile(self, owner_id, association_id):
        if not self.tombstone(owner_id, association_id):
            return False
        return self.reclaim(owner_id, association_id)
