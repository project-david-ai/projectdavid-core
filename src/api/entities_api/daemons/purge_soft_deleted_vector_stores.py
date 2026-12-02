# src/api/entities_api/daemons/purge_soft_deleted_vector_stores.py
#!/usr/bin/env python3
"""
purge_soft_deleted_vector_stores.py
────────────────────────────────────
Hard-purges VectorStore records that have been soft-deleted (deleted_at IS NOT NULL)
and whose grace period has elapsed, or whose permanent deletion intent was
already committed.

Soft-delete stamps deleted_at and sets status=deleted but intentionally preserves
the Qdrant collection so that a restore is possible within the grace window.  This
daemon performs the final irreversible destruction once that window closes.

Deletion order:
  a. Lock and revalidate the store; commit permanent deletion intent
  b. Reacquire the tenant/store lock and confirm Qdrant collection absence
  c. Hard-delete association and store rows in one transaction

Usage
  DRY_RUN=true python purge_soft_deleted_vector_stores.py --once
  python purge_soft_deleted_vector_stores.py --once
  python purge_soft_deleted_vector_stores.py          # daemon

Environment variables:
  QDRANT_URL               — Internal Qdrant URL (default: http://qdrant:6333)
  CHECK_INTERVAL_SECONDS   — daemon polling interval seconds  (default: 300)
  SOFT_DELETE_GRACE_HOURS  — hours after deleted_at before purge (default: 48)
  DRY_RUN                  — "true" to log without deleting   (default: false)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

from dotenv import load_dotenv

load_dotenv()
from sqlalchemy import or_, select

from src.api.entities_api.db.database import SessionLocal, wait_for_databases
from src.api.entities_api.models.models import VectorStore
from src.api.entities_api.services.ingestion.lifecycle import StoreStatus
from src.api.entities_api.services.ingestion.store_deletion import (
    PURGE_INTENT,
    begin_store_deletion,
    finish_store_deletion,
)

# ─── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("soft-delete-vs-purge")

# ─── Config ───────────────────────────────────────────────────────────────────

QDRANT_URL: str = os.getenv("QDRANT_URL", "http://qdrant:6333").rstrip("/")
CHECK_INTERVAL: int = int(os.getenv("CHECK_INTERVAL_SECONDS", "300"))
GRACE_HOURS: int = int(os.getenv("SOFT_DELETE_GRACE_HOURS", "48"))
DRY_RUN: bool = os.getenv("DRY_RUN", "false").lower() == "true"

# ─── Qdrant helper ────────────────────────────────────────────────────────────


def delete_qdrant_collection(collection_name: str) -> bool:
    """
    Destroy a Qdrant collection.  Returns True on success or if already absent.
    Uses the REST API directly to avoid pulling in the full VectorStoreManager
    dependency chain into a lightweight CLI script.
    """
    import httpx

    url = f"{QDRANT_URL}/collections/{collection_name}"
    if DRY_RUN:
        log.info("[DRY_RUN] Would DELETE Qdrant collection: %s", collection_name)
        return True
    try:
        resp = httpx.delete(url, timeout=10.0)
        if resp.status_code == 404 or (
            resp.status_code == 200 and resp.json().get("result") is True
        ):
            # Confirm absence, rather than treating an HTTP acknowledgement as proof.
            check = httpx.get(url, timeout=10.0)
            if check.status_code == 404:
                log.debug("Qdrant collection removed (or absent): %s", collection_name)
                return True
            log.error("Qdrant collection absence not confirmed: %s", collection_name)
            return False
        log.error(
            "Unexpected Qdrant response deleting %s: %d %s",
            collection_name,
            resp.status_code,
            resp.text,
        )
        return False
    except Exception as exc:
        log.error("Failed to delete Qdrant collection %s: %s", collection_name, exc)
        return False


# ─── Core logic ───────────────────────────────────────────────────────────────


def purge_soft_deleted(session) -> tuple[int, int]:
    """
    Find expired soft deletions and committed permanent deletion intents.
    Revalidate under lock before recording irreversible intent and cleaning up.

    Returns (stores_attempted, stores_deleted).
    """
    grace_cutoff = int(time.time() - GRACE_HOURS * 3600)

    rows = session.execute(
        select(VectorStore.user_id, VectorStore.id, VectorStore.collection_name).where(
            VectorStore.status == StoreStatus.deleted,
            VectorStore.deleted_at.is_not(None),
            or_(
                VectorStore.deleted_at < grace_cutoff,
                VectorStore.config[PURGE_INTENT].as_boolean().is_(True),
            ),
        )
    ).all()
    # Discovery is only a snapshot; every candidate is revalidated under lock.
    session.rollback()
    attempted = deleted = 0
    for owner_id, store_id, collection_name in rows:
        try:
            started = begin_store_deletion(
                session,
                owner_id,
                store_id,
                collection_name,
                permanent=True,
                cutoff=grace_cutoff,
                dry_run=DRY_RUN,
            )
            if not started:
                session.rollback()
                continue
            attempted += 1
            if DRY_RUN:
                session.rollback()
                log.info("[DRY_RUN] Would purge vector store %s", store_id)
                deleted += 1
                continue
            session.commit()
            if finish_store_deletion(
                session,
                owner_id,
                store_id,
                collection_name,
                remove_collection=delete_qdrant_collection,
            ):
                session.commit()
                deleted += 1
            else:
                session.rollback()
        except Exception as exc:
            session.rollback()
            log.warning(
                "Collection cleanup incomplete | store_id=%s | %s", store_id, exc
            )

    return attempted, deleted


# ─── Entry points ─────────────────────────────────────────────────────────────


def run_once() -> None:
    log.info(
        "=== One-shot VS purge | grace=%dh | qdrant=%s | DRY_RUN=%s ===",
        GRACE_HOURS,
        QDRANT_URL,
        DRY_RUN,
    )
    db = SessionLocal()
    try:
        attempted, deleted = purge_soft_deleted(db)
    finally:
        db.close()
    log.info("Done. %d/%d vector stores hard-purged.", deleted, attempted)


def run_daemon() -> None:
    log.info(
        "=== VS soft-delete purge daemon | interval=%ds | grace=%dh | DRY_RUN=%s ===",
        CHECK_INTERVAL,
        GRACE_HOURS,
        DRY_RUN,
    )
    while True:
        try:
            db = SessionLocal()
            try:
                attempted, deleted = purge_soft_deleted(db)
            finally:
                db.close()
            log.info(
                "Cycle complete. %d/%d vector stores hard-purged.", deleted, attempted
            )
        except Exception as exc:
            log.error("Unexpected error during purge cycle: %s", exc, exc_info=True)
        log.info("Sleeping %ds until next cycle…", CHECK_INTERVAL)
        time.sleep(CHECK_INTERVAL)


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Soft-deleted vector store hard-purge utility"
    )
    parser.add_argument("--once", action="store_true", help="Single pass then exit")
    parser.add_argument(
        "--skip-wait", action="store_true", help="Skip DB readiness check"
    )
    args = parser.parse_args()

    if not args.skip_wait:
        wait_for_databases()

    if args.once:
        run_once()
    else:
        run_daemon()
