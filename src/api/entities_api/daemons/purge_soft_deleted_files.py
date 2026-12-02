# src/api/entities_api/daemons/purge_soft_deleted_files.py
#!/usr/bin/env python3
"""
purge_soft_deleted_files.py
───────────────────────────
Hard-purges File records that have been soft-deleted (deleted_at IS NOT NULL)
and whose grace period has elapsed.

Soft-delete stamps deleted_at but preserves the physical Samba bytes and the
DB row so that a restore is possible within the grace window.  This daemon
is what actually performs the final irreversible destruction once the window
has closed.

Deletion order (safest first):
  a. Remove the physical file from the Samba share
  b. Delete FileStorage row  (or let CASCADE handle it)
  c. Delete File row

Usage
  DRY_RUN=true python purge_soft_deleted_files.py --once
  python purge_soft_deleted_files.py --once
  python purge_soft_deleted_files.py          # daemon

Environment variables:
  SHARED_PATH              — host path mounted as Samba share root (default: ./shared_data)
  CHECK_INTERVAL_SECONDS   — daemon polling interval in seconds    (default: 300)
  SOFT_DELETE_GRACE_HOURS  — hours after deleted_at before purge   (default: 48)
  DRY_RUN                  — "true" to log without deleting        (default: false)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import text

load_dotenv()

from src.api.entities_api.db.database import SessionLocal, wait_for_databases
from src.api.entities_api.services.ingestion.source_deletion import delete_source

# ─── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("soft-delete-file-purge")

# ─── Config ───────────────────────────────────────────────────────────────────

SHARED_PATH: str = os.getenv("SHARED_PATH", "./shared_data")
CHECK_INTERVAL: int = int(os.getenv("CHECK_INTERVAL_SECONDS", "300"))
GRACE_HOURS: int = int(os.getenv("SOFT_DELETE_GRACE_HOURS", "48"))
DRY_RUN: bool = os.getenv("DRY_RUN", "false").lower() == "true"

# ─── Helpers ──────────────────────────────────────────────────────────────────


def samba_path(storage_path: str) -> Path:
    root = Path(SHARED_PATH).resolve()
    if not DRY_RUN and not root.is_dir():
        raise ValueError("Samba share root is unavailable.")
    relative = Path(storage_path)
    path = root / relative
    if (
        relative.is_absolute()
        or not path.resolve().is_relative_to(root)
        or path == root
    ):
        raise ValueError("Storage path escapes the Samba share.")
    return path


def delete_physical_file(path: Path) -> bool:
    if DRY_RUN:
        log.info("[DRY_RUN] Would delete physical file: %s", path)
        return True
    try:
        path.unlink(missing_ok=True)
        log.debug("Deleted or already absent: %s", path)
        return True
    except OSError as exc:
        log.error("Failed to delete %s: %s", path, exc)
        return False


# ─── Core logic ───────────────────────────────────────────────────────────────


def purge_soft_deleted(session) -> tuple[int, int]:
    """Recheck the grace period under the tenant lock before removing bytes."""
    cutoff = int(time.time() - GRACE_HOURS * 3600)
    candidates = session.execute(
        text(
            """
        SELECT DISTINCT f.id, f.user_id FROM files f
        JOIN file_storage fs ON fs.file_id = f.id
        WHERE f.deleted_at IS NOT NULL AND f.deleted_at < :cutoff
        ORDER BY f.id
    """
        ),
        {"cutoff": cutoff},
    ).all()
    session.rollback()

    def eligible(source, replicas):
        return source.deleted_at is not None and source.deleted_at < cutoff

    def remove(paths):
        resolved = [samba_path(path) for path in paths]
        return all(delete_physical_file(path) for path in resolved)

    attempted = deleted = 0
    for file_id, owner_id in candidates:
        try:
            result = delete_source(
                session,
                owner_id,
                file_id,
                eligible=eligible,
                remove_replicas=remove,
                dry_run=DRY_RUN,
            )
            if result:
                if DRY_RUN:
                    session.rollback()
                    log.info("[DRY_RUN] Would remove source | file_id=%s", file_id)
                else:
                    session.commit()
                    log.info(
                        "Source removed; managed locators retained | file_id=%s",
                        file_id,
                    )
                attempted += 1
                deleted += 1
            else:
                session.rollback()
        except Exception as exc:
            attempted += 1
            session.rollback()
            log.warning(
                "Source purge incomplete; retaining recovery locators | file_id=%s | %s",
                file_id,
                type(exc).__name__,
            )
    return attempted, deleted


# ─── Entry points ─────────────────────────────────────────────────────────────


def run_once() -> None:
    log.info(
        "=== One-shot soft-delete purge | grace=%dh | SHARED_PATH=%s | DRY_RUN=%s ===",
        GRACE_HOURS,
        SHARED_PATH,
        DRY_RUN,
    )
    db = SessionLocal()
    try:
        attempted, deleted = purge_soft_deleted(db)
    finally:
        db.close()
    log.info("Done. %d/%d files hard-purged.", deleted, attempted)


def run_daemon() -> None:
    log.info(
        "=== Soft-delete purge daemon started | interval=%ds | grace=%dh | DRY_RUN=%s ===",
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
            log.info("Cycle complete. %d/%d files hard-purged.", deleted, attempted)
        except Exception as exc:
            log.error("Unexpected error during purge cycle: %s", exc, exc_info=True)
        log.info("Sleeping %ds until next cycle…", CHECK_INTERVAL)
        time.sleep(CHECK_INTERVAL)


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Soft-deleted file hard-purge utility")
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
