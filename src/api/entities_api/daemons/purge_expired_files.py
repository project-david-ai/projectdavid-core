# src/api/entities_api/daemons/purge_expired_files.py
#!/usr/bin/env python3
"""
purge_expired_files.py
──────────────────────
Deletes files whose signed-URL window has passed.

Strategy
  1. On startup, immediately purge anything already expired.
  2. Loop indefinitely, checking every CHECK_INTERVAL_SECONDS.

Deletion order (safest first):
  a. Remove the physical file from the Samba share (filesystem)
  b. Delete FileStorage row
  c. Delete File row

Usage
  # Safe dry-run — logs what would be deleted, touches nothing
  DRY_RUN=true python purge_expired_files.py --once

  # One-shot (cron / CI)
  python purge_expired_files.py --once

  # Daemon (background service / Docker sidecar)
  python purge_expired_files.py

Environment variables (same .env your API uses):
  DATABASE_URL            — resolved automatically via database.py
  SHARED_PATH             — host path mounted as /samba/share (default: ./shared_data)
  CHECK_INTERVAL_SECONDS  — daemon polling interval in seconds   (default: 300)
  DRY_RUN                 — "true" to log without deleting       (default: false)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import text

load_dotenv()

# ── Reuse the centralised engine / session factory ─────────────────────────
# database.py already handles the running_in_docker() URL resolution so
# 'db' vs 'localhost:3307' is sorted for us automatically.
from src.api.entities_api.db.database import SessionLocal, wait_for_databases
from src.api.entities_api.services.ingestion.source_deletion import delete_source

# ─── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("file-cleanup")

# ─── Config ───────────────────────────────────────────────────────────────────

SHARED_PATH: str = os.getenv("SHARED_PATH", "./shared_data")
CHECK_INTERVAL: int = int(os.getenv("CHECK_INTERVAL_SECONDS", "300"))
DRY_RUN: bool = os.getenv("DRY_RUN", "false").lower() == "true"

# ─── Helpers ──────────────────────────────────────────────────────────────────


def samba_path(storage_path: str) -> Path:
    """
    Resolve a FileStorage.storage_path (relative to the Samba share root)
    to an absolute host path.

    Example:  "file_abc123_report.pdf"  →  ./shared_data/file_abc123_report.pdf
    """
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
    """Remove a file from the filesystem. Returns True on success."""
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


def purge_expired(session) -> tuple[int, int]:
    """Recheck expiry and training protection under the tenant lock."""
    now = datetime.utcnow()
    candidates = session.execute(
        text(
            """
        SELECT DISTINCT f.id, f.user_id FROM files f
        JOIN file_storage fs ON fs.file_id = f.id
        WHERE f.expires_at IS NOT NULL AND f.expires_at < :now
        ORDER BY f.id
    """
        ),
        {"now": now},
    ).all()
    session.rollback()  # Discard discovery snapshot before each locking transaction.

    def eligible(source, replicas):
        return (
            source.expires_at is not None
            and source.expires_at < now
            and source.purpose != "training"
            and not any("models/" in (r.storage_path or "") for r in replicas)
        )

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
        "=== One-shot cleanup | SHARED_PATH=%s | DRY_RUN=%s ===", SHARED_PATH, DRY_RUN
    )
    db = SessionLocal()
    try:
        attempted, deleted = purge_expired(db)
    finally:
        db.close()
    log.info("Done. %d/%d files cleaned up.", deleted, attempted)


def run_daemon() -> None:
    log.info(
        "=== Cleanup daemon started | interval=%ds | SHARED_PATH=%s | DRY_RUN=%s ===",
        CHECK_INTERVAL,
        SHARED_PATH,
        DRY_RUN,
    )
    while True:
        try:
            db = SessionLocal()
            try:
                attempted, deleted = purge_expired(db)
            finally:
                db.close()
            log.info("Cycle complete. %d/%d files cleaned up.", deleted, attempted)
        except Exception as exc:
            log.error("Unexpected error during cleanup cycle: %s", exc, exc_info=True)
        log.info("Sleeping %d seconds until next cycle…", CHECK_INTERVAL)
        time.sleep(CHECK_INTERVAL)


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Expired file cleanup utility")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single pass then exit (default: run as daemon)",
    )
    parser.add_argument(
        "--skip-wait",
        action="store_true",
        help="Skip the DB readiness check (useful if DB is already confirmed up)",
    )
    args = parser.parse_args()

    if not args.skip_wait:
        # Reuse the same retry/wait logic the API uses on startup
        wait_for_databases()

    if args.once:
        run_once()
    else:
        run_daemon()
