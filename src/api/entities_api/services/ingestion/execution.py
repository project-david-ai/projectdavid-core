"""One claimed ingestion operation. Not an active worker or public endpoint."""

from pathlib import Path
from tempfile import TemporaryDirectory

from .embeddings import BATCH_SIZE
from .processor import iter_chunks, source_suffix


def download_source(lifecycle, claim, destination):
    """Resolve the trusted storage locator under the existing tenant fence."""
    import os

    from projectdavid_orm import File, FileStorage
    from projectdavid_services.utilities.samba_client import SambaClient
    from sqlalchemy import select
    from sqlalchemy.orm import object_session

    with lifecycle.fence(claim) as row:
        db = object_session(row)
        source = db.get(File, claim.source_file_id)
        storage = db.execute(
            select(FileStorage).where(
                FileStorage.file_id == claim.source_file_id,
                FileStorage.is_primary.is_(True),
                FileStorage.storage_system == "samba",
            )
        ).scalar_one_or_none()
        if storage is None or not storage.storage_path:
            raise ValueError("Primary document storage unavailable.")
        remote_path = storage.storage_path
        expected_bytes = source.bytes
    client = SambaClient(
        os.getenv("SMBCLIENT_SERVER"),
        os.getenv("SMBCLIENT_SHARE"),
        os.getenv("SMBCLIENT_USERNAME"),
        os.getenv("SMBCLIENT_PASSWORD"),
    )
    try:
        client.download_file(remote_path, str(destination))
    finally:
        if client.conn is not None:
            client.conn.close()
    if destination.stat().st_size != expected_bytes:
        raise ValueError("Downloaded document size mismatch.")
    lifecycle.heartbeat(claim)


def execute_claim(lifecycle, claim, runtime, writer, *, downloader=download_source):
    """Process a claim; caller handles failures, retries and worker drain."""
    if runtime.identity != claim.embedding_model:
        raise ValueError("Embedding identity mismatch.")
    suffix = source_suffix(claim.filename)
    count = 0
    with TemporaryDirectory(prefix="pd-ingest-") as directory:
        destination = Path(directory) / ("document" + suffix)
        lifecycle.heartbeat(claim)
        downloader(lifecycle, claim, destination)
        batch = []

        def flush():
            nonlocal count
            lifecycle.heartbeat(claim)
            vectors = runtime.encode([chunk.text for chunk in batch])
            with lifecycle.fence(claim):
                writer.write(claim, count, batch, vectors)
            count += len(batch)
            batch.clear()

        for chunk in iter_chunks(destination, runtime.fits):
            batch.append(chunk)
            if len(batch) == BATCH_SIZE:
                flush()
        if batch:
            flush()
    # Delete local source bytes before publishing completion.
    lifecycle.complete(claim, count, writer.count)
    return count
