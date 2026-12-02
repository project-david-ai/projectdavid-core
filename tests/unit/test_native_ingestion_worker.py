"""Worker integration with real SQL transactions and deterministic embeddings."""

from datetime import datetime, timezone
from functools import partial
from threading import Event
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from projectdavid_orm import IngestionActivity
from sqlalchemy.engine import Engine, create_engine
from sqlalchemy.orm import sessionmaker

from src.api.entities_api.models.models import (
    AccountErasure,
    File,
    User,
    VectorStore,
    VectorStoreFile,
)
from src.api.entities_api.services.erasure_state import subject_hash
from src.api.entities_api.services.ingestion import execution, worker
from src.api.entities_api.services.ingestion.activity import require_ingestion_drain
from src.api.entities_api.services.ingestion.association_reconciliation import (
    detach_association,
)
from src.api.entities_api.services.ingestion.embeddings import (
    MODEL_IDENTITY,
    VECTOR_SIZE,
)
from src.api.entities_api.services.ingestion.execution import execute_claim
from src.api.entities_api.services.ingestion.lifecycle import (
    IngestionLifecycle,
    Status,
    StoreStatus,
)

IDENTITY = MODEL_IDENTITY


@pytest.fixture
def state():
    engine = create_engine("sqlite://")
    assert isinstance(engine, Engine)
    try:
        for model in (
            User,
            AccountErasure,
            File,
            VectorStore,
            VectorStoreFile,
            IngestionActivity,
        ):
            model.__table__.create(engine)
        sessions = sessionmaker(bind=engine)
        with sessions.begin() as db:
            db.add(User(id="owner"))
            db.flush()
            db.add(
                File(
                    id="file",
                    user_id="owner",
                    filename="a.txt",
                    purpose="assistants",
                    bytes=5,
                    created_at=datetime.now(timezone.utc).replace(tzinfo=None),
                )
            )
            db.add(
                VectorStore(
                    id="store",
                    user_id="owner",
                    name="store",
                    collection_name="physical",
                    vector_size=VECTOR_SIZE,
                    distance_metric="COSINE",
                    status=StoreStatus.active,
                    embedding_model=IDENTITY,
                    file_count=0,
                )
            )
        now = [1800000000]
        life = IngestionLifecycle(sessions, clock=lambda: now[0])
        association = life.admit("owner", "store", "file")
        yield sessions, life, association, now
    finally:
        engine.dispose()


def snapshot(state):
    sessions, _, association, _ = state
    with sessions() as db:
        row = db.get(VectorStoreFile, association)
        return row.status, db.query(IngestionActivity).count()


def runner(state, *, download=None, encode=None, write=None, executor=None):
    sessions, life, _, _ = state
    paths = []
    writes = []

    def default_download(lifecycle, claim, destination):
        with sessions() as db:
            assert db.query(IngestionActivity).count() >= 1
            with pytest.raises(HTTPException):
                require_ingestion_drain(db, "owner")
        paths.append(destination)
        destination.write_text("hello", encoding="utf-8")

    runtime = Mock(identity=IDENTITY)
    runtime.fits.return_value = True
    runtime.encode.side_effect = encode or (
        lambda texts: [[1.0] + [0.0] * (VECTOR_SIZE - 1) for _ in texts]
    )
    writer = Mock()
    writer.write.side_effect = write or (
        lambda claim, start, chunks, vectors: writes.extend(chunks)
    )
    writer.count.side_effect = lambda claim: len(writes)
    task = worker.IngestionWorker(
        life,
        runtime,
        writer,
        Mock(),
        Mock(),
        worker_id="worker",
        executor=executor
        or partial(execute_claim, downloader=download or default_download),
    )
    return task, paths, writer


def test_worker_registers_before_download_and_acknowledges_after_cleanup(
    state, monkeypatch
):
    task, paths, writer = runner(state)
    real_ack = worker.acknowledge_activity

    def acknowledge(sessions, token):
        assert paths and not paths[0].parent.exists()
        assert snapshot(state) == (Status.completed, 1)
        return real_ack(sessions, token)

    monkeypatch.setattr(worker, "acknowledge_activity", acknowledge)
    assert task.run_candidate("owner", state[2])
    assert snapshot(state) == (Status.completed, 0)
    writer.write.assert_called_once()


def test_worker_does_not_execute_without_registration(state, monkeypatch):
    task, paths, writer = runner(state)
    monkeypatch.setattr(
        worker, "register_activity", Mock(side_effect=RuntimeError("database failed"))
    )
    assert not task.run_candidate("owner", state[2])
    assert not paths
    writer.write.assert_not_called()
    assert snapshot(state) == (Status.processing, 0)


def test_worker_quarantine_before_registration(state, monkeypatch):
    task, paths, writer = runner(state)
    real_register = worker.register_activity

    def register(sessions, **kwargs):
        with sessions.begin() as db:
            db.add(
                AccountErasure(
                    subject_hash=subject_hash("owner"), state="pending", created_at=1
                )
            )
        return real_register(sessions, **kwargs)

    monkeypatch.setattr(worker, "register_activity", register)
    assert not task.run_candidate("owner", state[2])
    assert not paths
    writer.write.assert_not_called()


def test_worker_parser_failure_acknowledges_clean_workspace(state):
    task, paths, _ = runner(state, encode=Mock(side_effect=ValueError("invalid text")))
    assert task.run_candidate("owner", state[2])
    assert not paths[0].parent.exists()
    assert snapshot(state) == (Status.failed, 0)


def test_worker_retryable_local_failure_acknowledges(state):
    task, paths, _ = runner(
        state, encode=Mock(side_effect=RuntimeError("model failure"))
    )
    assert task.run_candidate("owner", state[2])
    assert not paths[0].parent.exists()
    assert snapshot(state) == (Status.queued, 0)


def test_worker_uncertain_write_retains_activity_across_retry(state):
    task, paths, _ = runner(
        state, write=Mock(side_effect=RuntimeError("unconfirmed write"))
    )
    assert task.run_candidate("owner", state[2])
    assert not paths[0].parent.exists()
    assert snapshot(state) == (Status.queued, 1)
    state[3][0] += 301
    next_task, _, _ = runner(state)
    assert next_task.run_candidate("owner", state[2])
    assert snapshot(state) == (Status.completed, 1)


def test_worker_uncertain_download_retains_activity(state):
    def download(life, claim, destination):
        destination.write_text("partial", encoding="utf-8")
        raise RuntimeError("connection uncertain")

    task, _, writer = runner(state, download=download)
    assert task.run_candidate("owner", state[2])
    writer.write.assert_not_called()
    assert snapshot(state) == (Status.queued, 1)


def test_worker_detached_during_encode_never_writes_and_drains(state):
    def encode(texts):
        with state[0].begin() as db:
            assert detach_association(db, "owner", "store", state[2])
        return [[1.0] + [0.0] * (VECTOR_SIZE - 1) for _ in texts]

    task, paths, writer = runner(state, encode=encode)
    assert task.run_candidate("owner", state[2])
    assert not paths[0].parent.exists()
    writer.write.assert_not_called()
    assert snapshot(state) == (Status.deleted, 0)


def test_worker_unconfirmed_cleanup_never_acknowledges(state, monkeypatch, tmp_path):
    workspace = Mock(name="workspace")
    workspace.name = str(tmp_path)
    workspace.cleanup.side_effect = OSError("cleanup failed")
    monkeypatch.setattr(execution, "TemporaryDirectory", Mock(return_value=workspace))
    task, paths, _ = runner(state)
    assert task.run_candidate("owner", state[2])
    assert paths[0].exists()
    assert snapshot(state) == (Status.queued, 1)


def test_worker_interruption_never_acknowledges(state):
    def execute(*args, drain):
        raise KeyboardInterrupt

    task, _, _ = runner(state, executor=execute)
    with pytest.raises(KeyboardInterrupt):
        task.run_candidate("owner", state[2])
    assert snapshot(state) == (Status.processing, 1)


def test_worker_acknowledgement_failure_retains_activity(state, monkeypatch):
    task, _, _ = runner(state)
    monkeypatch.setattr(
        worker, "acknowledge_activity", Mock(side_effect=RuntimeError("db failure"))
    )
    assert task.run_candidate("owner", state[2])
    assert snapshot(state) == (Status.completed, 1)


def test_worker_scan_advances_and_wraps_after_ineligible_candidate(state):
    task, _, _ = runner(state)
    discover = Mock(side_effect=[[("owner", "a")], [("owner", "b")], []])
    process = Mock(side_effect=[HTTPException(status_code=409), True])
    assert not task._scan("document", discover, process)
    assert task.cursors["document"] == "a"
    assert task._scan("document", discover, process)
    assert not task._scan("document", discover, process)
    assert task.cursors["document"] == ""
    assert [call.kwargs["after_id"] for call in discover.call_args_list] == [
        "",
        "a",
        "b",
    ]


def test_worker_tick_uses_tombstone_and_id_scoped_reclaimer(state):
    task, _, _ = runner(state)
    task.sources.candidates.return_value = [("owner", "missing")]
    task.associations.candidates.return_value = [("owner", "store", state[2])]
    task.tick(Event())
    task.sources.tombstone.assert_called_once_with("owner", "missing")
    task.sources.reclaim.assert_not_called()
    task.associations.reclaim.assert_called_once_with("owner", "store", state[2])


def test_worker_stop_prevents_new_claims_and_cleanup(state):
    task, _, writer = runner(state)
    stop = Event()
    stop.set()
    task.run(stop)
    assert snapshot(state) == (Status.queued, 0)
    writer.write.assert_not_called()
    task.sources.candidates.assert_not_called()


def test_worker_quarantined_during_encode_never_writes_and_drains(state):
    def encode(texts):
        with state[0].begin() as db:
            db.add(
                AccountErasure(
                    subject_hash=subject_hash("owner"), state="pending", created_at=1
                )
            )
        return [[1.0] + [0.0] * (VECTOR_SIZE - 1) for _ in texts]

    task, paths, writer = runner(state, encode=encode)
    assert task.run_candidate("owner", state[2])
    assert not paths[0].parent.exists()
    writer.write.assert_not_called()
    assert snapshot(state) == (Status.processing, 0)


def test_worker_stop_during_encode_finishes_claim_without_new_work(state):
    stop = Event()

    def encode(texts):
        stop.set()
        return [[1.0] + [0.0] * (VECTOR_SIZE - 1) for _ in texts]

    task, paths, writer = runner(state, encode=encode)
    task.run(stop)
    assert snapshot(state) == (Status.completed, 0)
    assert not paths[0].parent.exists()
    writer.write.assert_called_once()
    task.sources.candidates.assert_not_called()
    task.associations.candidates.assert_not_called()
