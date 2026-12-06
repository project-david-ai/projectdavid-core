from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.api.entities_api.services import message_service as module


@pytest.fixture
def service(monkeypatch):
    svc = module.MessageService()
    db = MagicMock()
    runs = {
        key: SimpleNamespace(
            thread_id="thread", assistant_id="assistant", user_id="owner"
        )
        for key in ("run_a", "run_b")
    }
    db.get.side_effect = lambda model, key: (
        runs.get(key) if model is module.Run else SimpleNamespace(owner_id="owner")
    )
    session = MagicMock()
    session.__enter__.return_value = db
    monkeypatch.setattr(module, "SessionLocal", lambda: session)
    monkeypatch.setattr(module, "Message", lambda **values: SimpleNamespace(**values))
    monkeypatch.setattr(
        module.validator, "MessageRead", SimpleNamespace(model_validate=lambda row: row)
    )
    return svc, db, runs


def save(svc, run_id, content, *, last=True, **kwargs):
    return svc.save_assistant_message_chunk(
        "thread",
        content,
        "assistant",
        "assistant",
        "assistant",
        last,
        run_id=run_id,
        **kwargs,
    )


def test_run_id_persists_and_buffers_are_isolated(service):
    svc, db, _ = service
    assert save(svc, "run_a", "A", last=False) is None
    assert save(svc, "run_b", "B", last=False) is None
    a = save(svc, "run_a", "1")
    b = save(svc, "run_b", "2")
    assert (a.run_id, a.content) == ("run_a", "A1")
    assert (b.run_id, b.content) == ("run_b", "B2")
    assert db.commit.call_count == 2


@pytest.mark.parametrize(
    "field,value",
    [("user_id", "other"), ("thread_id", "other"), ("assistant_id", "other")],
)
def test_invalid_run_correlation_is_rejected(service, field, value):
    svc, db, runs = service
    setattr(runs["run_a"], field, value)
    with pytest.raises(ValueError, match="does not match"):
        save(svc, "run_a", "text")
    db.add.assert_not_called()
    assert not svc.message_chunks


def test_legacy_message_does_not_require_run(service):
    svc, db, _ = service
    message = save(svc, None, "text")
    assert message.run_id is None
    assert message.content == "text"
    db.get.assert_not_called()
