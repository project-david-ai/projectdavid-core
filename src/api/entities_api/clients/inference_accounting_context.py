"""Authenticated request scope for automatic inference usage observation.

This is diagnostic instrumentation, not durable accounting. The scope is
created and consumed by the authenticated API execution task; it is never
stored on a cached HTTP client.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from typing import Any

from anyio import CancelScope

_LOG = logging.getLogger("projectdavid.inference_usage")
_SUPPORTED = frozenset({"hyperbolic", "together-ai"})


@dataclass(frozen=True)
class InferenceIdentity:
    owner_user_id: str
    requested_model: str
    provider_key_id: str | None = None
    run_id: str | None = None
    thread_id: str | None = None
    requested_assistant_id: str | None = None

    @property
    def provider(self) -> str:
        return self.requested_model.strip().lower().split("/", 1)[0]


def _emit_observation(identity, meter):
    # No prompt, generated text, URLs, raw credential or provider error body.
    record = {
        **asdict(identity),
        "provider": identity.provider,
        "attempt_id": meter.attempt_id,
        "upstream_model": meter.model,
        "provider_response_id": meter.provider_response_id,
        "transport_status": meter.status,
        "authority": meter.authority,
        "usage": asdict(meter.usage) if meter.usage is not None else None,
        "invalid_usage_frames": meter.invalid_usage_frames,
        "conflicting_response_ids": meter.conflicting_response_ids,
    }
    _LOG.info("INFERENCE_USAGE %s", json.dumps(record, separators=(",", ":")))


class _AccountingScope:
    def __init__(self, identity, sink):
        self.identity = identity
        self.sink = sink
        self.closed = False
        self._streams: set[Any] = set()

    def track(self, stream):
        if self.closed:
            raise RuntimeError("Inference accounting scope is closed")
        self._streams.add(stream)

    def discard(self, stream):
        self._streams.discard(stream)

    def report(self, meter):
        try:
            self.sink(self.identity, meter)
        except Exception:
            # Diagnostic reporting must not replace the inference outcome.
            # A future durable ledger requires a different failure policy.
            _LOG.error("INFERENCE_USAGE observation sink failed")

    async def close(self):
        self.closed = True
        with CancelScope(shield=True):
            for stream in tuple(self._streams):
                try:
                    await stream.aclose()
                except Exception:
                    _LOG.error("INFERENCE_USAGE upstream cleanup failed")
                finally:
                    self.discard(stream)


_current: ContextVar[_AccountingScope | None] = ContextVar(
    "projectdavid_inference_accounting_scope", default=None
)


def current_accounting_scope():
    return _current.get()


@asynccontextmanager
async def inference_accounting_scope(identity: InferenceIdentity, *, sink=None):
    # Unsupported providers are deliberately excluded from this first rollout.
    # Setting None also prevents accidental inheritance of an enclosing scope.
    scope = (
        _AccountingScope(identity, sink or _emit_observation)
        if identity.provider in _SUPPORTED
        else None
    )
    token = _current.set(scope)
    try:
        yield scope
    finally:
        try:
            if scope is not None:
                await scope.close()
        finally:
            _current.reset(token)


@asynccontextmanager
async def inference_accounting_turn():
    """Close upstream streams at each orchestration turn, before tool/retry work."""
    parent = current_accounting_scope()
    if parent is None:
        yield
        return
    if parent.closed:
        raise RuntimeError("Inference accounting scope is closed")
    async with inference_accounting_scope(parent.identity, sink=parent.sink):
        yield
