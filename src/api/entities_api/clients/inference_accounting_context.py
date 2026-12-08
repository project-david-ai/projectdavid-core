"""Authenticated request scope for automatic inference usage observation.

The scope is created by the authenticated API execution task, never cached
on an HTTP client. Durable accounting is explicitly enabled after migration.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from typing import Any
from uuid import uuid4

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
    root_run_id: str | None = None
    effective_assistant_id: str | None = None
    execution_epoch_id: str | None = None
    execution_actor_id: str | None = None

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


class InferenceAccountingError(RuntimeError):
    """Durable accounting failed; do not report successful accounting."""


class _Durability:
    def __init__(self, writer):
        self.writer = writer
        self.failed = False

    def fail(self, phase, attempt_id=None):
        self.failed = True
        _LOG.error("INFERENCE_USAGE durable %s failed attempt_id=%s", phase, attempt_id)


class _AccountingScope:
    def __init__(self, identity, sink, durability, logical_request_id):
        self.identity = identity
        self.sink = sink
        self.durability = durability
        self.logical_request_id = logical_request_id
        self.closed = False
        self._streams: set[Any] = set()
        self._dispatch_started = False

    def track(self, stream):
        if self.closed:
            raise RuntimeError("Inference accounting scope is closed")
        self._dispatch_started = True
        self._streams.add(stream)

    def discard(self, stream):
        self._streams.discard(stream)

    def bind_supervisor(
        self, *, run_id, owner_user_id, epoch_id, actor_id, assistant_id
    ):
        if (
            self.closed
            or self._dispatch_started
            or self.identity.run_id != run_id
            or self.identity.owner_user_id != owner_user_id
            or not all((run_id, owner_user_id, epoch_id, actor_id, assistant_id))
        ):
            if self.durability is not None:
                self.durability.fail("lineage")
            raise InferenceAccountingError("Invalid supervisor accounting binding")
        bound = replace(
            self.identity,
            root_run_id=run_id,
            effective_assistant_id=assistant_id,
            execution_epoch_id=epoch_id,
            execution_actor_id=actor_id,
        )
        if self.identity.execution_epoch_id is not None and self.identity != bound:
            if self.durability is not None:
                self.durability.fail("lineage")
            raise InferenceAccountingError("Conflicting supervisor accounting binding")
        self.identity = bound

    async def claim(self, meter):
        if self.durability is None:
            return False
        if self.durability.failed:
            raise InferenceAccountingError("Inference accounting already failed")
        try:
            return await self.durability.writer.claim(
                self.identity, meter, self.logical_request_id
            )
        except Exception:
            self.durability.fail("claim", meter.attempt_id)
            raise InferenceAccountingError(
                "Inference accounting claim failed"
            ) from None

    async def finalize(self, meter):
        if self.durability is None:
            return False
        try:
            return await self.durability.writer.finalize(self.identity, meter)
        except Exception:
            self.durability.fail("finalization", meter.attempt_id)
            raise InferenceAccountingError(
                "Inference accounting finalization failed"
            ) from None

    def report(self, meter):
        try:
            self.sink(self.identity, meter)
        except Exception:
            # Diagnostic reporting must not replace the inference outcome.
            # Durable writes have their own strict failure policy.
            _LOG.error("INFERENCE_USAGE observation sink failed")

    async def close(self):
        self.closed = True
        with CancelScope(shield=True):
            for stream in tuple(self._streams):
                try:
                    await stream.aclose()
                except InferenceAccountingError:
                    if self.durability is not None:
                        self.durability.failed = True
                except Exception:
                    _LOG.error("INFERENCE_USAGE upstream cleanup failed")
                    if self.durability is not None:
                        self.durability.fail("cleanup")
                finally:
                    self.discard(stream)
        if self.durability is not None and self.durability.failed:
            raise InferenceAccountingError("Inference accounting failed")


_current: ContextVar[_AccountingScope | None] = ContextVar(
    "projectdavid_inference_accounting_scope", default=None
)


def current_accounting_scope():
    return _current.get()


def bind_accounting_supervisor(
    *, run_id, owner_user_id, epoch_id, actor_id, assistant_id
):
    """Bind the activated server-owned supervisor before any upstream I/O."""
    scope = current_accounting_scope()
    if scope is not None:
        scope.bind_supervisor(
            run_id=run_id,
            owner_user_id=owner_user_id,
            epoch_id=epoch_id,
            actor_id=actor_id,
            assistant_id=assistant_id,
        )


@asynccontextmanager
async def inference_accounting_scope(
    identity: InferenceIdentity, *, sink=None, writer=None
):
    # Unsupported providers are deliberately excluded from this first rollout.
    # Setting None also prevents accidental inheritance of an enclosing scope.
    scope = None
    if identity.provider in _SUPPORTED:
        if writer is None and os.getenv("INFERENCE_USAGE_PERSISTENCE", "0") == "1":
            from entities_api.clients.inference_usage_persistence import (
                DurableInferenceAccounting,
            )

            writer = DurableInferenceAccounting()
        scope = _AccountingScope(
            identity,
            sink or _emit_observation,
            _Durability(writer) if writer is not None else None,
            uuid4().hex,
        )
    async with _install_scope(scope):
        yield scope


@asynccontextmanager
async def _install_scope(scope):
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
    child = _AccountingScope(
        parent.identity, parent.sink, parent.durability, parent.logical_request_id
    )
    async with _install_scope(child):
        yield
