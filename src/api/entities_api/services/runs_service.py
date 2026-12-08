# src/api/entities_api/services/runs_service.py
import json
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from fastapi import HTTPException
from projectdavid_common import UtilsInterface, ValidationInterface
from projectdavid_common.utilities.logging_service import LoggingUtility
from projectdavid_common.validation import StatusEnum
from sqlalchemy.orm import Session

from src.api.entities_api.db.database import SessionLocal
from src.api.entities_api.models.models import Assistant, Run, Thread
from src.api.entities_api.services.erasure_state import require_mutable_user
from src.api.entities_api.services.threads_service import ThreadService

validator = ValidationInterface()

# Fields that are safe to update mid-run via update_run_fields.
# Anything not in this set is silently ignored, preventing accidental
# corruption of structural fields like assistant_id, thread_id, object, etc.
MUTABLE_RUN_FIELDS = {
    "started_at",
    "completed_at",
    "failed_at",
    "last_error",
    "incomplete_details",
    "current_turn",
    "meta_data",
}

# Sentinel for valid truncation_strategy values.
# Old dev runs may have '{}' or other non-enum strings written before the
# schema was locked. Anything outside this set is coerced to None in
# _to_read_model to prevent Pydantic ValidationErrors on list endpoints.
_VALID_TRUNCATION = {"auto", "disabled"}

TERMINAL_RUN_STATUSES = (
    StatusEnum.completed,
    StatusEnum.failed,
    StatusEnum.cancelled,
    StatusEnum.expired,
)


class RunService:
    def __init__(self) -> None:
        self.logger = LoggingUtility()

    # ──────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _to_epoch(value: Optional[Any]) -> Optional[int]:
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return int(value)
        if isinstance(value, datetime):
            return int(value.timestamp())
        try:
            return int(str(value))
        except Exception:
            return None

    @staticmethod
    def _ensure_dict(value: Any) -> Dict[str, Any]:
        """Ensures Pydantic receives a dict, preventing validation crashes."""
        if value is None:
            return {}
        if isinstance(value, dict):
            return value
        if isinstance(value, str):
            try:
                v = json.loads(value)
                return v if isinstance(v, dict) else {}
            except Exception:
                return {}
        return {}

    def _get_run_or_404(self, run_id: str, db: Session) -> Run:
        run = db.query(Run).filter(Run.id == run_id).first()
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        return run

    def _to_read_model(self, r: Run) -> validator.Run:
        """Standardized mapping to prevent 'missing field' errors in Pydantic."""
        # Coerce stale/malformed truncation_strategy values from old dev runs.
        # '{}', '', or any non-enum string → None (schema accepts Optional).
        raw_truncation = r.truncation_strategy
        if raw_truncation not in _VALID_TRUNCATION:
            raw_truncation = None

        return validator.Run(
            id=r.id,
            user_id=r.user_id,
            assistant_id=r.assistant_id,
            cancelled_at=self._to_epoch(r.cancelled_at),
            completed_at=self._to_epoch(r.completed_at),
            created_at=self._to_epoch(r.created_at),
            expires_at=self._to_epoch(r.expires_at) or 0,
            failed_at=self._to_epoch(r.failed_at),
            incomplete_details=r.incomplete_details,
            instructions=r.instructions or "",
            last_error=r.last_error,
            max_completion_tokens=r.max_completion_tokens,
            max_prompt_tokens=r.max_prompt_tokens,
            meta_data=self._ensure_dict(r.meta_data),
            model=r.model or "",
            object=r.object or "thread.run",
            parallel_tool_calls=bool(r.parallel_tool_calls),
            required_action=r.required_action,
            response_format=r.response_format or "text",
            started_at=self._to_epoch(r.started_at),
            status=(r.status.value if hasattr(r.status, "value") else r.status),
            thread_id=r.thread_id,
            tool_choice=r.tool_choice or "none",
            tools=(r.tools if r.tools is not None else []),
            truncation_strategy=raw_truncation,
            # Legacy Run.usage is not authoritative. Only authenticated
            # detailed retrieval attaches an aggregate from the attempt ledger.
            usage=None,
            temperature=r.temperature if r.temperature is not None else 0.7,
            top_p=r.top_p if r.top_p is not None else 0.9,
            tool_resources=self._ensure_dict(r.tool_resources),
        )

    # ──────────────────────────────────────────────────────────────────
    # Ownership guard
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _assert_owner(run: Run, user_id: str) -> None:
        """
        Raise 403 if user_id is not the owner of this run.
        Used by all user-facing mutating endpoints.
        Internal orchestration callers use separate trusted paths.
        """
        if run.user_id != user_id:
            raise HTTPException(
                status_code=403,
                detail="You do not have permission to access this run.",
            )

    # ──────────────────────────────────────────────────────────────────
    # Cross-resource guard (creation time)
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _assert_assistant_access(
        assistant: Assistant, user_id: str, *, is_protected_key: bool = False
    ) -> None:
        """
        At run creation time, verify the caller owns or is shared on the
        assistant they are trying to run against.

        Closes the attack vector: valid user + known assistant_id they don't own
        could otherwise spin up runs against someone else's assistant and consume
        their context, tools, and quota.

        Back-fill window: if owner_id is still NULL, falls back to checking the
        many-to-many users relationship — identical logic to AssistantService.
        """
        if assistant.deleted_at is not None:
            raise HTTPException(status_code=404, detail="Assistant not found")

        # Protected Playground assistants are strictly owner-only and require
        # that the caller authenticated with their protected service key.
        # Ordinary keys, shared users and legacy associations cannot bypass it.
        if assistant.is_protected:
            if not is_protected_key or assistant.owner_id != user_id:
                raise HTTPException(status_code=404, detail="Assistant not found")
            return

        if assistant.owner_id is not None:
            is_owner = assistant.owner_id == user_id
        else:
            is_owner = any(u.id == user_id for u in assistant.users)

        is_shared = any(u.id == user_id for u in assistant.users)

        if not is_owner and not is_shared:
            raise HTTPException(
                status_code=403,
                detail="You do not have access to this assistant.",
            )

    # ──────────────────────────────────────────────────────────────────
    # CRUD
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _lock_thread_for_run_creation(
        db: Session,
        thread_id: str,
        user_id: str,
    ) -> None:
        # Serialize competing run creation only for this thread.
        # Different thread rows remain independently concurrent.
        thread = (
            db.query(Thread).filter(Thread.id == thread_id).with_for_update().first()
        )

        if not thread:
            raise HTTPException(
                status_code=404,
                detail="Thread not found",
            )

        # Match ThreadService's canonical owner / legacy participant guard
        # before scanning runs or creating a new run on this thread.
        ThreadService._assert_owner(thread, user_id)

        # The Thread row above is the per-thread mutex.
        #
        # Do not lock the runs query. A locking range scan can
        # block unrelated thread IDs on MySQL/InnoDB.
        active_run = (
            db.query(Run)
            .filter(
                Run.thread_id == thread_id,
                Run.status.notin_(TERMINAL_RUN_STATUSES),
            )
            .order_by(Run.created_at.desc())
            .first()
        )

        if active_run:
            raise HTTPException(
                status_code=409,
                detail=("Thread already has a " "non-terminal run."),
            )

    def create_run(
        self,
        run_data: validator.RunCreate,
        *,
        user_id: str,
        is_protected_key: bool = False,
    ) -> validator.Run:
        with SessionLocal() as db:
            # Serialize admission against account quarantine in this transaction.
            # Canonical lock order: User -> erasure receipt -> Thread.
            require_mutable_user(db, user_id)

            # Acquire the per-thread mutex before any consistent
            # read in this transaction. A waiter therefore creates
            # its read snapshot only after the previous creator
            # commits and releases the Thread row.
            self._lock_thread_for_run_creation(
                db,
                run_data.thread_id,
                user_id,
            )

            assistant = (
                db.query(Assistant)
                .filter(Assistant.id == run_data.assistant_id)
                .first()
            )
            if not assistant:
                raise HTTPException(status_code=404, detail="Assistant not found")

            # ── Cross-resource ownership check ──────────────────────────────
            self._assert_assistant_access(
                assistant,
                user_id,
                is_protected_key=is_protected_key,
            )

            # Resolve tools: explicit Run override or Assistant defaults.
            tools_override = getattr(run_data, "tools", None)
            effective_tools = (
                tools_override
                if tools_override is not None
                else (assistant.tool_configs or [])
            )

            # Resolve tool resources using the same precedence.
            # None means inherit; {} explicitly clears resources.
            resources_override = getattr(run_data, "tool_resources", None)
            effective_tool_resources = (
                resources_override
                if resources_override is not None
                else (assistant.tool_resources or {})
            )

            ts_value = "auto"
            if (
                hasattr(run_data, "truncation_strategy")
                and run_data.truncation_strategy
            ):
                ts_value = getattr(
                    run_data.truncation_strategy, "value", run_data.truncation_strategy
                )

            # Resolve exactly once. An explicit blank override is invalid;
            # it must not silently fall back to the Assistant.
            requested_model = getattr(run_data, "model", None)
            effective_model = (
                requested_model if requested_model is not None else assistant.model
            )
            if not isinstance(effective_model, str) or not effective_model.strip():
                raise HTTPException(
                    status_code=422,
                    detail="A non-blank Run or Assistant model is required.",
                )
            effective_model = effective_model.strip()

            new_run = Run(
                id=UtilsInterface.IdentifierService.generate_run_id(),
                user_id=user_id,
                assistant_id=run_data.assistant_id,
                thread_id=run_data.thread_id,
                status=StatusEnum.queued,
                model=effective_model,
                instructions=run_data.instructions or assistant.instructions,
                tools=effective_tools,
                temperature=getattr(run_data, "temperature", assistant.temperature),
                top_p=getattr(run_data, "top_p", assistant.top_p),
                max_turns=assistant.max_turns,
                agent_mode=assistant.agent_mode,
                meta_data=run_data.meta_data or {},
                tool_resources=effective_tool_resources,
                created_at=int(time.time()),
                expires_at=int(time.time() + 3600),
                object="thread.run",
                parallel_tool_calls=getattr(run_data, "parallel_tool_calls", True),
                response_format=getattr(run_data, "response_format", "text"),
                truncation_strategy=ts_value,
            )

            db.add(new_run)
            db.commit()
            db.refresh(new_run)
            self.logger.info("Run created successfully: %s", new_run.id)
            return self._to_read_model(new_run)

    def retrieve_run(
        self,
        run_id: str,
        *,
        user_id: Optional[str] = None,
    ) -> validator.RunReadDetailed:
        """
        Fetch a run by ID.

        user_id is optional:
          - Pass it from user-facing router endpoints to enforce ownership (403).
          - Omit it from internal orchestration callers (NativeExecutionService,
            OrchestratorCore) that need to poll any run regardless of ownership.
        """
        with SessionLocal() as db:
            run = self._get_run_or_404(run_id, db)

            # ── Ownership check (user-facing calls only) ─────────────────────
            if user_id is not None:
                self._assert_owner(run, user_id)

            base_data = self._to_read_model(run).dict()
            if (
                user_id is not None
                and os.getenv("INFERENCE_USAGE_PERSISTENCE", "0") == "1"
            ):
                # Lazy import keeps disabled runtimes compatible with the old
                # ORM wheel. Do not swallow a missing table or DB read failure.
                from src.api.entities_api.services.inference_usage_query_service import (
                    summarize_run_usage,
                )

                summary = summarize_run_usage(db, owner_user_id=user_id, run_id=run.id)
                if summary["attempt_count"]:
                    base_data["usage"] = summary
            return validator.RunReadDetailed(**base_data, actions=[])

    @staticmethod
    def _apply_status_transition(
        run: Run,
        new_status: StatusEnum,
    ) -> None:
        """Apply one coherent Run execution-epoch status transition.

        ``run_id`` remains the durable logical identity. Terminal timestamps
        describe the current execution epoch and therefore move together
        with status rather than being maintained by unrelated callers.
        """
        previous_status = run.status

        if not isinstance(previous_status, StatusEnum):
            try:
                previous_status = StatusEnum(previous_status)
            except (TypeError, ValueError):
                previous_status = None

        now = int(time.time())
        run.status = new_status

        if new_status == StatusEnum.completed:
            if previous_status != StatusEnum.completed or run.completed_at is None:
                run.completed_at = now

            run.failed_at = None
            run.cancelled_at = None
            run.last_error = None
            run.incomplete_details = None
            return

        if new_status == StatusEnum.failed:
            if previous_status != StatusEnum.failed or run.failed_at is None:
                run.failed_at = now

            run.completed_at = None
            run.cancelled_at = None
            return

        if new_status == StatusEnum.cancelled:
            if previous_status != StatusEnum.cancelled or run.cancelled_at is None:
                run.cancelled_at = now

            run.completed_at = None
            run.failed_at = None
            run.last_error = None
            run.incomplete_details = None
            return

        if new_status == StatusEnum.expired:
            # expires_at is the lease/deadline field; do not rewrite it
            # into an observed-expiry timestamp.
            run.completed_at = None
            run.failed_at = None
            run.cancelled_at = None
            run.last_error = None
            run.incomplete_details = None
            return

        # Re-entering an active execution epoch from a terminal state must
        # not leave contradictory terminal metadata attached to the Run.
        if previous_status in TERMINAL_RUN_STATUSES:
            run.completed_at = None
            run.failed_at = None
            run.cancelled_at = None
            run.last_error = None
            run.incomplete_details = None

    def update_run_status(self, run_id: str, new_status: str) -> validator.Run:
        """Canonical Run execution-epoch status transition writer.

        User-facing access control is enforced by the router. Internal
        orchestration callers use the same transition primitive so status
        and terminal timestamps cannot drift independently.
        """
        with SessionLocal() as db:
            run = self._get_run_or_404(run_id, db)

            try:
                status = StatusEnum(new_status)
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid status: {new_status}",
                )

            if status not in TERMINAL_RUN_STATUSES:
                # A Run may resume after an SDK handoff or a terminal epoch.
                # Resolve its owner first, then lock User -> receipt -> Run.
                owner_id = run.user_id
                if not owner_id:
                    raise HTTPException(409, "Run has no owner.")
                require_mutable_user(db, owner_id)
                run = (
                    db.query(Run)
                    .filter(Run.id == run_id)
                    .populate_existing()
                    .with_for_update()
                    .first()
                )
                if run is None:
                    raise HTTPException(404, "Run not found")
                if run.user_id != owner_id:
                    raise HTTPException(409, "Run ownership changed.")

            else:
                run = (
                    db.query(Run)
                    .filter(Run.id == run_id)
                    .populate_existing()
                    .with_for_update()
                    .one()
                )

            # Cancellation is irreversible for this logical Run. A stale
            # provider thread must not revive it or overwrite it with success.
            if (
                str(getattr(run.status, "value", run.status)) == "cancelled"
                and status != StatusEnum.cancelled
            ):
                raise HTTPException(409, "Cancelled Run cannot transition")

            # Terminal reconciliation remains available during quarantine.
            self._apply_status_transition(run, status)

            db.commit()
            db.refresh(run)
            return self._to_read_model(run)

    def update_run_fields(
        self,
        run_id: str,
        *,
        user_id: Optional[str] = None,
        **kwargs,
    ) -> validator.Run:
        """
        Targeted field update for mid-run lifecycle writes.

        Accepts any subset of MUTABLE_RUN_FIELDS. All other kwargs are silently
        ignored so callers cannot accidentally corrupt structural columns.
        Usage is an explicit exception: it is read-only and must come from
        the inference attempt ledger.

        user_id is optional:
          - Pass it from the user-facing PATCH router to enforce ownership.
          - Omit it from internal orchestration callers (NativeExecutionService)
            that update lifecycle fields on behalf of the run engine.

        Usage:
            svc.update_run_fields(run_id, user_id=uid, started_at=int(time.time()))
            svc.update_run_fields(run_id, completed_at=int(time.time()))
        """
        if "usage" in kwargs:
            raise HTTPException(422, "Run usage is read-only.")

        safe = {k: v for k, v in kwargs.items() if k in MUTABLE_RUN_FIELDS}

        if not safe:
            self.logger.warning(
                "update_run_fields called for %s with no valid fields: %s",
                run_id,
                list(kwargs.keys()),
            )
            return self.retrieve_run(run_id, user_id=user_id)

        with SessionLocal() as db:
            run = self._get_run_or_404(run_id, db)

            # ── Ownership check (user-facing calls only) ─────────────────────
            if user_id is not None:
                self._assert_owner(run, user_id)

            for field, value in safe.items():
                # Special case: meta_data always merges, never replaces
                if field == "meta_data" and isinstance(value, dict):
                    current = self._ensure_dict(run.meta_data)
                    current.update(value)
                    run.meta_data = current
                else:
                    setattr(run, field, value)

            db.commit()
            db.refresh(run)
            self.logger.info("Run %s fields updated: %s", run_id, list(safe.keys()))
            return self._to_read_model(run)

    def list_runs(
        self,
        *,
        user_id: str,
        limit: int = 20,
        order: str = "asc",
        thread_id: Optional[str] = None,
        status_filter: Optional[StatusEnum] = None,
    ) -> Tuple[List[validator.Run], bool]:
        with SessionLocal() as db:
            q = db.query(Run).filter(Run.user_id == user_id)
            if thread_id:
                q = q.filter(Run.thread_id == thread_id)

            if status_filter is not None:
                q = q.filter(Run.status == status_filter)

            q = q.order_by(
                Run.created_at.asc() if order == "asc" else Run.created_at.desc()
            )

            rows = q.limit(limit + 1).all()
            has_more = len(rows) > limit
            rows = rows[:limit]

            return [self._to_read_model(r) for r in rows], has_more

    def list_runs_by_assistant_id(
        self,
        assistant_id: str,
        *,
        user_id: str,
        limit: int = 20,
        order: str = "desc",
        after: Optional[str] = None,
    ) -> Tuple[List[validator.Run], bool]:
        """List this user's runs for an assistant; use the last ID as `after`."""
        if not 1 <= limit <= 100:
            raise HTTPException(422, "limit must be between 1 and 100")

        if order not in ("asc", "desc"):
            raise HTTPException(422, "order must be 'asc' or 'desc'")

        with SessionLocal() as db:
            query = db.query(Run).filter(
                Run.user_id == user_id,
                Run.assistant_id == assistant_id,
            )

            if after is not None:
                cursor = (
                    query.with_entities(Run.id, Run.created_at)
                    .filter(Run.id == after)
                    .first()
                )

                if cursor is None or cursor.created_at is None:
                    raise HTTPException(422, "Invalid pagination cursor")

                if order == "asc":
                    query = query.filter(
                        (Run.created_at > cursor.created_at)
                        | ((Run.created_at == cursor.created_at) & (Run.id > cursor.id))
                    )
                else:
                    query = query.filter(
                        (Run.created_at < cursor.created_at)
                        | ((Run.created_at == cursor.created_at) & (Run.id < cursor.id))
                    )

            ordering = (
                (Run.created_at.asc(), Run.id.asc())
                if order == "asc"
                else (Run.created_at.desc(), Run.id.desc())
            )

            rows = query.order_by(*ordering).limit(limit + 1).all()

            return (
                [self._to_read_model(run) for run in rows[:limit]],
                len(rows) > limit,
            )

    def cancel_run(self, run_id: str, *, user_id: str) -> validator.Run:
        with SessionLocal() as db:
            run = self._get_run_or_404(run_id, db)

            # ── Ownership check ──────────────────────────────────────────────
            self._assert_owner(run, user_id)

            if run.status in TERMINAL_RUN_STATUSES:
                raise HTTPException(status_code=400, detail="Run is already finished")

            self._apply_status_transition(
                run,
                StatusEnum.cancelled,
            )

            db.commit()
            db.refresh(run)
            return self._to_read_model(run)

    def update_run(
        self,
        run_id: str,
        new_metadata: Dict[str, Any],
        *,
        user_id: Optional[str] = None,
    ) -> validator.Run:
        with SessionLocal() as db:
            run = self._get_run_or_404(run_id, db)

            # ── Ownership check — 403 not 404 ────────────────────────────────
            # Previous version returned 404 on mismatch, which leaks existence.
            if user_id is not None:
                self._assert_owner(run, user_id)

            current = self._ensure_dict(run.meta_data)
            current.update(self._ensure_dict(new_metadata))
            run.meta_data = current

            db.commit()
            db.refresh(run)
            return self._to_read_model(run)
