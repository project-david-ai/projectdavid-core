import asyncio
import hashlib
import json
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urldefrag

from projectdavid_common import ValidationInterface
from projectdavid_common.validation import StatusEnum
from projectdavid_orm.projectdavid_orm.execution_ledger import (
    ExecutionActor,
    ExecutionEvent,
    RunDelegation,
    RunExecutionEpoch,
)
from sqlalchemy import select

from src.api.entities_api.cache.scratchpad_cache import ScratchpadCache
from src.api.entities_api.cache.web_cache import WebSessionCache
from src.api.entities_api.db.database import SessionLocal
from src.api.entities_api.dependencies import get_redis_sync
from src.api.entities_api.models.models import Run, VectorStore
from src.api.entities_api.services.actions_service import ActionService
from src.api.entities_api.services.assistants_service import AssistantService
from src.api.entities_api.services.erasure_state import require_mutable_user
from src.api.entities_api.services.execution_ledger_service import (
    ExecutionLedgerService,
)
from src.api.entities_api.services.logging_service import LoggingUtility
from src.api.entities_api.services.message_service import MessageService
from src.api.entities_api.services.request_activity import run_tracked_sync
from src.api.entities_api.services.runs_service import RunService
from src.api.entities_api.services.scratchpad_service import ScratchpadService
from src.api.entities_api.services.threads_service import ThreadService
from src.api.entities_api.services.web_reader import UniversalWebReader

LOG = LoggingUtility()
_RESULT_UNSET = object()


class NativeExecutionService:
    """
    Helper service to manage native database executions, bypassing the HTTP SDK.

    Provides async-friendly wrappers around:
      - Assistant CRUD                         (create_assistant, retrieve_assistant,
                                                delete_assistant)
      - Action and Message operations          (create, update, submit)
      - File retrieval                         (get_file_as_base64_internal_sync,
                                                get_file_as_base64_internal)
      - Vector store lookups                   (get_vector_store)
      - Web reading and SERP search            (read_url, scroll_url,
                                                search_url, serp_search)

    All web-reader calls are routed through UniversalWebReader, which offloads
    network I/O to the remote browserless/chromium container so this service
    stays secure and lightweight.
    """

    def __init__(self):
        self.action_svc = ActionService()
        self.assistant_svc = AssistantService()
        self.run_svc = RunService()
        self.thread_svc = ThreadService()
        self.message_svc = MessageService()
        self.val_interface = ValidationInterface()

        redis = get_redis_sync()

        self.scratchpad_svc = ScratchpadService(cache=ScratchpadCache(redis=redis))
        self.web_reader = UniversalWebReader(cache_service=WebSessionCache(redis=redis))

    async def assert_assistant_access(
        self,
        assistant_id: str,
        user_id: str,
        *,
        is_protected_key: bool = False,
    ) -> None:
        """
        Authorize inference against an assistant.

        Protected assistants require their exact owner and an authenticated
        protected service key. Ordinary assistants retain existing owner/
        shared-user access rules. Missing or protected access denial is 404.
        """
        from fastapi import HTTPException

        from src.api.entities_api.models.models import Assistant

        def _check():
            with SessionLocal() as db:
                assistant = (
                    db.query(Assistant)
                    .filter(
                        Assistant.id == assistant_id,
                        Assistant.deleted_at.is_(None),
                    )
                    .first()
                )

                if not assistant:
                    raise HTTPException(status_code=404, detail="Assistant not found.")

                # Protected assistants are accessible only through the owning
                # user's protected service credential. Sharing never applies.
                if assistant.is_protected:
                    if not is_protected_key or assistant.owner_id != user_id:
                        raise HTTPException(
                            status_code=404, detail="Assistant not found."
                        )
                    return

                is_owner = assistant.owner_id == user_id
                is_shared = any(u.id == user_id for u in assistant.users)

                if not is_owner and not is_shared:
                    LOG.warning(
                        "[ACCESS GUARD] User %s attempted inference against assistant %s owned by %s",
                        user_id,
                        assistant_id,
                        assistant.owner_id,
                    )
                    raise HTTPException(
                        status_code=403,
                        detail="You do not have access to this assistant.",
                    )

        await run_tracked_sync(_check)

    @staticmethod
    async def resolve_provider_key_for_inference(
        *,
        provider_key_id: str,
        user_id: str,
        provider: str,
    ) -> str:
        """Resolve a registered inference key natively, without an SDK round-trip."""
        from src.api.entities_api.services.provider_key_service import (
            ProviderKeyService,
        )

        return await run_tracked_sync(
            ProviderKeyService().resolve_for_inference,
            provider_key_id=provider_key_id,
            user_id=user_id,
            provider=provider,
        )

    # ------------------------------------------------------------------
    # Assistant
    # ------------------------------------------------------------------

    async def create_assistant(
        self,
        user_id: str,
        name: str,
        model: str = "gpt-oss-120b",
        description: str = "",
        instructions: str = "",
        tools: Optional[List] = None,
        tool_resources: Optional[Dict] = None,
        meta_data: Optional[Dict] = None,
        web_access: bool = False,
        deep_research: bool = False,
        engineer: bool = False,
        agent_mode: bool = False,
        decision_telemetry: bool = False,
        max_turns: int = 1,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        response_format: str = "text",
        max_tokens: Optional[int] = None,
    ) -> Any:
        """
        Create an assistant record via AssistantService, bypassing the HTTP SDK.
        """
        kwargs = {
            "name": name,
            "model": model,
            "description": description,
            "instructions": instructions,
            "tools": tools or [],
            "tool_resources": tool_resources or {},
            "meta_data": meta_data or {},
            "web_access": web_access,
            "deep_research": deep_research,
            "engineer": engineer,
            "agent_mode": agent_mode,
            "decision_telemetry": decision_telemetry,
            "max_turns": max_turns,
            "response_format": response_format,
        }

        if temperature is not None:
            kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p

        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        req = self.val_interface.AssistantCreate(**kwargs)
        return await run_tracked_sync(self.assistant_svc.create_assistant, req, user_id)

    async def retrieve_assistant(self, assistant_id: str) -> Any:
        return await run_tracked_sync(
            self.assistant_svc.retrieve_assistant_internal, assistant_id
        )

    async def delete_assistant(
        self,
        assistant_id: str,
        user_id: str,
        permanent: bool = False,
    ) -> None:
        return await run_tracked_sync(
            self.assistant_svc.delete_assistant,
            assistant_id,
            user_id,
            permanent,
        )

    # ------------------------------------------------------------------
    # File retrieval  (trusted internal path — no ownership check)
    # ------------------------------------------------------------------

    def get_file_as_base64_internal_sync(self, file_id: str) -> Optional[str]:
        """
        Synchronous internal file retrieval — returns a BASE64 string or None.

        Called by MessageService._hydrate_attachments which runs in a sync
        context inside get_formatted_messages_internal.

        FileService is lazy-imported here to avoid a circular import:
          NativeExecutionService → MessageService → NativeExecutionService

        Returns None (never raises) when the file is missing, expired, or the
        Samba download fails.  Callers should treat None as "skip this attachment".
        """
        # Lazy import: FileService → SambaClient → heavy deps; also avoids
        # the NativeExec → MessageService → NativeExec circular import chain.
        from src.api.entities_api.services.file_service import FileService

        try:
            with SessionLocal() as db:
                file_svc = FileService(db)
                return file_svc.get_file_as_base64_internal(file_id)
        except Exception as e:
            LOG.warning(
                "NativeExec ▸ get_file_as_base64_internal_sync: file_id=%s failed (%s).",
                file_id,
                str(e),
            )
            return None

    async def get_file_as_base64_internal(self, file_id: str) -> Optional[str]:
        """
        Async wrapper — use this from async orchestrator contexts.
        """
        return await run_tracked_sync(self.get_file_as_base64_internal_sync, file_id)

    # ------------------------------------------------------------------
    # Vector Store
    # ------------------------------------------------------------------

    async def get_vector_store(self, vector_store_id: str, *, owner_id: str) -> Any:
        """Fetch active store metadata only for the authenticated run owner."""
        if not isinstance(owner_id, str) or not owner_id.strip():
            return None

        def _fetch():
            with SessionLocal() as db:
                require_mutable_user(db, owner_id)
                store = db.execute(
                    select(VectorStore)
                    .where(
                        VectorStore.id == vector_store_id,
                        VectorStore.user_id == owner_id,
                        VectorStore.deleted_at.is_(None),
                        VectorStore.status == StatusEnum.active,
                    )
                    .with_for_update()
                ).scalar_one_or_none()
                return (
                    ValidationInterface.VectorStoreRead.model_validate(store)
                    if store is not None
                    else None
                )

        return await run_tracked_sync(_fetch)

    # ------------------------------------------------------------------
    # Action / Message Operations
    # ------------------------------------------------------------------

    @staticmethod
    def _coerce_function_args(function_args: Any) -> Dict[str, Any]:
        if function_args is None:
            return {}
        if isinstance(function_args, dict):
            return function_args
        if isinstance(function_args, str):
            try:
                parsed = json.loads(function_args)
                return parsed if isinstance(parsed, dict) else {"raw": function_args}
            except (json.JSONDecodeError, ValueError):
                return {"raw": function_args}
        return {"raw": str(function_args)}

    async def create_action(
        self,
        tool_name: str,
        run_id: str,
        tool_call_id: Optional[str] = None,
        function_args: Optional[Any] = None,
        decision: Optional[Dict] = None,
    ) -> Any:
        normalised_args = self._coerce_function_args(function_args)
        req = self.val_interface.ActionCreate(
            tool_name=tool_name,
            run_id=run_id,
            tool_call_id=tool_call_id,
            function_args=normalised_args,
            decision=decision,
        )
        return await run_tracked_sync(self.action_svc.create_action, req)

    async def update_action_status(
        self,
        action_id: str,
        status: str,
        *,
        result: Any = _RESULT_UNSET,
    ) -> Any:
        def _update():
            existing = self.action_svc.get_action(action_id)
            persisted_result = existing.result if result is _RESULT_UNSET else result

            req = self.val_interface.ActionUpdate(
                status=status,
                result=persisted_result,
            )
            return self.action_svc.update_action_status(action_id, req)

        return await run_tracked_sync(_update)

    async def create_run(
        self,
        assistant_id: str,
        thread_id: str,
        user_id: str,
        meta_data: Optional[Dict] = None,
        model: Optional[str] = None,
        *,
        trusted_metadata: bool = False,
    ) -> Any:
        import types

        req = types.SimpleNamespace(
            assistant_id=assistant_id,
            thread_id=thread_id,
            meta_data=meta_data or {},
            model=model,
            instructions=None,
            tools=None,
            temperature=None,
            top_p=None,
            tool_resources=None,
            parallel_tool_calls=True,
            response_format="text",
            truncation_strategy=None,
        )

        def _create():
            return self.run_svc.create_run(req, user_id=user_id)

        return await run_tracked_sync(_create)

    async def link_research_delegation(
        self,
        *,
        parent_run_id: str,
        child_run_id: str,
        parent_action_id: str,
        worker_assistant_id: str,
        worker_model: str,
    ) -> str:
        """Persist parent Action to child epoch and worker identity."""

        def _link() -> str:
            ledger = ExecutionLedgerService()
            with SessionLocal.begin() as db:
                parent_run = db.execute(
                    select(Run).where(Run.id == parent_run_id)
                ).scalar_one()
                child_run = db.execute(
                    select(Run).where(Run.id == child_run_id)
                ).scalar_one()

                if parent_run.user_id != child_run.user_id:
                    raise RuntimeError("Delegation Run ownership mismatch")

                parent_epoch = db.execute(
                    select(RunExecutionEpoch)
                    .where(RunExecutionEpoch.run_id == parent_run_id)
                    .order_by(RunExecutionEpoch.epoch_number.desc())
                    .limit(1)
                ).scalar_one()

                child_epoch = ledger.reserve_epoch(
                    db,
                    run_id=child_run_id,
                    root_run_id=parent_epoch.root_run_id,
                )

                child_meta = child_run.meta_data or {}
                if (
                    child_meta.get("root_run_id") != parent_epoch.root_run_id
                    or child_meta.get("parent_run_id") != parent_run_id
                    or child_meta.get("parent_action_id") != parent_action_id
                    or child_epoch.root_run_id != parent_epoch.root_run_id
                ):
                    raise RuntimeError("Child Run has inconsistent delegation ancestry")

                initiator = db.execute(
                    select(ExecutionActor)
                    .where(
                        ExecutionActor.epoch_id == parent_epoch.id,
                        ExecutionActor.execution_role == "research_supervisor",
                    )
                    .order_by(ExecutionActor.reserved_at.desc())
                    .limit(1)
                ).scalar_one_or_none()

                worker_actor = ledger.reserve_actor(
                    db,
                    epoch_id=child_epoch.id,
                    slot="research_worker",
                    execution_role="research_worker",
                    ephemeral=True,
                )

                ledger.activate_actor(
                    db,
                    actor_id=worker_actor.id,
                    assistant_id=worker_assistant_id,
                    model=worker_model,
                )

                already_linked = db.execute(
                    select(RunDelegation.id).where(
                        RunDelegation.child_epoch_id == child_epoch.id
                    )
                ).scalar_one_or_none()

                edge = ledger.link_delegation(
                    db,
                    parent_epoch_id=parent_epoch.id,
                    child_epoch_id=child_epoch.id,
                    parent_action_id=parent_action_id,
                    initiating_actor_id=(
                        initiator.id if initiator is not None else None
                    ),
                )

                if already_linked is None:
                    ledger.append_event(
                        db,
                        epoch_id=parent_epoch.id,
                        actor_id=(initiator.id if initiator is not None else None),
                        event_type="delegation_linked",
                        action_id=parent_action_id,
                        details={
                            "delegation_id": edge.id,
                            "tool_name": "delegate_research_task",
                        },
                    )

                    ledger.append_event(
                        db,
                        epoch_id=child_epoch.id,
                        actor_id=worker_actor.id,
                        event_type="research_worker_assigned",
                        details={"status": "active"},
                    )

                return edge.id

        return await run_tracked_sync(_link)

    async def retire_research_worker_actor(
        self,
        *,
        child_run_id: str,
    ) -> None:
        """Retire worker identity only after its Run is terminal."""

        def _retire() -> None:
            ledger = ExecutionLedgerService()
            with SessionLocal.begin() as db:
                child = db.execute(
                    select(Run).where(Run.id == child_run_id)
                ).scalar_one()

                state = (
                    child.status.value
                    if hasattr(child.status, "value")
                    else str(child.status)
                )

                if state not in {"completed", "failed", "cancelled", "expired"}:
                    raise RuntimeError("Cannot retire a nonterminal research worker")

                epoch = db.execute(
                    select(RunExecutionEpoch)
                    .where(RunExecutionEpoch.run_id == child_run_id)
                    .order_by(RunExecutionEpoch.epoch_number.desc())
                    .limit(1)
                ).scalar_one()

                actor = db.execute(
                    select(ExecutionActor).where(
                        ExecutionActor.epoch_id == epoch.id,
                        ExecutionActor.slot == "research_worker",
                    )
                ).scalar_one_or_none()

                if actor is None:
                    raise RuntimeError("Missing durable research worker actor")

                if actor.state != "retired":
                    ledger.retire_actor(db, actor_id=actor.id)
                    ledger.append_event(
                        db,
                        epoch_id=epoch.id,
                        actor_id=actor.id,
                        event_type="research_worker_retired",
                        details={"status": state},
                    )

        await run_tracked_sync(_retire)

    async def retrieve_run(self, run_id: str) -> Any:
        return await run_tracked_sync(self.run_svc.retrieve_run, run_id)

    async def assert_execution_active(self, run_id: str) -> None:
        """Check durable lineage, never caller-supplied root metadata."""

        def check():
            with SessionLocal() as db:
                run = db.get(Run, run_id)
                epoch = db.execute(
                    select(RunExecutionEpoch)
                    .where(RunExecutionEpoch.run_id == run_id)
                    .order_by(RunExecutionEpoch.epoch_number.desc())
                    .limit(1)
                ).scalar_one_or_none()
                root = db.get(Run, epoch.root_run_id) if epoch else run
                return bool(
                    run
                    and root
                    and run.user_id == root.user_id
                    and str(getattr(run.status, "value", run.status))
                    not in {"cancelled", "failed", "expired", "completed"}
                    and str(getattr(root.status, "value", root.status))
                    not in {"cancelled", "failed", "expired", "completed"}
                )

        if not await run_tracked_sync(check):
            raise asyncio.CancelledError("Execution or root is terminal")

    async def cancel_execution_tree(self, run_id: str) -> None:
        """Cancel this Run and ledger-linked descendants; never cancel ancestors."""

        def cancel():
            with SessionLocal.begin() as db:
                origin = db.get(Run, run_id)
                if origin is None:
                    return
                epoch = db.execute(
                    select(RunExecutionEpoch)
                    .where(RunExecutionEpoch.run_id == run_id)
                    .order_by(RunExecutionEpoch.epoch_number.desc())
                    .limit(1)
                ).scalar_one_or_none()
                ids = {run_id}
                if epoch and epoch.root_run_id == run_id:
                    ids.update(
                        db.execute(
                            select(RunExecutionEpoch.run_id).where(
                                RunExecutionEpoch.root_run_id == run_id,
                                RunExecutionEpoch.owner_user_id == origin.user_id,
                            )
                        ).scalars()
                    )
                for rid in sorted(ids):
                    run = db.execute(
                        select(Run)
                        .where(Run.id == rid)
                        .execution_options(populate_existing=True)
                        .with_for_update()
                    ).scalar_one()
                    if run.user_id != origin.user_id:
                        raise RuntimeError("Execution ownership mismatch")
                    if str(getattr(run.status, "value", run.status)) not in {
                        "completed",
                        "failed",
                        "cancelled",
                        "expired",
                    }:
                        self.run_svc._transition_with_artifact_recovery(
                            db, run, StatusEnum.cancelled
                        )

        await run_tracked_sync(cancel)

    async def research_control(
        self,
        run_id: str,
        *,
        operation="state",
        tool_name="",
        arguments=None,
        call_id=None,
        url=None,
        success=False,
    ):
        """Atomic tree budgets in the existing ledger, serialized by the root Run.

        Only digests and machine-readable facts enter the ledger. Source text,
        URLs, prompts and credentials remain in their existing scoped stores.
        """

        def transact():
            ledger = ExecutionLedgerService()
            with SessionLocal.begin() as db:
                epoch = db.execute(
                    select(RunExecutionEpoch)
                    .where(RunExecutionEpoch.run_id == run_id)
                    .order_by(RunExecutionEpoch.epoch_number.desc())
                    .limit(1)
                ).scalar_one()
                ledger._require_admissible_owner(db, epoch.owner_user_id)
                root = db.execute(
                    select(Run).where(Run.id == epoch.root_run_id).with_for_update()
                ).scalar_one()
                run = db.get(Run, run_id)
                if root.user_id != run.user_id or root.user_id != epoch.owner_user_id:
                    raise RuntimeError("Research lineage ownership mismatch")
                if any(
                    str(getattr(r.status, "value", r.status))
                    in {"cancelled", "failed", "expired", "completed"}
                    for r in (run, root)
                ):
                    return {"cancelled": True}
                root_epoch = db.execute(
                    select(RunExecutionEpoch)
                    .where(RunExecutionEpoch.run_id == root.id)
                    .order_by(RunExecutionEpoch.epoch_number.desc())
                    .limit(1)
                ).scalar_one()
                rows = list(
                    db.execute(
                        select(ExecutionEvent)
                        .where(
                            ExecutionEvent.epoch_id == root_epoch.id,
                            ExecutionEvent.event_type.in_(
                                (
                                    "research_tool_admitted",
                                    "research_retrieval",
                                    "research_synthesis",
                                )
                            ),
                        )
                        .order_by(ExecutionEvent.id)
                    ).scalars()
                )
                tools = [e for e in rows if e.event_type == "research_tool_admitted"]
                retrievals = [e for e in rows if e.event_type == "research_retrieval"]
                deadline = float(root_epoch.created_at) + 300
                reason = None
                if time.time() >= deadline:
                    reason = "deadline"
                elif len(tools) >= 80:
                    reason = "tool_budget"
                elif len(retrievals) >= 3 and all(
                    e.details.get("status") == "failed" for e in retrievals[-3:]
                ):
                    reason = "unproductive_retrievals"
                elif any(
                    e.event_type == "research_synthesis"
                    and e.details.get("checkpoint_id") == run_id
                    for e in rows
                ):
                    reason = "synthesis"
                result = {
                    "cancelled": False,
                    "closed": bool(reason),
                    "reason": reason,
                    "deadline": deadline,
                    "hard_deadline": deadline + (210 if run_id == root.id else 90),
                    "evidence": [
                        e.evidence_sha256
                        for e in retrievals
                        if e.details.get("status") == "success"
                    ],
                }
                if operation == "synthesis":
                    if not any(
                        e.event_type == "research_synthesis"
                        and e.details.get("checkpoint_id") == run_id
                        for e in rows
                    ):
                        ledger.append_event(
                            db,
                            epoch_id=root_epoch.id,
                            event_type="research_synthesis",
                            details={"checkpoint_id": run_id},
                        )
                elif operation == "tool":
                    args = arguments or {}
                    digest = hashlib.sha256(
                        json.dumps([tool_name, args], sort_keys=True).encode()
                    ).hexdigest()
                    if (
                        tool_name == "delegate_research_task"
                        and sum(e.details.get("tool_name") == tool_name for e in tools)
                        >= 5
                    ):
                        reason = "delegation_budget"
                    if sum(e.evidence_sha256 == digest for e in tools) >= 3:
                        reason = "retry_budget"
                    target = args.get("url")
                    if tool_name == "read_web_page" and isinstance(target, str):
                        target_hash = hashlib.sha256(
                            urldefrag(target)[0].encode()
                        ).hexdigest()
                        if any(
                            e.evidence_sha256 == target_hash
                            and e.details.get("status") == "failed"
                            for e in retrievals
                        ):
                            reason = "inaccessible_url"
                    result["allowed"] = not bool(reason)
                    result["reason"] = reason
                    if not reason:
                        ledger.append_event(
                            db,
                            epoch_id=root_epoch.id,
                            event_type="research_tool_admitted",
                            tool_call_id=call_id,
                            evidence_sha256=digest,
                            details={"tool_name": tool_name, "checkpoint_id": run_id},
                        )
                elif operation == "retrieval":
                    ledger.append_event(
                        db,
                        epoch_id=root_epoch.id,
                        event_type="research_retrieval",
                        evidence_sha256=hashlib.sha256(
                            urldefrag(url)[0].encode()
                        ).hexdigest(),
                        details={
                            "status": "success" if success else "failed",
                            "checkpoint_id": run_id,
                        },
                    )
                return result

        result = await run_tracked_sync(transact)
        if result.get("cancelled"):
            raise asyncio.CancelledError("Research execution is terminal")
        return result

    async def create_thread(self, user_id: str) -> Any:
        import types

        req = types.SimpleNamespace(participant_ids=[user_id], meta_data=None)
        return await run_tracked_sync(self.thread_svc.create_thread, req, user_id)

    async def create_message(
        self,
        thread_id: str,
        assistant_id: str,
        content: str,
        role: str = "user",
    ) -> Any:
        req = self.val_interface.MessageCreate(
            thread_id=thread_id,
            assistant_id=assistant_id,
            content=content,
            role=role,
        )
        return await run_tracked_sync(self.message_svc.create_message_internal, req)

    async def delete_thread(self, thread_id: str, user_id: str) -> Any:
        return await run_tracked_sync(self.thread_svc.delete_thread, thread_id, user_id)

    # ------------------------------------------------------------------
    # Message history — three distinct paths, use the right one
    # ------------------------------------------------------------------

    async def get_raw_messages(self, thread_id: str) -> list:
        """
        Fetch LEAN message history — plain text content with attachment
        file_id refs preserved as a sibling "attachments" key.

        FOR CACHE USE ONLY — MessageCache async cold-load path calls this.
        Output shape for image messages:
            {"role": "user", "content": "...", "attachments": [{"type": "image", "file_id": "..."}]}

        Never pass this output directly to the LLM — call hydrate_messages() first.
        """
        return await run_tracked_sync(
            self.message_svc.get_raw_messages_internal, thread_id
        )

    async def get_formatted_messages(self, thread_id: str) -> list:
        """
        Fetch fully hydrated messages — image attachments resolved to base64
        Qwen content arrays at call time.

        FOR ORCHESTRATOR / LLM USE ONLY.
        Do NOT use this to populate Redis — use get_raw_messages() instead.
        """
        return await run_tracked_sync(
            self.message_svc.get_formatted_messages_internal, thread_id
        )

    async def hydrate_messages(self, msgs: list) -> list:
        """
        Resolve image attachments in a list of lean cache messages to base64
        Qwen content arrays, in-place.

        Called by ContextMixin._set_up_context_window() just before LLM
        dispatch on the normal (non-force-refresh) hot cache path.

        Messages without attachments pass through unchanged.
        Expired files are silently skipped — if all attachments on a message
        expire, its content remains the original plain string.

        Input (from Redis / cache):
            [
                {"role": "user", "content": "hello"},
                {"role": "user", "content": "look at these", "attachments": [{"type": "image", "file_id": "file_xxx"}]},
            ]

        Output (ready for LLM):
            [
                {"role": "user", "content": "hello"},
                {"role": "user", "content": [
                    {"type": "text",  "text":  "look at these"},
                    {"type": "image", "image": "data:image/jpeg;base64,..."},
                ]},
            ]
        """
        from src.api.entities_api.db.database import SessionLocal
        from src.api.entities_api.services.file_service import FileService
        from src.api.entities_api.services.message_service import _detect_mime_from_b64

        def _do_hydrate(msgs):
            hydrated = []
            with SessionLocal() as db:
                file_svc = FileService(db)

                for msg in msgs:
                    attachments = msg.get("attachments") or []
                    image_attachments = [
                        a for a in attachments if a.get("type") == "image"
                    ]

                    if not image_attachments:
                        # No images — pass through, strip attachments key if present
                        clean = {k: v for k, v in msg.items() if k != "attachments"}
                        hydrated.append(clean)
                        continue

                    content_blocks = [{"type": "text", "text": msg.get("content", "")}]
                    resolved = 0

                    for attachment in image_attachments:
                        file_id = attachment.get("file_id")
                        if not file_id:
                            continue

                        b64 = file_svc.get_file_as_base64_internal(file_id)
                        if b64 is None:
                            LOG.warning(
                                "hydrate_messages: file_id=%s expired or missing, skipping.",
                                file_id,
                            )
                            continue

                        mime = _detect_mime_from_b64(b64)
                        content_blocks.append(
                            {"type": "image", "image": f"data:{mime};base64,{b64}"}
                        )
                        resolved += 1

                    if resolved == 0:
                        # All expired — keep plain text, drop attachments key
                        LOG.warning(
                            "hydrate_messages: all attachments expired for a message, using plain text."
                        )
                        clean = {k: v for k, v in msg.items() if k != "attachments"}
                        hydrated.append(clean)
                    else:
                        hydrated.append(
                            {"role": msg["role"], "content": content_blocks}
                        )

            return hydrated

        return await run_tracked_sync(_do_hydrate, msgs)

    async def submit_tool_output(
        self,
        thread_id: str,
        assistant_id: str,
        tool_call_id: Optional[str],
        content: str,
        action_id: Optional[str] = None,
        is_error: bool = False,
        *,
        web_media: Optional[Dict[str, Any]] = None,
    ) -> Any:
        metadata = {"action_id": action_id, "is_error": is_error}
        if web_media is not None:
            if is_error or not action_id or not tool_call_id:
                raise ValueError("Media requires a successful correlated tool action")
            metadata["web_media"] = web_media
        msg_req = self.val_interface.MessageCreate(
            thread_id=thread_id,
            assistant_id=assistant_id,
            role="tool",
            content=content,
            tool_call_id=tool_call_id,
            meta_data=metadata,
        )
        result = await run_tracked_sync(
            self.message_svc.submit_tool_output_internal, msg_req
        )

        # Push to Redis so next turn's context build sees this tool message.
        try:
            from src.api.entities_api.cache.message_cache import get_sync_message_cache

            cache = get_sync_message_cache()
            await run_tracked_sync(
                cache.append_message_sync,
                thread_id,
                {"role": "tool", "content": content, "tool_call_id": tool_call_id},
            )
        except Exception as exc:
            LOG.warning("Failed to append tool message to cache: %s", exc)

        return result

    async def submit_failed_tool_execution(
        self,
        tool_name: str,
        run_id: str,
        thread_id: str,
        assistant_id: str,
        tool_call_id: Optional[str],
        error_message: str,
        function_args: Optional[Any] = None,
        decision: Optional[Dict] = None,
    ) -> None:
        action_id = None
        try:
            action = await self.create_action(
                tool_name=tool_name,
                run_id=run_id,
                tool_call_id=tool_call_id,
                function_args=function_args,
                decision=decision,
            )
            action_id = action.id
            await self.update_action_status(action_id, StatusEnum.failed.value)
        except Exception as e:
            LOG.error(
                f"NativeExec ▸ Failed to create/update failure action for {tool_name}: {e}"
            )

        await self.submit_tool_output(
            thread_id=thread_id,
            assistant_id=assistant_id,
            tool_call_id=tool_call_id,
            content=error_message,
            action_id=action_id,
            is_error=True,
        )

    async def update_run_status(self, run_id: str, new_status: str) -> Any:
        return await run_tracked_sync(
            self.run_svc.update_run_status, run_id, new_status
        )

    async def update_run_fields(self, run_id: str, **fields) -> Any:
        return await run_tracked_sync(self.run_svc.update_run_fields, run_id, **fields)

    async def save_assistant_message_chunk(
        self,
        thread_id: str,
        content: str,
        role: str,
        assistant_id: str,
        sender_id: str,
        is_last_chunk: bool = True,
        *,
        run_id: Optional[str] = None,
    ) -> Any:
        return await run_tracked_sync(
            self.message_svc.save_assistant_message_chunk,
            thread_id,
            content,
            role,
            assistant_id,
            sender_id,
            is_last_chunk,
            **({"run_id": run_id} if run_id is not None else {}),
        )

    # ------------------------------------------------------------------
    # Web Reader — native wrappers (no SDK, no HTTP round-trip)
    # ------------------------------------------------------------------

    async def read_url(self, url: str, force_refresh: bool = False) -> str:
        LOG.info(f"NativeExec ▸ read_url: {url} (force_refresh={force_refresh})")
        return await self.web_reader.read(url, force_refresh=force_refresh)

    async def get_web_favicon(self, url: str) -> Optional[str]:
        """Return cached web presentation metadata without network retrieval."""
        return await self.web_reader.get_favicon(url)

    async def scroll_url(self, url: str, page: int) -> str:
        LOG.info(f"NativeExec ▸ scroll_url: {url} page={page}")
        return await self.web_reader.scroll(url, page)

    async def search_url(self, url: str, query: str) -> str:
        LOG.info(f"NativeExec ▸ search_url: '{query}' in {url}")
        return await self.web_reader.search(url, query)

    async def serp_search(self, query: str) -> str:
        LOG.info(f"NativeExec ▸ serp_search: '{query}'")
        return await self.web_reader.perform_serp_search(query)

    async def reserve_execution_actor(
        self,
        *,
        run_id: str,
        slot: str,
        execution_role: str,
        ephemeral: bool = True,
    ) -> Dict[str, Any]:
        """Reserve a durable execution actor for a root Run."""

        def _reserve() -> Dict[str, Any]:
            ledger = ExecutionLedgerService()

            with SessionLocal.begin() as db:
                epoch = ledger.reserve_epoch(
                    db,
                    run_id=run_id,
                    root_run_id=run_id,
                )

                actor = ledger.reserve_actor(
                    db,
                    epoch_id=epoch.id,
                    slot=slot,
                    execution_role=execution_role,
                    ephemeral=ephemeral,
                )

                return {
                    "epoch": {
                        "id": epoch.id,
                        "run_id": epoch.run_id,
                        "root_run_id": epoch.root_run_id,
                        "state": epoch.state,
                    },
                    "actor": {
                        "id": actor.id,
                        "epoch_id": actor.epoch_id,
                        "slot": actor.slot,
                        "execution_role": actor.execution_role,
                        "state": actor.state,
                        "assistant_id_snapshot": actor.assistant_id_snapshot,
                        "model_snapshot": actor.model_snapshot,
                    },
                }

        return await run_tracked_sync(_reserve)

    async def activate_execution_actor(
        self,
        *,
        actor_id: str,
        assistant_id: str,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Attach the actual Assistant identity to a reserved actor."""

        def _activate() -> Dict[str, Any]:
            ledger = ExecutionLedgerService()

            with SessionLocal.begin() as db:
                actor = ledger.activate_actor(
                    db,
                    actor_id=actor_id,
                    assistant_id=assistant_id,
                    model=model,
                )

                return {
                    "id": actor.id,
                    "epoch_id": actor.epoch_id,
                    "state": actor.state,
                    "assistant_id_snapshot": actor.assistant_id_snapshot,
                    "model_snapshot": actor.model_snapshot,
                }

        return await run_tracked_sync(_activate)

    async def retire_execution_actor(
        self,
        *,
        actor_id: str,
    ) -> Dict[str, Any]:
        """Retire an actor while preserving its identity snapshot."""

        def _retire() -> Dict[str, Any]:
            ledger = ExecutionLedgerService()

            with SessionLocal.begin() as db:
                actor = ledger.retire_actor(
                    db,
                    actor_id=actor_id,
                )

                return {
                    "id": actor.id,
                    "epoch_id": actor.epoch_id,
                    "state": actor.state,
                    "assistant_id_snapshot": actor.assistant_id_snapshot,
                }

        return await run_tracked_sync(_retire)

    async def complete_execution_epoch(
        self,
        *,
        epoch_id: str,
        terminal_status: Optional[str] = None,
        status: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Complete an execution epoch using its canonical terminal state."""

        if terminal_status is not None and status is not None:
            if terminal_status != status:
                raise ValueError("Conflicting execution epoch statuses")

        outcome = terminal_status if terminal_status is not None else status

        if hasattr(outcome, "value"):
            outcome = outcome.value

        if outcome is None:
            raise ValueError("A terminal status is required")

        def _complete() -> Dict[str, Any]:
            ledger = ExecutionLedgerService()

            with SessionLocal.begin() as db:
                epoch = ledger.complete_epoch(
                    db,
                    epoch_id=epoch_id,
                    terminal_status=outcome,
                )

                return {
                    "id": epoch.id,
                    "run_id": epoch.run_id,
                    "root_run_id": epoch.root_run_id,
                    "state": epoch.state,
                    "terminal_status": epoch.terminal_status,
                }

        return await run_tracked_sync(_complete)
