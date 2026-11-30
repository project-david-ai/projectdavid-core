# src/api/entities_api/workers/deepseek_worker.py
from __future__ import annotations

import asyncio
import json
import os
import queue as _queue_mod
import threading
import time
from abc import ABC, abstractmethod
from typing import Any, AsyncGenerator, Dict, Generator, List, Optional, Union

from dotenv import load_dotenv
from entities_api.cache.assistant_cache import AssistantCache
from entities_api.clients.delta_normalizer import DeltaNormalizer
from projectdavid import StreamEvent
from projectdavid_common.utilities.logging_service import LoggingUtility
from projectdavid_common.validation import StatusEnum

# --- DEPENDENCIES ---
from src.api.entities_api.clients.multimodal_utils import (
    is_multimodal,
    normalise_for_chat,
)
from src.api.entities_api.dependencies import get_redis_sync
from src.api.entities_api.orchestration.engine.orchestrator_core import (
    OrchestratorCore,
    StreamState,
)

# --- MIXINS ---
from src.api.entities_api.orchestration.mixins.provider_mixins import _ProviderMixins

load_dotenv()
LOG = LoggingUtility()


class DeepSeekBaseWorker(
    _ProviderMixins,
    OrchestratorCore,
    ABC,
):
    """
    Async Base for DeepSeek Providers.
    Migrated to Async-First Architecture.

    Vision support:
        Multimodal messages (hydrated image blocks) are automatically detected
        and normalised to the OpenAI image_url format before dispatch.

    Provider image limits:
        VISION_MAX_IMAGES controls how many images are passed per request.
        Default is None (unlimited). Subclasses override for providers with
        per-request image caps.

    """

    # Override in subclasses for providers with per-request image caps.
    # None = unlimited.
    VISION_MAX_IMAGES: Optional[int] = None

    # The recursive Core loop owns research answer persistence and completion.
    _core_owns_research_output = True

    # "legacy" = strip tool_call_id, pass {role: tool, content: ...}
    # "openai" = keep tool_call_id at message level (only use if a concrete
    #            DeepSeek variant is known to tolerate it — V3-0324 does NOT)
    TOOL_MESSAGE_FORMAT: str = "legacy"

    def __init__(
        self,
        *,
        assistant_id: str | None = None,
        thread_id: str | None = None,
        redis=None,
        base_url: str | None = None,
        api_key: str | None = None,
        delete_ephemeral_thread: bool = False,
        assistant_cache_service: Optional[AssistantCache] = None,
        **extra,
    ) -> None:
        super().__init__(**extra)

        self.api_key = api_key or extra.get("api_key")
        self.is_deep_research = None
        self._scratch_pad_thread = None
        self._batfish_owner_user_id: str | None = None

        self.is_engineer = None

        self._delete_ephemeral_thread = delete_ephemeral_thread or extra.get(
            "delete_ephemeral_thread"
        )
        self.ephemeral_supervisor_id = None

        self._research_worker_thread = None
        self._worker_thread = None

        self.redis = redis or get_redis_sync()

        if assistant_cache_service:
            self._assistant_cache = assistant_cache_service
        elif "assistant_cache" in extra and isinstance(
            extra["assistant_cache"], AssistantCache
        ):
            self._assistant_cache = extra["assistant_cache"]

        legacy_config = extra.get("assistant_config") or extra.get("assistant_cache")
        self.assistant_config: Dict[str, Any] = (
            legacy_config if isinstance(legacy_config, dict) else {}
        )

        self._david_client: Any = None
        self.assistant_id = assistant_id
        self.thread_id = thread_id
        self.base_url = base_url or os.getenv("BASE_URL")

        self.model_name = extra.get("model_name", "deepseek-ai/DeepSeek-V3")
        self.max_context_window = extra.get("max_context_window", 128000)
        self.threshold_percentage = extra.get("threshold_percentage", 0.8)

        self._current_tool_call_id: str | None = None
        self._pending_tool_payload: Optional[Dict[str, Any]] = None
        self._decision_payload: Optional[Dict[str, Any]] = None

        self.setup_services()

        if not hasattr(self, "get_function_call_state"):
            LOG.error("CRITICAL: ToolRoutingMixin failed to load.")
            self.get_function_call_state = lambda: None
            self.set_function_call_state = lambda x: None
            self.set_tool_response_state = lambda x: None

        LOG.debug("%s ready (assistant=%s)", self.__class__.__name__, assistant_id)

    @abstractmethod
    def _get_client_instance(self, api_key: str):
        pass

    @staticmethod
    def _normalise_dsml_calls(text: str) -> str:
        # Existing Rust routing, tool permissions and action lifecycle
        # remain authoritative.
        from src.api.entities_api.clients.dsml_tool_calls import normalise_dsml_calls

        return normalise_dsml_calls(text)

    @staticmethod
    def _merge_legacy_and_structured_calls(legacy, structured):
        """Keep the Rust parser's calls; recover additional normalized calls.

        The same logical call can arrive via both text and structured events.
        Match by name and arguments, one-to-one, retaining distinct calls.
        """
        from collections import Counter

        def signature(call):
            return (
                call["name"],
                json.dumps(
                    call.get("arguments", {}),
                    sort_keys=True,
                    ensure_ascii=False,
                ),
            )

        remaining = Counter(signature(call) for call in legacy)
        merged = list(legacy)
        for call in structured:
            key = signature(call)
            if remaining[key]:
                remaining[key] -= 1
            else:
                merged.append(call)
        return merged

    @staticmethod
    def _legacy_tool_message(calls):
        """Render recovered calls in the existing text-tool ABI, not OpenAI JSON."""
        return "\n".join(
            "<fc>"
            + json.dumps(
                {"name": call["name"], "arguments": call["arguments"]},
                ensure_ascii=False,
            )
            + "</fc>"
            for call in calls
        )

    async def stream(
        self,
        thread_id: str,
        message_id: str | None,
        run_id: str,
        assistant_id: str,
        model: Any,
        *,
        force_refresh: bool = False,
        stream_reasoning: bool = True,
        api_key: str | None = None,
        **kwargs,
    ) -> AsyncGenerator[Union[str, StreamEvent], None]:
        """
        Level 3 Agentic Stream (Native Mode):
        - Uses raw XML/Tag persistence to prevent Llama/DeepSeek persona breakage.
        - Maintains internal batching for parallel tool execution.
        """

        self._run_user_id = None
        self.ephemeral_supervisor_id = None
        self._scratch_pad_thread = None

        stop_event = self.start_cancellation_monitor(run_id)

        _original_assistant_id = assistant_id

        self._current_tool_call_id = None
        self._decision_payload = None
        self._tool_queue: List[Dict] = []

        state = StreamState()

        pre_mapped_model = model

        # Preserve the Project David runtime model exactly as requested.

        # Delegated research workers inherit this model unchanged.

        self._inference_model = pre_mapped_model
        try:
            if hasattr(self, "_get_model_map") and (
                mapped := self._get_model_map(model)
            ):
                model = mapped

            self.assistant_id = assistant_id
            await self._ensure_config_loaded()

            # ------------------------------------------------------------------
            # 3. ROLE FLAG EXTRACTION
            # ------------------------------------------------------------------
            self.is_deep_research = self.assistant_config.get("deep_research", False)
            self.is_engineer = self.assistant_config.get("is_engineer", False)

            agent_mode_setting = self.assistant_config.get("agent_mode", False)
            decision_telemetry = self.assistant_config.get("decision_telemetry", False)

            web_access_setting = self.assistant_config.get("web_access", False)

            raw_meta = self.assistant_config.get("meta_data", {})

            is_worker_val = raw_meta.get(
                "is_research_worker", raw_meta.get("research_worker_calling", False)
            )
            research_worker_setting = str(
                is_worker_val
            ).lower() == "true" or self.assistant_config.get(
                "is_research_worker", False
            )

            is_junior_val = raw_meta.get(
                "junior_engineer", raw_meta.get("junior_engineer_calling", False)
            )
            junior_engineer_setting = str(is_junior_val).lower() == "true"

            # ------------------------------------------------------------------
            # 4. ROLE CONFLICT RESOLUTION
            # ------------------------------------------------------------------
            if self.is_engineer:
                web_access_setting = False
                research_worker_setting = False
                junior_engineer_setting = False
                self.is_deep_research = False

            elif self.is_deep_research:
                web_access_setting = False
                research_worker_setting = False
                junior_engineer_setting = False
                # Same credential contract as Qwen, without persisting secrets.
                if not kwargs.get("project_david_api_key"):
                    raise RuntimeError(
                        "Deep Research requires the caller Project David API key."
                    )
                if not api_key:
                    raise RuntimeError(
                        "Deep Research requires the caller provider API key."
                    )

                await self._native_exec.update_run_fields(
                    run_id, meta_data={"delegated_model": pre_mapped_model}
                )

            elif research_worker_setting:
                web_access_setting = True
                junior_engineer_setting = False

            elif junior_engineer_setting:
                web_access_setting = False
                research_worker_setting = False

            LOG.critical(
                "██████[ROLE CONFIG] "
                "SeniorEngineer=%s | "
                "DeepResearch=%s | "
                "ResearchWorker=%s | "
                "JuniorEngineer=%s | "
                "WebAccess=%s ██████",
                self.is_engineer,
                self.is_deep_research,
                research_worker_setting,
                junior_engineer_setting,
                web_access_setting,
            )

            # ------------------------------------------------------------------
            # CAPTURE REAL USER ID
            # ------------------------------------------------------------------
            run_instructions = None
            try:
                run = await self._native_exec.retrieve_run(run_id)
                run_instructions = run.instructions
                self._run_user_id = run.user_id

                meta = run.meta_data or {}

                meta_owner = meta.get("batfish_owner_user_id")
                meta_scratchpad = meta.get("scratch_pad_thread")

                if self._batfish_owner_user_id is None:
                    self._batfish_owner_user_id = meta_owner or run.user_id

                if self._scratch_pad_thread is None and meta_scratchpad:
                    self._scratch_pad_thread = meta_scratchpad

                LOG.info(
                    "STREAM ▸ Captured run_user_id=%s | batfish_owner=%s | scratch_pad_thread=%s",
                    self._run_user_id,
                    self._batfish_owner_user_id,
                    self._scratch_pad_thread,
                )
            except Exception as e:
                self._run_user_id = None
                LOG.warning("STREAM ▸ Could not resolve run_user_id: %s", e)

            # ------------------------------------------------------------------
            # 5. IDENTITY SWAP & RELOAD
            # ------------------------------------------------------------------
            await self._handle_role_based_identity_swap(
                requested_model=pre_mapped_model
            )

            if self.assistant_id != _original_assistant_id:
                LOG.info(
                    f"Identity swapped from {_original_assistant_id} to {self.assistant_id}. Reloading config."
                )
                await self._ensure_config_loaded()

            # ------------------------------------------------------------------
            # SCRATCHPAD THREAD PINNING
            # ------------------------------------------------------------------
            if not self._scratch_pad_thread:
                self._scratch_pad_thread = thread_id

            LOG.info(
                "STREAM ▸ Scratchpad thread pinned to: %s", self._scratch_pad_thread
            )

            # ------------------------------------------------------------------
            # 6. CONTEXT WINDOW CONSTRUCTION
            # ------------------------------------------------------------------
            ctx = await self._set_up_context_window(
                assistant_id=self.assistant_id,
                thread_id=thread_id,
                # Use the persisted Run snapshot without mutating the assistant cache.
                run_instructions=(
                    run_instructions
                    if self.assistant_id == _original_assistant_id
                    else None
                ),
                trunk=True,
                force_refresh=force_refresh,
                agent_mode=agent_mode_setting,
                decision_telemetry=decision_telemetry,
                web_access=web_access_setting,
                deep_research=self.is_deep_research,
                engineer=self.is_engineer,
                research_worker=research_worker_setting,
                junior_engineer=junior_engineer_setting,
            )

            if not api_key:
                yield json.dumps({"type": "error", "content": "Missing API key."})
                return

            yield json.dumps({"type": "status", "status": "started", "run_id": run_id})

            client = self._get_client_instance(api_key=api_key)

            # ------------------------------------------------------------------
            # 7. MULTIMODAL NORMALISATION
            # Hydrated image blocks arrive as {"type": "image", "image": "data:..."}
            # (internal format from NativeExecutionService.hydrate_messages).
            # All OpenAI-compatible providers require
            # {"type": "image_url", "image_url": {"url": "data:..."}} instead.
            # Plain text contexts pass through this block untouched.
            # ------------------------------------------------------------------
            if is_multimodal(ctx):
                LOG.info(
                    "DeepSeekBaseWorker ▸ multimodal context detected — normalising to OpenAI "
                    "image_url format (max_images=%s).",
                    self.VISION_MAX_IMAGES,
                )
                ctx = normalise_for_chat(ctx, max_images=self.VISION_MAX_IMAGES)

            # ------------------------------------------------------------------
            # 7b. TOOL MESSAGE FORMAT NORMALISATION
            # DeepSeek-V3-0324 cannot parse OpenAI-style tool messages with
            # `tool_call_id` at the message level — the Turn 2 (post-tool)
            # response is empty when this field is present. The DB-level
            # canonical shape includes tool_call_id (see MessageService
            # ._format_messages_from_db) because that shape is what Llama
            # and OpenAI-compatible models expect. For DeepSeek we strip
            # the field right before wire dispatch. Llama keeps it.
            # ------------------------------------------------------------------

            if self.TOOL_MESSAGE_FORMAT == "legacy":
                rewritten = 0
                for msg in ctx:
                    if msg.get("role") == "tool":
                        content = msg.get("content", "")
                        msg["role"] = "user"
                        msg["content"] = f"Tool output:\n{content}"
                        msg.pop("tool_call_id", None)
                        msg.pop("name", None)
                        rewritten += 1
                if rewritten:
                    LOG.info(
                        "DeepSeekBaseWorker ▸ rewrote %d tool message(s) to user role.",
                        rewritten,
                    )

            # ------------------------------------------------------------------
            # 8. THE STREAM LOOP
            # ------------------------------------------------------------------
            _max_tokens = self.assistant_config.get("max_tokens", None)
            _temperature = self.assistant_config.get(
                "temperature", kwargs.get("temperature", 0.6)
            )
            _top_p = self.assistant_config.get("top_p", None)

            LOG.info(
                "INFERENCE PARAMS ▸ max_tokens=%s | temperature=%s | top_p=%s",
                _max_tokens,
                _temperature,
                _top_p,
            )

            raw_stream = client.stream_chat_completion(
                messages=ctx,
                model=model,
                **({"max_tokens": _max_tokens} if _max_tokens is not None else {}),
                **({"top_p": _top_p} if _top_p is not None else {}),
                temperature=_temperature,
                stream=True,
            )

            structured_tool_calls = []
            async for chunk in self._provider_deltas(raw_stream, run_id):
                if stop_event.is_set():
                    raise asyncio.CancelledError()

                if chunk.get("type") == "tool_call" and isinstance(
                    chunk.get("content"), dict
                ):
                    structured_tool_calls.append(chunk["content"])

                self._update_stream_state(chunk, state)

                ctype = chunk.get("type")
                if ctype == "call_arguments":
                    continue

                yield json.dumps(chunk)

            # Cleanup open tags
            if state.current_block == "fc":
                state.accumulated += "</fc>"
            elif state.current_block == "think":
                state.accumulated += "</think>"
            elif state.current_block == "plan":
                state.accumulated += "</plan>"

            # ------------------------------------------------------------------
            # 9. POST-STREAM PROCESSING
            # ------------------------------------------------------------------
            if state.decision_buffer:
                try:
                    self._decision_payload = json.loads(state.decision_buffer.strip())
                except Exception:
                    pass

            yield json.dumps(
                {"type": "status", "status": "processing", "run_id": run_id}
            )

            # DeepSeek V4.1 may emit DSML calls as text rather than native
            # provider tool_calls; convert only complete calls to the existing
            # <fc> ABI so routing and legacy split-save remain unchanged.
            state.accumulated = self._normalise_dsml_calls(state.accumulated)
            # Restore the original parser as the primary path. Structured
            # events are recovery input, not a reason to skip legacy parsing.
            legacy_calls = self.parse_and_set_function_calls(
                state.accumulated, state.assistant_reply
            )
            structured_calls = self.normalize_structured_function_calls(
                structured_tool_calls
            )
            tool_calls_batch = self._merge_legacy_and_structured_calls(
                legacy_calls, structured_calls
            )
            if tool_calls_batch:
                self.set_function_call_state(tool_calls_batch)
                self.set_tool_response_state(True)
            LOG.info(
                "RESEARCH_PARSE run=%s legacy=%d structured=%d dispatched=%d",
                run_id,
                len(legacy_calls),
                len(structured_calls),
                len(tool_calls_batch),
            )

            message_to_save = state.accumulated
            final_status = StatusEnum.completed.value

            if tool_calls_batch:
                self._tool_queue = tool_calls_batch
                if self.TOOL_MESSAGE_FORMAT == "legacy":
                    # Preserve main's raw history for legacy calls. If the
                    # structured path recovered extra calls, reconstruct valid
                    # text protocol rather than saving incomplete wire fragments.
                    if len(tool_calls_batch) != len(legacy_calls):
                        message_to_save = self._legacy_tool_message(tool_calls_batch)
                else:
                    message_to_save = json.dumps(
                        self._build_tool_structure(tool_calls_batch)
                    )
                final_status = StatusEnum.pending_action.value
                LOG.info(
                    f"🚀[L3 NATIVE MODE] Turn 1 Batch size: {len(tool_calls_batch)}"
                )

            # ------------------------------------------------------------------
            # 9b. SPLIT-SAVE — separate chat prose from <fc> tool-call block.
            # When the model is chatty before emitting <fc>, persist the prose
            # as one assistant message and the <fc> as a second assistant
            # message. This gives the tool response a clean turn to anchor to
            # on the next turn and keeps the chat history readable.
            # ------------------------------------------------------------------
            defer_research_final = bool(
                getattr(self, "_research_output_role", None) and not tool_calls_batch
            )
            if message_to_save and not defer_research_final:
                fc_start = message_to_save.find("<fc>")

                if tool_calls_batch and fc_start > 0:
                    prose_part = message_to_save[:fc_start].strip()
                    fc_part = message_to_save[fc_start:].strip()

                    if prose_part:
                        LOG.info(
                            "SPLIT-SAVE ▸ prose=%d chars | fc=%d chars",
                            len(prose_part),
                            len(fc_part),
                        )
                        await self.finalize_conversation(
                            prose_part, thread_id, self.assistant_id, run_id
                        )

                    if fc_part:
                        await self.finalize_conversation(
                            fc_part, thread_id, self.assistant_id, run_id
                        )
                else:
                    # Either no tool call, or <fc> is at the start — save as one message
                    await self.finalize_conversation(
                        message_to_save, thread_id, self.assistant_id, run_id
                    )

            if not defer_research_final:
                await self._native_exec.update_run_status(run_id, final_status)

            if not tool_calls_batch and not defer_research_final:
                yield json.dumps(
                    {"type": "status", "status": "complete", "run_id": run_id}
                )

        except Exception as exc:
            LOG.error(f"DEBUG: Stream Exception: {exc}")
            if getattr(self, "_research_output_role", None):
                raise
            yield json.dumps(
                {"type": "error", "content": f"Stream error: {exc}", "run_id": run_id}
            )

        finally:
            stop_event.set()

    def stream_sync(
        self,
        thread_id: str,
        message_id: str | None,
        run_id: str,
        assistant_id: str,
        model: Any,
        *,
        force_refresh: bool = False,
        stream_reasoning: bool = True,
        api_key: str | None = None,
        **kwargs,
    ) -> Generator[str, None, None]:
        """
        Synchronous wrapper around the async stream() method.

        Supports two calling contexts:

          A) No running event loop (standard sync caller, CLI, Celery worker, test):
             Creates a dedicated event loop, drives the async generator to completion,
             then tears it down cleanly. Zero thread overhead.

          B) Running event loop already exists (sync function called from within a
             thread that shares a loop with async code):
             Spins up a fresh event loop in a background thread and uses a Queue to
             ferry yielded values back to the calling thread, keeping the two loops
             fully isolated.

        Yields the same JSON-serialised strings as stream().
        """
        kwargs.update(
            force_refresh=force_refresh,
            stream_reasoning=stream_reasoning,
            api_key=api_key,
        )

        # ------------------------------------------------------------------
        # Path A — no running loop in this thread
        # ------------------------------------------------------------------
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                agen = self.stream(
                    thread_id, message_id, run_id, assistant_id, model, **kwargs
                )
                while True:
                    try:
                        yield loop.run_until_complete(agen.__anext__())
                    except StopAsyncIteration:
                        break
            finally:
                try:
                    loop.run_until_complete(loop.shutdown_asyncgens())
                except Exception:
                    pass
                loop.close()
                asyncio.set_event_loop(None)
            return

        # ------------------------------------------------------------------
        # Path B — a loop is already running; isolate in a background thread
        # ------------------------------------------------------------------
        _SENTINEL = object()
        queue_ref: list = []

        def _run_in_thread() -> None:
            """Owns its own loop; pushes items onto a thread-safe queue."""
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            q: _queue_mod.Queue = _queue_mod.Queue()
            queue_ref.append(q)

            async def _drain() -> None:
                agen = self.stream(
                    thread_id, message_id, run_id, assistant_id, model, **kwargs
                )
                try:
                    async for item in agen:
                        q.put(item)
                finally:
                    q.put(_SENTINEL)

            try:
                new_loop.run_until_complete(_drain())
            finally:
                try:
                    new_loop.run_until_complete(new_loop.shutdown_asyncgens())
                except Exception:
                    pass
                new_loop.close()

        t = threading.Thread(target=_run_in_thread, daemon=True)
        t.start()

        while not queue_ref:
            time.sleep(0.001)

        q = queue_ref[0]
        while True:
            item = q.get()
            if item is _SENTINEL:
                break
            yield item

        t.join()
