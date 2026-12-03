# src/api/entities_api/orchestration/mixins/file_search_mixin.py
from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncGenerator, Dict, Optional

from projectdavid_common import ToolValidator
from projectdavid_common.validation import StatusEnum

from src.api.entities_api.services.ingestion.text_search import (
    TextSearch,
    query_text_store,
)
from src.api.entities_api.services.logging_service import LoggingUtility
from src.api.entities_api.services.request_activity import run_tracked_sync

# Server-side native DB manager
from src.api.entities_api.services.vector_runtime.vector_store_manager import (
    VectorStoreManager,
)

LOG = LoggingUtility()


class FileSearchMixin:
    """
    Drive the **file_search** tool-call asynchronously.
    """

    @staticmethod
    def _format_level2_search_error(error_content: str, query: str) -> str:
        return (
            f"File Search Result for '{query}': {error_content}\n\n"
            "Instructions: If no results were found, please try again with broader keywords, "
            "remove specific filters, or check if the document names provided in context exist. "
            "If this was a system error, you may attempt to retry once."
        )

    @staticmethod
    def _format_tool_resources_error(query: str) -> str:
        return (
            f"File Search Result for '{query}': Configuration Error — "
            "No vector stores are associated with this assistant.\n\n"
            "This means the assistant's 'tool_resources' field either missing, empty, "
            "or does not contain a valid 'file_search.vector_store_ids' list.\n\n"
            "Instructions: Inform the user that file search is currently unavailable because "
            "no document store has been linked to this assistant. They should upload files and "
            "attach a vector store to the assistant before retrying this operation."
        )

    async def _resolve_vector_store_ids(self, assistant_id: str) -> list[str]:
        try:
            config = await self.assistant_cache.retrieve(assistant_id)
            tool_resources: dict = config.get("tool_resources") or {}
            ids: list = tool_resources.get("file_search", {}).get(
                "vector_store_ids", []
            )
            return [vid for vid in ids if vid]
        except Exception as exc:
            LOG.error(
                "FileSearch ▸ Failed to resolve tool_resources for assistant %s: %s",
                assistant_id,
                exc,
            )
            return []

    async def handle_file_search(
        self,
        thread_id: str,
        run_id: str,
        assistant_id: str,
        arguments_dict: Dict[str, Any],
        tool_call_id: Optional[str] = None,
        decision: Optional[Dict] = None,
    ) -> AsyncGenerator[str, None]:
        ts_start = asyncio.get_event_loop().time()

        def emit(message: str, status: str = "running") -> str:
            payload = {
                "type": "file_search_status",
                "run_id": run_id,
                "origin_run_id": run_id,
                "tool": "file_search",
                "status": status,
                "message": message,
            }
            if tool_call_id is not None:
                payload["tool_call_id"] = tool_call_id
            return json.dumps(payload)

        # ---[L2] SHARED INPUT VALIDATION ---
        validator = ToolValidator()
        validator.schema_registry = {"file_search": ["query_text"]}

        validation_error = validator.validate_args("file_search", arguments_dict)

        if validation_error:
            LOG.warning(f"FileSearch ▸ Validation Failed: {validation_error}")
            error_msg = f"{validation_error}\nPlease provide a valid 'query_text' string for the search."

            await self._native_exec.submit_failed_tool_execution(
                tool_name="file_search",
                run_id=run_id,
                thread_id=thread_id,
                assistant_id=assistant_id,
                tool_call_id=tool_call_id,
                error_message=error_msg,
                function_args=arguments_dict,
                decision=decision,
            )
            return

        query_text: str = arguments_dict.get("query_text", "")

        # Capture the persisted run owner once, before concurrent retrieval.
        owner_id = getattr(self, "_run_user_id", None)
        if not isinstance(owner_id, str) or not owner_id.strip():
            await self._native_exec.submit_failed_tool_execution(
                tool_name="file_search",
                run_id=run_id,
                thread_id=thread_id,
                assistant_id=assistant_id,
                tool_call_id=tool_call_id,
                error_message="File search unavailable: missing run owner.",
                function_args=arguments_dict,
                decision=decision,
            )
            return

        # ---[L3] RESOLVE VECTOR STORES FROM tool_resources ---
        vector_store_ids = await self._resolve_vector_store_ids(assistant_id)

        if not vector_store_ids:
            LOG.error(
                "FileSearch ▸ No vector_store_ids found in tool_resources for assistant %s.",
                assistant_id,
            )
            await self._native_exec.submit_failed_tool_execution(
                tool_name="file_search",
                run_id=run_id,
                thread_id=thread_id,
                assistant_id=assistant_id,
                tool_call_id=tool_call_id,
                error_message=self._format_tool_resources_error(query_text),
                function_args=arguments_dict,
                decision=decision,
            )
            return

        # 1. Create Action Record Natively
        try:
            action = await self._native_exec.create_action(
                tool_name="file_search",
                run_id=run_id,
                tool_call_id=tool_call_id,
                function_args=arguments_dict,
                decision=decision,
            )
        except Exception as e:
            LOG.error(f"FileSearch ▸ Action creation failed for run {run_id}: {e}")
            return

        try:
            # 2. Search stores through the bounded native query service
            yield emit("Searching files...")
            LOG.info(
                "FileSearch ▸ Searching %d vector store(s) natively for run %s: %s",
                len(vector_store_ids),
                run_id,
                vector_store_ids,
            )

            vector_manager = VectorStoreManager()

            async def _search_one(
                vid: str,
            ) -> tuple[str, list | None, Exception | None]:
                try:
                    try:
                        top_k_val = int(arguments_dict.get("top_k", 5))
                    except (ValueError, TypeError):
                        top_k_val = 5

                    # The shared boundary authorizes the run owner, captures
                    # the physical store identity, encodes and rechecks publication.
                    data = TextSearch(
                        query_text=query_text,
                        top_k=top_k_val,
                        filters=arguments_dict.get("filters"),
                    )
                    raw_hits = await run_tracked_sync(
                        query_text_store,
                        vector_manager,
                        owner_id=owner_id,
                        store_id=vid,
                        data=data,
                    )

                    for h in raw_hits:
                        h["store_id"] = vid

                    return vid, raw_hits, None
                except Exception as exc:
                    return vid, None, exc

            # One encoder slot per worker. Do not fan out requests against
            # our own capacity, or search the same store twice.
            outcomes = [
                await _search_one(vid) for vid in dict.fromkeys(vector_store_ids)
            ]

            # 3. Aggregate results
            aggregated: list = []
            store_errors: list[str] = []

            for vid, results, exc in outcomes:
                if exc is not None:
                    LOG.error("FileSearch ▸ Store %s raised an exception: %s", vid, exc)
                    store_errors.append(f"Store '{vid}': {exc}")
                elif results:
                    aggregated.extend(results)

            # 4. Determine final outcome
            has_results = len(aggregated) > 0
            is_soft_failure = False

            if not has_results and not store_errors:
                is_soft_failure = True
                final_content = self._format_level2_search_error(
                    "No relevant document snippets found across all attached vector stores.",
                    query_text,
                )
                LOG.warning(
                    "FileSearch ▸ No results... Triggering self-correction turn."
                )

            elif not has_results and store_errors:
                is_soft_failure = True
                final_content = self._format_level2_search_error(
                    f"All vector store searches failed:\n{chr(10).join(store_errors)}",
                    query_text,
                )
                LOG.error("FileSearch ▸ All %d store(s) failed.", len(vector_store_ids))

            else:
                if store_errors:
                    LOG.warning(
                        "FileSearch ▸ Partial failure. Errors: %s", store_errors
                    )
                aggregated.sort(key=lambda x: x.get("score", 0), reverse=True)
                final_content = json.dumps(aggregated, indent=2)

            # 5. Native submit tool output
            await self._native_exec.submit_tool_output(
                thread_id=thread_id,
                assistant_id=assistant_id,
                tool_call_id=tool_call_id,
                content=final_content,
                action_id=action.id,
                is_error=is_soft_failure,
            )

            # 6. Mark Native Action Status
            status_val = (
                StatusEnum.failed.value
                if is_soft_failure
                else StatusEnum.completed.value
            )
            await self._native_exec.update_action_status(action.id, status_val)

            LOG.info(
                "[%s] file_search completed in %.2fs (action=%s, stores=%d, results=%d)",
                run_id,
                asyncio.get_event_loop().time() - ts_start,
                action.id,
                len(vector_store_ids),
                len(aggregated),
            )

            if not has_results and store_errors:
                yield emit("File search failed.", status="error")
            elif not has_results:
                yield emit("No relevant results found.", status="warning")
            elif store_errors:
                yield emit("File search partially completed.", status="warning")
            else:
                yield emit("File search complete.", status="success")

        except Exception as exc:
            LOG.error(
                "[%s] file_search HARD FAILURE action=%s exc=%s", run_id, action.id, exc
            )
            error_hint = self._format_level2_search_error(str(exc), query_text)

            try:
                await self._native_exec.update_action_status(
                    action.id, StatusEnum.failed.value
                )
                await self._native_exec.submit_tool_output(
                    thread_id=thread_id,
                    assistant_id=assistant_id,
                    tool_call_id=tool_call_id,
                    content=error_hint,
                    action_id=action.id,
                    is_error=True,
                )
            except Exception as inner:
                LOG.exception(
                    "[%s] Critical failure during error surfacing: %s", run_id, inner
                )
            yield emit("File search failed.", status="error")
