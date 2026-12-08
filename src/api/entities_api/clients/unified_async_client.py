import asyncio
import hashlib
import hmac
import json
import logging
import os
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx
from anyio import CancelScope
from anyio.lowlevel import checkpoint

# Use one import identity across the legacy and src.api package paths.
from entities_api.clients.inference_accounting_context import current_accounting_scope

from .inference_usage import InferenceAttemptMeter

# ------------------------------------------------------------------
# GLOBAL CLIENT CACHE (Critical for Performance)
# ------------------------------------------------------------------
# Process-local HMAC prevents credential suffix collisions without storing
# plaintext credentials in cache keys. Never log the cache key.
_CLIENT_CACHE_SECRET = os.urandom(32)
_ACTIVE_CLIENTS: Dict[tuple[str, str], "AsyncUnifiedInferenceClient"] = {}


class AsyncUnifiedInferenceClient:
    """
    A generic, asynchronous client for OpenAI-compatible inference providers.
    Designed for long-lived connection pooling.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        timeout: int = 600,
        enable_chunk_logging: bool = False,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.enable_chunk_logging = enable_chunk_logging

        # ---------------------------------------------------------
        # FILE-LEVEL LOGGING SETUP (DEBUGGING)
        # ---------------------------------------------------------
        if self.enable_chunk_logging:
            log_file = os.path.abspath("unified_inference_debug.log")
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s - %(levelname)s - %(message)s",
                handlers=[
                    logging.FileHandler(log_file, mode="a", encoding="utf-8"),
                    logging.StreamHandler(),
                ],
                force=True,
            )
            self.file_logger = logging.getLogger("UnifiedLocalLogger")
            self.file_logger.setLevel(logging.INFO)
        else:
            self.file_logger = None

        # ---------------------------------------------------------
        # HTTPX CLIENT (The Connection Pool)
        # ---------------------------------------------------------
        self.client = httpx.AsyncClient(
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            # LIMITS: Allow high concurrency
            limits=httpx.Limits(max_keepalive_connections=20, max_connections=100),
            # HTTP/2: Disabled to prevent buffering issues with some LLM providers
            http2=False,
        )

    async def stream_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.1,
        *,
        usage_meter: Optional[InferenceAttemptMeter] = None,
        **kwargs,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        scope = current_accounting_scope()
        if scope is not None and scope.closed:
            raise RuntimeError("Inference accounting scope is closed")
        if scope is not None and usage_meter is None:
            usage_meter = InferenceAttemptMeter()

        raw = self._stream_chat_completion(
            messages,
            model,
            tools,
            temperature,
            usage_meter=usage_meter,
            accounting_scope=scope,
            **kwargs,
        )
        if scope is not None:
            scope.track(raw)
        try:
            async for frame in raw:
                yield frame
        finally:
            try:
                with CancelScope(shield=True):
                    await raw.aclose()
            finally:
                if scope is not None:
                    scope.discard(raw)

    async def _stream_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        tools: Optional[List[Dict[str, Any]]],
        temperature: float,
        *,
        usage_meter: Optional[InferenceAttemptMeter],
        accounting_scope,
        **kwargs,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        url = f"{self.base_url}/chat/completions"

        payload = {
            "messages": messages,
            "model": model,
            "temperature": temperature,
            "stream": True,
            **kwargs,
        }

        if tools:
            payload["tools"] = tools
            if "tool_choice" not in payload:
                payload["tool_choice"] = "auto"

        if self.enable_chunk_logging:
            self.file_logger.info(f"START STREAM: {model} -> {url}")

        chunk_count = 0
        malformed_frame = False
        sse_done = False
        provider_error = False
        status = "incomplete"
        if usage_meter is not None:
            usage_meter.begin(model)

        claimed = False
        try:
            if accounting_scope is not None and accounting_scope.durability is not None:
                interrupted = await accounting_scope.claim(usage_meter)
                claimed = True
                if interrupted:
                    raise asyncio.CancelledError
                # A cancellation deferred during the committed claim must be
                # observed before sending anything to the provider.
                await checkpoint()
            # Context manager ensures request cleanup, but keeps connection open in pool
            async with self.client.stream("POST", url, json=payload) as response:
                if response.status_code != 200:
                    error_content = await response.aread()
                    err_msg = f"Error {response.status_code}: {error_content.decode()}"
                    if self.enable_chunk_logging:
                        self.file_logger.error(f"HTTP ERROR: {err_msg}")
                    raise httpx.HTTPStatusError(
                        err_msg, request=response.request, response=response
                    )

                async for line in response.aiter_lines():
                    if not line:
                        continue

                    # Optimization: Strip efficiently
                    line = line.strip()

                    if line.startswith("data:"):
                        clean_line = line[5:].strip()
                        if clean_line == "[DONE]":
                            sse_done = True
                            status = (
                                "failed"
                                if provider_error
                                else "incomplete" if malformed_frame else "completed"
                            )
                            # Preserve transport termination independently of the
                            # provider's optional model-level finish_reason.
                            if not claimed:
                                yield {
                                    "_projectdavid_sse_done": True,
                                    "malformed_frame": malformed_frame,
                                }
                            break
                        try:
                            chunk_data = json.loads(clean_line)
                            chunk_count += 1
                            if isinstance(chunk_data, dict) and chunk_data.get("error"):
                                provider_error = True
                                status = "failed"
                            if usage_meter is not None:
                                usage_meter.observe(chunk_data)

                            if self.enable_chunk_logging:
                                # Logging logic...
                                pass

                            yield chunk_data

                        except json.JSONDecodeError:
                            malformed_frame = True
                            continue

                if malformed_frame and not sse_done and not claimed:
                    yield {"_projectdavid_sse_malformed": True}

        except asyncio.CancelledError:
            status = "cancelled"
            raise
        except GeneratorExit:
            if status not in ("completed", "failed"):
                status = "closed"
            raise
        except Exception as e:
            status = "failed"
            if self.enable_chunk_logging:
                self.file_logger.error(f"STREAM EXCEPTION: {e}")
            raise
        finally:
            if usage_meter is not None:
                usage_meter.finish(status)
                if accounting_scope is not None:
                    if claimed:
                        interrupted = await accounting_scope.finalize(usage_meter)
                        if interrupted:
                            raise asyncio.CancelledError
                    if claimed or accounting_scope.durability is None:
                        accounting_scope.report(usage_meter)

        # Do not deliver a terminal transport marker before durable finalization.
        if claimed and sse_done:
            yield {
                "_projectdavid_sse_done": True,
                "malformed_frame": malformed_frame,
            }
        elif claimed and malformed_frame:
            yield {"_projectdavid_sse_malformed": True}

    async def aclose(self):
        """Manually close the underlying client."""
        await self.client.aclose()


# ------------------------------------------------------------------
# FACTORY FUNCTION (Use this in your Worker!)
# ------------------------------------------------------------------
def get_cached_client(
    api_key: str, base_url: str, enable_logging: bool = False
) -> AsyncUnifiedInferenceClient:
    """
    Returns a cached client instance for the given API key/Base URL combo.
    This prevents SSL Handshake overhead on every request.
    """
    fingerprint = hmac.new(
        _CLIENT_CACHE_SECRET, api_key.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    cache_key = (fingerprint, base_url.rstrip("/"))

    if cache_key not in _ACTIVE_CLIENTS:
        client = AsyncUnifiedInferenceClient(
            api_key=api_key, base_url=base_url, enable_chunk_logging=enable_logging
        )
        _ACTIVE_CLIENTS[cache_key] = client

    # Check if the event loop is closed (rare edge case in some runners)
    client = _ACTIVE_CLIENTS[cache_key]
    if client.client.is_closed:
        # Re-create if closed
        client = AsyncUnifiedInferenceClient(
            api_key=api_key, base_url=base_url, enable_chunk_logging=enable_logging
        )
        _ACTIVE_CLIENTS[cache_key] = client

    return client
