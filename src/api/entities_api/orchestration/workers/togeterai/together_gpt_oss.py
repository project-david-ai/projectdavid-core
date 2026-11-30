import os

from entities_api.clients.unified_async_client import get_cached_client

from src.api.entities_api.orchestration.workers.base_workers.gpt_oss_base import (
    GptOssBaseWorker,
)


class TogetherGptOssWorker(GptOssBaseWorker):
    """
    TogetherAI Provider for GPT-OSS models.
    Uses standard sync execution.
    """

    # Capture raw REST/SSE emissions before the generic text normalizer.
    CAPTURE_RESEARCH_WIRE = True
    EXPLICIT_HARMONY_STOP = True
    RECOVER_TOGETHER_WIRE = True

    def _get_client_instance(self, api_key: str):
        """
        Returns an async-ready Hyperbolic client.
        """
        return get_cached_client(
            api_key=api_key,
            base_url=os.getenv("TOGETHER_BASE_URL"),
            enable_logging=False,
        )

        # Note: the base class calls client.stream_chat_completion directly.
        # _execute_stream_request is likely not needed anymore, but keeping it
        # for signature compatibility if other parts of your stack call it.

    async def _execute_stream_request(self, client, payload: dict):
        return client.stream_chat_completion(**payload)
