# src/api/entities_api/cache/web_cache.py
import asyncio
import base64
import binascii
import hashlib
import json
import os
from typing import Dict, Optional, Union

from redis import Redis as SyncRedis

from src.api.entities_api.services.request_activity import run_tracked_sync

try:
    import redis.asyncio as redis_async_lib  # Renamed for clarity in get_redis
    from redis.asyncio import Redis as AsyncRedis
except ImportError:

    class AsyncRedis:
        pass

    redis_async_lib = None


# Web sessions are ephemeral. 1 hour (3600s) is usually enough for an agent to read a doc.
REDIS_WEB_TTL = int(os.getenv("REDIS_WEB_TTL_SECONDS", "3600"))
# ✅ ADD: Default Redis URL from your docker-compose environment
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")

FAVICON_DATA_PREFIX = "data:image/png;base64,"
MAX_FAVICON_DATA_LENGTH = 8192


def _valid_favicon(value: object) -> bool:
    """Accept only bounded PNG data URIs; the resolver owns image decoding."""
    if (
        not isinstance(value, str)
        or len(value) > MAX_FAVICON_DATA_LENGTH
        or not value.startswith(FAVICON_DATA_PREFIX)
    ):
        return False
    try:
        payload = base64.b64decode(value[len(FAVICON_DATA_PREFIX) :], validate=True)
    except (ValueError, binascii.Error):
        return False
    return payload.startswith(b"\x89PNG\r\n\x1a\n")


class WebSessionCache:
    """
    Manages the storage of scraped web content.
    Splits content into pages (chunks) to support the 'Scroll' capability.
    Also supports 'Search' to scan chunks without loading them into the LLM context.
    """

    def __init__(self, redis: Union[SyncRedis, "AsyncRedis"]):
        self.redis = redis

    def _cache_key(self, url: str) -> str:
        """
        We hash the URL to create a safe, consistent Redis key.
        Prefix: 'web_session:v2:' (excludes legacy unvalidated documents).
        """
        url_hash = hashlib.md5(url.encode("utf-8"), usedforsecurity=False).hexdigest()
        return f"web_session:v2:{url_hash}"

    def _favicon_key(self, url: str) -> str:
        # Exact page URL, not a shared origin: declared icons may differ by page.
        return f"web_favicon:{hashlib.sha256(url.encode('utf-8')).hexdigest()}"

    async def get_favicon(self, url: str) -> Optional[str]:
        key = self._favicon_key(url)
        if isinstance(self.redis, AsyncRedis):
            raw = await self.redis.get(key)
        else:
            raw = await run_tracked_sync(self.redis.get, key)
        if isinstance(raw, bytes):
            try:
                raw = raw.decode("ascii")
            except UnicodeDecodeError:
                return None
        return raw if _valid_favicon(raw) else None

    async def save_favicon(self, url: str, favicon: Optional[str]) -> None:
        key = self._favicon_key(url)
        if favicon is None:
            if isinstance(self.redis, AsyncRedis):
                await self.redis.delete(key)
            else:
                await run_tracked_sync(self.redis.delete, key)
            return
        if not _valid_favicon(favicon):
            return
        if isinstance(self.redis, AsyncRedis):
            await self.redis.set(key, favicon, ex=REDIS_WEB_TTL)
        else:
            await run_tracked_sync(self.redis.set, key, favicon, ex=REDIS_WEB_TTL)

    async def get_session(self, url: str) -> Optional[Dict]:
        """Retrieves the full session data (all chunks) for a URL."""
        key = self._cache_key(url)

        if isinstance(self.redis, AsyncRedis):
            raw = await self.redis.get(key)
        else:
            raw = await run_tracked_sync(self.redis.get, key)

        return json.loads(raw) if raw else None

    async def save_session(self, url: str, full_text: str, chunks: list, source: str):
        """
        Saves a new web scrape.
        """
        key = self._cache_key(url)

        payload = {
            "url": url,
            "source": source,
            "total_pages": len(chunks),
            "chunks": chunks,
            "full_length": len(full_text),
            "timestamp": asyncio.get_event_loop().time(),
        }

        data = json.dumps(payload)

        if isinstance(self.redis, AsyncRedis):
            await self.redis.set(key, data, ex=REDIS_WEB_TTL)
        else:
            await run_tracked_sync(self.redis.set, key, data, ex=REDIS_WEB_TTL)

    async def get_page_view(self, url: str, page_index: int) -> str:
        """
        Logic to retrieve a specific slice (page) for the LLM.
        Returns the formatted string ready for the prompt.
        """
        data = await self.get_session(url)

        if not data:
            return "❌ Error: Cache miss. This URL has not been loaded yet. Please call `read_web_page` first."

        total_pages = data["total_pages"]

        if page_index < 0 or page_index >= total_pages:
            return f"❌ Error: Page {page_index} out of bounds. Total pages: {total_pages}. (Try page {total_pages - 1})"

        chunk_content = data["chunks"][page_index]

        # --- Reconstruct the Agent-Friendly View ---
        output = []
        output.append(f"--- 🌐 WEB BROWSER: {data['url']} ---")
        output.append(
            f"--- 📊 SOURCE: {data['source']} | VIEW: Page {page_index} of {total_pages - 1} ---"
        )
        output.append(f"--- 📏 SIZE: {data['full_length']} chars total ---\n")
        output.append(chunk_content)
        output.append("\n" + "=" * 30)

        if page_index < total_pages - 1:
            output.append(
                f"Content continues. If more context is needed, use `scroll_web_page(url='{data['url']}', page={page_index + 1})`"
            )
        else:
            output.append("✅ SYSTEM NOTICE: End of Document.")

        return "\n".join(output)

    async def search_session(self, url: str, query: str) -> str:
        """
        Scans ALL cached chunks for a specific keyword/phrase.
        Returns extracted context windows around the match, not the whole page.
        This prevents 'Context Pollution' by filtering the noise on the server side.
        """
        data = await self.get_session(url)

        if not data:
            return "❌ Error: Cache miss. This URL has not been loaded yet. Please call `read_web_page` first."

        chunks = data["chunks"]
        query_lower = query.lower()
        results = []

        # Iterate through all chunks to find matches
        for index, chunk in enumerate(chunks):
            chunk_lower = chunk.lower()
            if query_lower in chunk_lower:
                # Extract a snippet (150 chars before and after the match)
                start_idx = chunk_lower.find(query_lower)
                start_context = max(0, start_idx - 150)
                end_context = min(len(chunk), start_idx + len(query) + 150)

                snippet = chunk[start_context:end_context].replace("\n", " ")
                results.append(f"--- 📄 FOUND IN PAGE {index} ---\n...{snippet}...")

                # Safety Limit: Stop if we find too many matches (e.g., searching for "the")
                if len(results) >= 15:
                    break

        if not results:
            return f"❌ Keyword '{query}' not found in any of the {len(chunks)} pages."

        # --- Format the Search Result ---
        output = []
        output.append(f"--- 🔍 SEARCH RESULTS: '{query}' in {data['url']} ---")
        output.extend(results)

        if len(results) >= 15:
            output.append("\n(⚠️ Search limit reached. There may be more matches.)")

        output.append("\n" + "=" * 30)
        output.append(
            "If further context is needed, use `scroll_web_page(url, page=X)`."
        )

        return "\n".join(output)
