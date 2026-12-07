"""Regression coverage for credential isolation in shared inference clients."""

import asyncio

from entities_api.clients import unified_async_client as transport


def test_client_cache_isolates_credentials_and_endpoints(monkeypatch):
    monkeypatch.setattr(transport, "_ACTIVE_CLIENTS", {})

    async def main():
        key_a = "test-credential-a-123456"
        key_b = "test-credential-b-123456"
        endpoint = "https://example.invalid/v1"
        clients = []
        try:
            a = transport.get_cached_client(key_a, endpoint)
            clients.append(a)
            b = transport.get_cached_client(key_b, endpoint)
            clients.append(b)
            c = transport.get_cached_client(key_a, "https://other.invalid/v1")
            clients.append(c)
            assert a is not b and a is not c
            assert a.client.headers["Authorization"] == f"Bearer {key_a}"
            assert b.client.headers["Authorization"] == f"Bearer {key_b}"
            assert transport.get_cached_client(key_a, endpoint) is a
            assert transport.get_cached_client(key_a, endpoint + "/") is a
            assert len(transport._ACTIVE_CLIENTS) == 3
            for fingerprint, _ in transport._ACTIVE_CLIENTS:
                assert len(fingerprint) == 64
                assert key_a not in fingerprint and key_b not in fingerprint
            await a.aclose()
            replacement = transport.get_cached_client(key_a, endpoint)
            clients.append(replacement)
            assert replacement is not a
            assert not replacement.client.is_closed
            assert transport.get_cached_client(key_b, endpoint) is b
        finally:
            for client in clients:
                await client.aclose()

    asyncio.run(main())
