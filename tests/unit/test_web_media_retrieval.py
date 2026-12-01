import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest

from src.api.entities_api.orchestration.mixins import web_search_mixin as web


def test_image_metadata_preserves_query_and_provenance(monkeypatch):
    rows = [
        {
            "title": "Bridge",
            "url": "https://example.org/article",
            "img_src": "https://cdn.example.org/bridge.jpg?size=large&sig=abc",
            "thumbnail": "",
            "thumbnail_src": "https://example.org/thumb.jpg?id=123",
            "engine": "bing images",
            "score": 5,
        }
    ]
    original = httpx.AsyncClient

    def handler(request):
        assert request.url.params["categories"] == "images"
        assert request.url.params["format"] == "json"
        assert request.url.params["q"] == "Golden Gate Bridge"
        assert "engines" not in request.url.params
        return httpx.Response(200, json={"results": rows})

    monkeypatch.setattr(
        web.httpx,
        "AsyncClient",
        lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs),
    )
    client = web.SearxNGClient()
    results = asyncio.run(client.search_media("Golden Gate Bridge", "image"))
    assert len(results) == 1
    result = results[0]
    assert result["type"] == "image_result"
    assert result["source_url"] == rows[0]["url"]
    assert result["image_url"] == rows[0]["img_src"]
    assert result["thumbnail_url"] == rows[0]["thumbnail_src"]
    assert result["engine"] == "bing images"
    assert result == asyncio.run(client.search_media("Golden Gate Bridge", "image"))[0]


def test_video_metadata_ignores_provider_iframe(monkeypatch):
    client = web.SearxNGClient()
    url = "https://www.youtube.com/watch?v=WKphjf3VZhA"
    search = AsyncMock(
        return_value=[
            web.SearxNGResult(
                {
                    "url": url,
                    "thumbnail": "https://i.ytimg.com/vi/WKphjf3VZhA/hqdefault.jpg",
                    "iframe_src": "https://untrusted.example.org/embed",
                    "engine": "youtube",
                }
            )
        ]
    )
    monkeypatch.setattr(client, "search", search)
    result = asyncio.run(client.search_media("Bridge", "video"))[0]
    search.assert_awaited_once_with(query="Bridge", count=50, categories="videos")
    assert result["type"] == "video_result"
    assert result["video_url"] == result["source_url"] == url
    assert "iframe_src" not in result
    assert result["thumbnail_url"].startswith("https://i.ytimg.com/")


@pytest.mark.parametrize(
    "bad_url",
    [
        None,
        "",
        "javascript:alert(1)",
        "data:image/png;base64,AA==",
        "https://u:p@example.org/a",
        "https://[bad",
    ],
)
def test_invalid_image_urls_excluded(monkeypatch, bad_url):
    client = web.SearxNGClient()
    monkeypatch.setattr(
        client,
        "search",
        AsyncMock(
            return_value=[
                web.SearxNGResult({"url": "https://example.org", "img_src": bad_url})
            ]
        ),
    )
    assert asyncio.run(client.search_media("Bridge", "image")) == []


def test_invalid_source_duplicates_and_limit(monkeypatch):
    client = web.SearxNGClient()
    rows = [
        {"url": "file:///tmp/source", "img_src": "https://example.org/a.jpg"},
        {"url": "https://example.org/a", "img_src": "https://example.org/a.jpg"},
        {"url": "https://example.org/b", "img_src": "https://example.org/a.jpg"},
        {"url": "https://example.org/c", "img_src": "https://example.org/c.jpg"},
    ]
    monkeypatch.setattr(
        client,
        "search",
        AsyncMock(return_value=[web.SearxNGResult(row) for row in rows]),
    )
    results = asyncio.run(client.search_media("Bridge", "image", count=2))
    assert [r["source_url"] for r in results] == [
        "https://example.org/a",
        "https://example.org/c",
    ]
    assert len({r["id"] for r in results}) == 2
    assert asyncio.run(client.search_media("Bridge", "image", count=1)) == results[:1]


@pytest.mark.parametrize(
    "kind,count", [("text", 3), ("image", 0), ("video", 11), ("image", True)]
)
def test_invalid_media_arguments(kind, count):
    with pytest.raises(ValueError):
        asyncio.run(web.SearxNGClient().search_media("Bridge", kind, count))


def test_text_search_contract_unchanged(monkeypatch):
    client = web.SearxNGClient()
    search = AsyncMock(
        return_value=[
            web.SearxNGResult(
                {
                    "title": "Bridge",
                    "url": "https://example.org/bridge",
                    "content": "Text snippet",
                    "engine": "yahoo",
                }
            )
        ]
    )
    monkeypatch.setattr(client, "search", search)
    text = asyncio.run(client.format_for_agent("Bridge", query_tier=2))
    search.assert_awaited_once_with(query="Bridge", count=10, engines=None)
    assert "Text snippet" in text
    assert "at least 3" in text
    assert "MANDATORY NEXT ACTION" in text
