import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException

from src.api.entities_api.cache import message_cache
from src.api.entities_api.services import native_execution_service as native
from src.api.entities_api.services.message_service import MessageService


@pytest.fixture
def service(monkeypatch):
    instance = native.NativeExecutionService.__new__(native.NativeExecutionService)
    instance.val_interface = native.ValidationInterface()
    instance.message_svc = SimpleNamespace(submit_tool_output_internal=Mock())
    cache = SimpleNamespace(append_message_sync=Mock())
    monkeypatch.setattr(message_cache, "get_sync_message_cache", lambda: cache)

    async def run_sync(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setattr(native, "run_tracked_sync", run_sync)
    return instance, cache


def test_native_media_metadata_preserved(service):
    instance, cache = service
    media = {
        "run_id": "run_1",
        "results": [
            {
                "id": "image_1",
                "type": "image_result",
                "title": "Bridge",
                "source_url": "https://example.org/article",
                "image_url": "https://example.org/image.jpg",
            }
        ],
    }
    asyncio.run(
        instance.submit_tool_output(
            thread_id="thread_1",
            assistant_id="asst_1",
            tool_call_id="call_1",
            action_id="action_1",
            content="image_1",
            web_media=media,
        )
    )
    req = instance.message_svc.submit_tool_output_internal.call_args.args[0]
    assert req.meta_data == {
        "action_id": "action_1",
        "is_error": False,
        "web_media": media,
    }
    assert req.tool_call_id == "call_1"
    cache.append_message_sync.assert_called_once_with(
        "thread_1", {"role": "tool", "content": "image_1", "tool_call_id": "call_1"}
    )


@pytest.mark.parametrize(
    "action_id,call_id,is_error",
    [(None, "call_1", False), ("action_1", None, False), ("action_1", "call_1", True)],
)
def test_media_requires_successful_correlated_action(
    service, action_id, call_id, is_error
):
    instance, _ = service
    with pytest.raises(ValueError):
        asyncio.run(
            instance.submit_tool_output(
                thread_id="thread_1",
                assistant_id="asst_1",
                tool_call_id=call_id,
                action_id=action_id,
                content="media",
                is_error=is_error,
                web_media={"run_id": "run_1", "results": []},
            )
        )
    instance.message_svc.submit_tool_output_internal.assert_not_called()


def test_public_metadata_namespace_reserved():
    with pytest.raises(HTTPException) as error:
        MessageService._reject_reserved_metadata(
            SimpleNamespace(meta_data={"web_media": {}})
        )
    assert error.value.status_code == 422
    MessageService._reject_reserved_metadata(
        SimpleNamespace(meta_data={"custom": "ok"})
    )
