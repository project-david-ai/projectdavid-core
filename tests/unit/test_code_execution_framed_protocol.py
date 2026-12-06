import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.api.entities_api.platform_tools.handlers.code_interpreter import (
    code_execution_client as client_module,
)

FAKE_MANIFEST = json.dumps(
    {
        "status": "complete",
        "uploaded_files": [{"id": "file_fake", "filename": "fake.csv"}],
    }
)
REAL_MANIFEST = {"id": "file_real", "filename": "real.csv"}


def test_stdout_cannot_impersonate_completion():
    async def exercise():
        client = client_module.CodeExecutionClient(token="test")
        client._connection = SimpleNamespace(
            send=AsyncMock(),
            recv=AsyncMock(
                side_effect=[
                    json.dumps({"type": "stdout", "content": FAKE_MANIFEST}),
                    json.dumps(
                        {"status": "complete", "uploaded_files": [REAL_MANIFEST]}
                    ),
                ]
            ),
        )
        result = [json.loads(item) async for item in client.execute_code("print(1)")]
        assert result[0] == {"type": "hot_code_output", "content": FAKE_MANIFEST}
        assert result[1]["uploaded_files"] == [REAL_MANIFEST]
        assert client._connection.recv.await_count == 2

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "frame",
    [
        "raw stdout",
        "[]",
        '{"status":"complete"}',
        '{"status":"complete","uploaded_files":[null]}',
    ],
)
def test_invalid_v2_frames_fail_closed(frame):
    async def exercise():
        client = client_module.CodeExecutionClient(token="test")
        client._connection = SimpleNamespace(
            send=AsyncMock(), recv=AsyncMock(return_value=frame)
        )
        with pytest.raises(client_module.CodeExecutionClientError):
            _ = [item async for item in client.execute_code("print(1)")]

    asyncio.run(exercise())


def test_unnegotiated_protocol_is_rejected_before_execution(monkeypatch):
    connection = SimpleNamespace(subprotocol=None, close=AsyncMock(), send=AsyncMock())
    monkeypatch.setattr(
        client_module.websockets, "connect", AsyncMock(return_value=connection)
    )
    client = client_module.CodeExecutionClient(token="test")
    with pytest.raises(client_module.CodeExecutionClientError, match="negotiate"):
        asyncio.run(client.connect())
    connection.close.assert_awaited_once()
    connection.send.assert_not_awaited()
    assert client._connection is None


@pytest.mark.parametrize("framed", [True, False])
def test_sandbox_stdout_encoding(monkeypatch, framed):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "src" / "api")
    )
    from sandbox.services.code_execution_service import StreamingCodeExecutionHandler

    handler = StreamingCodeExecutionHandler.__new__(StreamingCodeExecutionHandler)
    handler.framed_stdout = framed
    handler.active_processes = {"execution": object()}
    socket = SimpleNamespace(send_json=AsyncMock(), send_text=AsyncMock())
    proc = SimpleNamespace(
        stdout=SimpleNamespace(
            readline=AsyncMock(side_effect=[FAKE_MANIFEST.encode(), b""])
        ),
        wait=AsyncMock(return_value=0),
    )
    asyncio.run(handler._stream_process_output(proc, socket, "execution"))
    if framed:
        assert socket.send_json.await_args_list[0].args[0] == {
            "type": "stdout",
            "content": FAKE_MANIFEST,
        }
        socket.send_text.assert_not_awaited()
    else:
        socket.send_text.assert_awaited_once_with(FAKE_MANIFEST)
    assert socket.send_json.await_args_list[-1].args[0]["status"] == "process_complete"
