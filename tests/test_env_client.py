import asyncio
import socket

import httpx
import pytest
import uvicorn

from aviary.dataset_server import TaskDatasetServer
from aviary.env import Environment, EnvsTaskDataset
from aviary.env_client import TaskEnvironmentClient


@pytest.mark.asyncio
async def test_reset_handles_remote_start_failure() -> None:
    # An out-of-range index fails during /start, before the client can call /reset.
    dataset = EnvsTaskDataset[Environment]([])
    app = TaskDatasetServer(dataset).app
    assert app is not None
    server = uvicorn.Server(uvicorn.Config(app, log_config=None, access_log=False))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        base_url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            strict = TaskEnvironmentClient(idx=0, base_url=base_url, request_timeout=5)
            with pytest.raises(httpx.HTTPStatusError) as exc:
                await strict.reset()
            assert exc.value.response.status_code == 500

            client = TaskEnvironmentClient(
                idx=0, base_url=base_url, request_timeout=5, catch_http_errors=True
            )
            (message,), tools = await client.reset()
            assert message.content
            assert "Environment.reset() failed" in message.content
            assert "/start" in message.content
            assert not tools
            assert not hasattr(client, "state")
        finally:
            server.should_exit = True
            await task
