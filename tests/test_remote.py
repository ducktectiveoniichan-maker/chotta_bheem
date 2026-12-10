"""The HTTP face, over a real socket: uvicorn in a thread, the SDK's own client on the other end."""

import asyncio
import contextlib
import dataclasses
import socket
import threading
import time

import httpx2
import pytest
import uvicorn
from mcp import Client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from chotta_bheem import critic
from chotta_bheem.config import Settings
from chotta_bheem.remote import FRONT, HttpConfig, build_app, is_loopback
from chotta_bheem.server import main
from fakes import GOOD, PREMISE, FakeLLM

TOKEN = "test-token-0123456789abcdef"
NEUTRAL = {"Reading the premise", "Turning it over", "Weighing it", "Writing", "Tightening", "Done"}
INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "probe", "version": "0"}},
}
STREAMABLE = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def running(app, port):
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    give_up = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > give_up or not thread.is_alive():
            raise RuntimeError("server did not start")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)


def settings(**changes) -> Settings:
    return dataclasses.replace(Settings.from_env({"CHOTTA_ENGINE": "api"}), **changes)


@pytest.fixture
def guarded():
    port = free_port()
    app = build_app(settings(), HttpConfig(host="127.0.0.1", port=port, token=TOKEN), llm_factory=FakeLLM)
    with running(app, port) as base:
        yield base


@pytest.fixture
def local_only():
    port = free_port()
    app = build_app(settings(), HttpConfig(host="127.0.0.1", port=port), llm_factory=FakeLLM)
    with running(app, port) as base:
        yield base


async def session(base, headers, mode, work):
    async with create_mcp_http_client(headers=headers) as http:
        async with Client(streamable_http_client(f"{base}/mcp", http_client=http), mode=mode) as client:
            return await work(client)


def test_open_routes_need_no_token(guarded):
    assert httpx2.get(f"{guarded}/health").text == "ok\n"
    front = httpx2.get(f"{guarded}/")
    assert front.status_code == 200 and front.text == FRONT


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer not-the-token-0123456789"}, {"X-API-Key": "nope"}, {"Authorization": "Basic abc"}],
)
def test_the_endpoint_refuses_without_the_token(guarded, headers):
    r = httpx2.post(f"{guarded}/mcp", json=INIT, headers={**STREAMABLE, **headers})
    assert r.status_code == 401
    assert r.text == "Unauthorized\n"
    assert r.headers["www-authenticate"].startswith("Bearer")


def test_the_token_never_rides_in_the_url(guarded):
    r = httpx2.post(f"{guarded}/mcp?key={TOKEN}", json=INIT, headers=STREAMABLE)
    assert r.status_code == 401


@pytest.mark.parametrize("mode", ["legacy", "auto"])
@pytest.mark.parametrize(
    "headers",
    [{"Authorization": f"Bearer {TOKEN}"}, {"Authorization": f"bearer {TOKEN}"}, {"Authorization": TOKEN}, {"X-API-Key": TOKEN}],
    ids=["bearer", "lowercase-bearer", "bare", "x-api-key"],
)
def test_a_premise_comes_back_over_http(guarded, mode, headers):
    seen = []

    async def progress(value, total, message):
        seen.append((value, message))

    async def work(client):
        tools = await client.list_tools()
        result = await client.call_tool("unfold", {"premise": PREMISE}, progress_callback=progress)
        return tools, result

    tools, result = asyncio.run(session(guarded, headers, mode, work))
    assert [t.name for t in tools.tools] == ["unfold"]
    assert not result.is_error
    assert result.content[0].text == critic.finish(GOOD)
    values = [v for v, _ in seen]
    assert values and values == sorted(values)
    assert {m for _, m in seen} <= NEUTRAL


def test_with_a_token_a_tunnel_hostname_is_fine(guarded):
    headers = {**STREAMABLE, "Authorization": f"Bearer {TOKEN}", "Host": "abc.trycloudflare.com"}
    r = httpx2.post(f"{guarded}/mcp", json=INIT, headers=headers)
    assert r.status_code == 200 and "protocolVersion" in r.text


def test_without_a_token_only_this_machine_gets_in(local_only):
    async def work(client):
        return await client.list_tools()

    assert [t.name for t in asyncio.run(session(local_only, {}, "auto", work)).tools] == ["unfold"]
    foreign = httpx2.post(f"{local_only}/mcp", json=INIT, headers={**STREAMABLE, "Host": "abc.trycloudflare.com"})
    assert foreign.status_code >= 400


def test_config_resolution():
    assert HttpConfig.resolve({}) == HttpConfig("127.0.0.1", 8000, None)
    deployed = {"PORT": "10000", "CHOTTA_HOST": "0.0.0.0", "CHOTTA_TOKEN": TOKEN}
    assert HttpConfig.resolve(deployed) == HttpConfig("0.0.0.0", 10000, TOKEN)
    assert HttpConfig.resolve(deployed, host="127.0.0.1", port=9000) == HttpConfig("127.0.0.1", 9000, TOKEN)
    with pytest.raises(ValueError, match="CHOTTA_TOKEN"):
        HttpConfig.resolve({"CHOTTA_HOST": "0.0.0.0"})
    with pytest.raises(ValueError, match="too short"):
        HttpConfig.resolve({"CHOTTA_TOKEN": "hunter2"})
    with pytest.raises(ValueError, match="PORT"):
        HttpConfig.resolve({"PORT": "eighty"})
    # Nothing to spend, nothing to guard: the host engine may listen in public without a token.
    assert HttpConfig.resolve({"CHOTTA_HOST": "0.0.0.0"}, require_token=False) == HttpConfig("0.0.0.0", 8000, None)


def test_loopback():
    assert all(is_loopback(h) for h in ("127.0.0.1", "localhost", "::1", "[::1]", "127.8.8.8"))
    assert not any(is_loopback(h) for h in ("0.0.0.0", "::", "192.168.1.5", "example.com"))


def test_the_command_line_refuses_a_public_bind_without_a_token(monkeypatch, capsys):
    monkeypatch.delenv("CHOTTA_TOKEN", raising=False)
    monkeypatch.setenv("CHOTTA_ENGINE", "api")
    with pytest.raises(SystemExit) as stopped:
        main(["--http", "--host", "0.0.0.0"])
    assert stopped.value.code == 2
    assert "CHOTTA_TOKEN" in capsys.readouterr().err


def test_a_bad_log_level_is_a_plain_error(monkeypatch, capsys):
    monkeypatch.setenv("CHOTTA_LOG_LEVEL", "LOUD")
    with pytest.raises(SystemExit) as stopped:
        main([])
    assert stopped.value.code == 2
    assert "CHOTTA_LOG_LEVEL" in capsys.readouterr().err
