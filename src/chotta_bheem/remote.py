"""The same act over HTTP, for Claude's connectors, Claude Code and any client that speaks Streamable HTTP.

Stateless on purpose: every request stands alone, so a restart, a redeploy or a
second instance needs no session bookkeeping. Answers stream back as server-sent
events with a keep-alive ping every 15 seconds, so a minute of thinking does not
look like a dead connection to the proxies in between.

With the API engine the endpoint spends its operator's API credits, so anywhere
but the local machine it demands a token, carried in a header and never in the
URL, where it would end up in every access log on the way. The host engine
makes no model calls and spends nothing, so a token there is optional.
"""

from __future__ import annotations

import hmac
import ipaddress
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import PlainTextResponse

from .config import Settings
from .llm import LLM
from .server import build_server

MCP_PATH = "/mcp"
DEFAULT_PORT = 8000
MIN_TOKEN = 16

FRONT = "chotta_bheem\nMCP endpoint: /mcp\n"
NEEDS_TOKEN = (
    "refusing to serve on {host} without CHOTTA_TOKEN: anyone who found the address could spend your "
    "API credits. Set CHOTTA_TOKEN to a long random string (for example the output of "
    "`openssl rand -hex 32`) and send it as `Authorization: Bearer <token>`."
)
SHORT_TOKEN = f"CHOTTA_TOKEN is too short to protect anything: use at least {MIN_TOKEN} characters."


def is_loopback(host: str) -> bool:
    if host.strip().lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip().strip("[]")).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class HttpConfig:
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    token: str | None = None

    @classmethod
    def resolve(
        cls, env: Mapping[str, str], host: str | None = None, port: int | None = None, require_token: bool = True
    ) -> HttpConfig:
        """Flags first, then the environment (CHOTTA_HOST, PORT, CHOTTA_TOKEN), then local defaults.

        `require_token`: refuse a public address without a token. True whenever the server spends money.
        """
        host = (host or env.get("CHOTTA_HOST", "") or "127.0.0.1").strip()
        if port is None:
            raw = env.get("PORT", "").strip()
            try:
                port = int(raw) if raw else DEFAULT_PORT
            except ValueError:
                raise ValueError("PORT must be a whole number") from None
        if not 0 < port < 65536:
            raise ValueError("PORT must be between 1 and 65535")
        token = env.get("CHOTTA_TOKEN", "").strip() or None
        if token is None and require_token and not is_loopback(host):
            raise ValueError(NEEDS_TOKEN.format(host=host))
        if token is not None and len(token) < MIN_TOKEN:
            raise ValueError(SHORT_TOKEN)
        return cls(host=host, port=port, token=token)


class TokenGate:
    """Pure ASGI guard on the MCP endpoint. The health check and the front page stay open.

    Accepts `Authorization: Bearer <token>`, a bare `Authorization: <token>` and
    `X-API-Key: <token>`: the three ways a connector dialog is likely to send it.
    A miss gets 401 and nothing else.
    """

    def __init__(self, app: Any, token: str, path: str = MCP_PATH) -> None:
        self.app = app
        self.token = token.encode()
        self.path = path.rstrip("/")

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http" and self._guarded(scope.get("path", "")) and not self._admitted(scope):
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [
                        (b"content-type", b"text/plain; charset=utf-8"),
                        (b"www-authenticate", b'Bearer realm="chotta_bheem"'),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": b"Unauthorized\n"})
            return
        await self.app(scope, receive, send)

    def _guarded(self, path: str) -> bool:
        path = path.rstrip("/")
        return path == self.path or path.startswith(self.path + "/")

    def _admitted(self, scope: dict[str, Any]) -> bool:
        for name, value in scope.get("headers", []):
            if name == b"authorization":
                value = value.strip()
                if value[:7].lower() == b"bearer ":
                    value = value[7:]
            elif name != b"x-api-key":
                continue
            if hmac.compare_digest(value.strip(), self.token):
                return True
        return False


def build_app(settings: Settings, config: HttpConfig, llm_factory: Callable[[], LLM] | None = None) -> Any:
    """The ASGI app: stateless Streamable HTTP at /mcp, plus /health and a one-line front page."""
    server = build_server(settings, llm_factory)

    @server.custom_route("/health", methods=["GET"], include_in_schema=False)
    async def health(_: Request) -> PlainTextResponse:
        return PlainTextResponse("ok\n")

    @server.custom_route("/", methods=["GET"], include_in_schema=False)
    async def front(_: Request) -> PlainTextResponse:
        return PlainTextResponse(FRONT)

    # Without a token the SDK pins the Host header to localhost, which blocks DNS
    # rebinding. With one, the token does that job, and tunnels and proxies that
    # rewrite the Host header keep working.
    security = TransportSecuritySettings(enable_dns_rebinding_protection=False) if config.token else None
    app = server.streamable_http_app(
        streamable_http_path=MCP_PATH,
        stateless_http=True,
        json_response=False,
        transport_security=security,
        host=config.host,
    )
    return TokenGate(app, config.token) if config.token else app


def serve(settings: Settings, config: HttpConfig, log_level: str = "info") -> None:
    import uvicorn

    app = build_app(settings, config)
    if config.token:
        note = "token required"
    elif is_loopback(config.host):
        note = "no token, so this machine only"
    else:
        note = "open: no token, and no model calls, so nothing to spend"
    print(f"chotta_bheem: MCP endpoint http://{config.host}:{config.port}{MCP_PATH} ({note})", file=sys.stderr, flush=True)
    uvicorn.run(
        app,
        host=config.host,
        port=config.port,
        log_level=log_level,
        proxy_headers=True,
        forwarded_allow_ips="*",
        server_header=False,
    )
