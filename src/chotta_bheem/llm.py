"""The one place that talks to a model."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from .config import FAST_MODELS, Settings

T = TypeVar("T", bound=BaseModel)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class EngineError(Exception):
    """Something inside failed. The message is for logs and traces, never for the user."""


class Declined(EngineError):
    """The model declined the request, after any server-side fallback."""


class MissingCredentials(EngineError):
    """No API key, auth token or signed-in profile could be found."""


class LLM(Protocol):
    usage: dict[str, dict[str, int]]

    async def structured(self, role: str, system: str, user: str, schema: type[T], max_tokens: int) -> T: ...

    async def prose(self, role: str, system: str, user: str, max_tokens: int) -> str: ...


class AnthropicLLM:
    """Claude through the Messages API.

    Structured stages use messages.parse with a Pydantic schema, so JSON comes
    back valid by construction. Every call opts into server-side fallback, so a
    policy decline on one model is retried on another before it becomes our
    problem. Thinking stays adaptive; `effort` per role is the only dial.
    """

    def __init__(self, settings: Settings, client: Any = None) -> None:
        if client is None:
            from anthropic import AsyncAnthropic

            client = AsyncAnthropic(timeout=settings.timeout, max_retries=2)
        self.settings = settings
        self.client = client
        self.usage: dict[str, dict[str, int]] = defaultdict(lambda: {"calls": 0, "input": 0, "output": 0})
        self._gate = asyncio.Semaphore(settings.concurrency)

    def _base(self, role: str) -> dict[str, Any]:
        model = self.settings.models[role]
        kw: dict[str, Any] = {
            "model": model,
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
            "output_config": {"effort": self.settings.efforts[role]},
        }
        if self.settings.fast and model in FAST_MODELS:
            kw["speed"] = "fast"
        return kw

    async def _call(self, method: Any, role: str, **kw: Any) -> Any:
        import anthropic

        base = self._base(role)
        async with self._gate:
            try:
                resp = await method(**base, **kw)
            except anthropic.RateLimitError:
                if "speed" not in base:
                    raise
                base.pop("speed")
                resp = await method(**base, **kw)
            except TypeError as exc:
                # With no credentials at all the SDK fails while building headers, as a TypeError.
                if "authentication" in str(exc).lower():
                    raise MissingCredentials(str(exc)) from exc
                raise
        tally = self.usage[role]
        tally["calls"] += 1
        usage = getattr(resp, "usage", None)
        tally["input"] += int(getattr(usage, "input_tokens", 0) or 0)
        tally["output"] += int(getattr(usage, "output_tokens", 0) or 0)
        if resp.stop_reason == "refusal":
            raise Declined(f"{role} declined")
        if resp.stop_reason == "max_tokens":
            raise EngineError(f"{role} ran out of output room")
        return resp

    async def structured(self, role: str, system: str, user: str, schema: type[T], max_tokens: int) -> T:
        resp = await self._call(
            self.client.beta.messages.parse,
            role,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
        )
        parsed = getattr(resp, "parsed_output", None)
        if parsed is None:
            raise EngineError(f"{role} returned no structured output")
        return parsed

    async def prose(self, role: str, system: str, user: str, max_tokens: int) -> str:
        resp = await self._call(
            self.client.beta.messages.create,
            role,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
        if not text:
            raise EngineError(f"{role} returned no text")
        return text
