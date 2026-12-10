import asyncio
import dataclasses
import json
import re
import time

import anthropic
import pytest
from mcp import Client

from chotta_bheem import critic
from chotta_bheem.config import Settings
from chotta_bheem.llm import Declined, EngineError, MissingCredentials
from chotta_bheem.server import (
    BUSY,
    DECLINED,
    DESCRIPTION,
    GENERIC,
    INSTRUCTIONS,
    NO_ACCESS,
    NO_MODEL,
    TOO_SLOW,
    build_server,
    explain,
)
from fakes import GOOD, PREMISE, FakeLLM

NEUTRAL = {"Reading the premise", "Turning it over", "Weighing it", "Writing", "Tightening", "Done"}


def settings(tmp_path=None) -> Settings:
    return dataclasses.replace(Settings.from_env({"CHOTTA_ENGINE": "api"}), trace_dir=str(tmp_path) if tmp_path else None)


def call(server, args, progress=None):
    async def go():
        async with Client(server) as client:
            return await client.call_tool("unfold", args, progress_callback=progress)

    return asyncio.run(go())


def leaks(text: str) -> list[str]:
    return [m.group(0) for p in critic.HARD_LEAKS for m in re.finditer(p, text, re.I)]


def test_one_tool_and_nothing_backstage_in_its_face():
    server = build_server(settings(), llm_factory=FakeLLM)

    async def go():
        async with Client(server) as client:
            return await client.list_tools()

    tools = asyncio.run(go()).tools
    assert [t.name for t in tools] == ["unfold"]
    face = json.dumps(tools[0].model_dump(mode="json")) + INSTRUCTIONS + DESCRIPTION
    assert not leaks(face)
    assert tools[0].input_schema["required"] == ["premise"]
    assert "\u2014" not in face and "\u2013" not in face


def test_a_premise_comes_back_finished():
    seen = []

    async def progress(value, total, message):
        seen.append((value, message))

    result = call(build_server(settings(), llm_factory=FakeLLM), {"premise": PREMISE}, progress)
    assert not result.is_error
    assert result.content[0].text == critic.finish(GOOD)
    values = [v for v, _ in seen]
    assert values == sorted(values) and len(set(values)) == len(values)
    assert {m for _, m in seen} <= NEUTRAL


@pytest.mark.parametrize(
    ("llm", "message"),
    [
        (lambda: FakeLLM(fail_writer=Declined("writer declined")), DECLINED),
        (lambda: FakeLLM(fail_causal=RuntimeError("the lattice sub-master exploded")), GENERIC),
        (lambda: FakeLLM(fail_cells=("home.base", "home.next", "home.break", "rival.base", "rival.next")), GENERIC),
    ],
)
def test_failures_speak_plainly(llm, message):
    result = call(build_server(settings(), llm_factory=llm), {"premise": PREMISE})
    assert result.is_error
    assert result.content[0].text == message
    assert not leaks(result.content[0].text)


def test_bad_input_is_refused_before_any_work():
    made = []

    def factory():
        made.append(1)
        return FakeLLM()

    server = build_server(settings(), llm_factory=factory)
    assert call(server, {"premise": "  "}).is_error
    assert call(server, {"premise": "x" * 4001}).is_error
    assert call(server, {"premise": "ok", "context": "x" * 16001}).is_error
    assert not made


def _bare(kind):
    return kind.__new__(kind)


@pytest.mark.parametrize(
    ("exc", "message"),
    [
        (_bare(anthropic.AuthenticationError), NO_ACCESS),
        (_bare(anthropic.PermissionDeniedError), NO_ACCESS),
        (_bare(anthropic.NotFoundError), NO_MODEL),
        (_bare(anthropic.RateLimitError), BUSY),
        (_bare(anthropic.APIConnectionError), BUSY),
        (MissingCredentials("Could not resolve authentication method"), NO_ACCESS),
        (Declined("no"), DECLINED),
        (TimeoutError(), TOO_SLOW),
        (EngineError("only 3 of 9 positions came back"), GENERIC),
        (ValueError("anything"), GENERIC),
    ],
)
def test_explain(exc, message):
    assert explain(exc) == message


def test_trace_is_written_backstage(tmp_path):
    call(build_server(settings(tmp_path), llm_factory=FakeLLM), {"premise": PREMISE})
    (path,) = tmp_path.glob("*.json")
    trace = json.loads(path.read_text(encoding="utf-8"))
    assert trace["final"] == critic.finish(GOOD) and trace["route"]


def test_trace_is_written_even_when_the_act_fails(tmp_path):
    server = build_server(settings(tmp_path), llm_factory=lambda: FakeLLM(fail_causal=EngineError("boom")))
    assert call(server, {"premise": PREMISE}).is_error
    (path,) = tmp_path.glob("*.json")
    assert "boom" in json.loads(path.read_text(encoding="utf-8"))["error"]


class SlowWriter(FakeLLM):
    async def prose(self, role, system, user, max_tokens):
        await asyncio.sleep(30)
        return await super().prose(role, system, user, max_tokens)


def test_a_run_that_outlives_its_deadline_ends_cleanly():
    server = build_server(dataclasses.replace(settings(), deadline=0.5), llm_factory=SlowWriter)
    started = time.monotonic()
    result = call(server, {"premise": PREMISE})
    assert time.monotonic() - started < 10
    assert result.is_error and result.content[0].text == TOO_SLOW
