import asyncio
import dataclasses
from types import SimpleNamespace

import anthropic
import pytest

from chotta_bheem.config import Settings
from chotta_bheem.llm import FALLBACK_BETA, AnthropicLLM, Declined, EngineError, MissingCredentials
from chotta_bheem.schemas import Candidate


class FakeMessages:
    def __init__(self, stop_reason="end_turn", parsed=None, text="An answer.", rate_limit_first=False):
        self.stop_reason = stop_reason
        self.parsed = parsed
        self.text = text
        self.rate_limit_first = rate_limit_first
        self.seen: list[dict] = []

    def _reply(self, kw):
        self.seen.append(kw)
        if self.rate_limit_first and len(self.seen) == 1:
            raise anthropic.RateLimitError.__new__(anthropic.RateLimitError)
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=11, output_tokens=7),
            parsed_output=self.parsed,
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=self.text)],
        )

    async def parse(self, **kw):
        return self._reply(kw)

    async def create(self, **kw):
        return self._reply(kw)


def client(messages: FakeMessages):
    return SimpleNamespace(beta=SimpleNamespace(messages=messages))


def settings(**env) -> Settings:
    return Settings.from_env(env)


def test_structured_call_shape():
    msgs = FakeMessages(parsed=Candidate(idea="x", p=0.2))
    llm = AnthropicLLM(settings(), client(msgs))
    out = asyncio.run(llm.structured("columns", "sys", "user", Candidate, 1000))
    assert out == Candidate(idea="x", p=0.2)
    kw = msgs.seen[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"
    assert kw["output_config"] == {"effort": "low"}
    assert kw["output_format"] is Candidate
    assert "thinking" not in kw and "temperature" not in kw and "speed" not in kw
    assert llm.usage["columns"] == {"calls": 1, "input": 11, "output": 7}


def test_prose_joins_text_blocks_only():
    llm = AnthropicLLM(settings(), client(FakeMessages(text="Done.")))
    assert asyncio.run(llm.prose("writer", "sys", "user", 1000)) == "Done."


def test_refusal_and_truncation_are_errors():
    with pytest.raises(Declined):
        asyncio.run(AnthropicLLM(settings(), client(FakeMessages(stop_reason="refusal"))).prose("writer", "s", "u", 9))
    with pytest.raises(EngineError):
        asyncio.run(AnthropicLLM(settings(), client(FakeMessages(stop_reason="max_tokens"))).prose("writer", "s", "u", 9))
    with pytest.raises(EngineError):
        asyncio.run(AnthropicLLM(settings(), client(FakeMessages(parsed=None))).structured("judges", "s", "u", Candidate, 9))


def test_fast_mode_falls_back_to_standard_on_rate_limit():
    msgs = FakeMessages(rate_limit_first=True)
    llm = AnthropicLLM(settings(CHOTTA_FAST="1"), client(msgs))
    assert asyncio.run(llm.prose("writer", "s", "u", 9)) == "An answer."
    assert msgs.seen[0]["speed"] == "fast" and "speed" not in msgs.seen[1]


def test_fast_mode_only_where_supported():
    msgs = FakeMessages()
    llm = AnthropicLLM(settings(CHOTTA_FAST="1", CHOTTA_MODEL_WRITER="claude-sonnet-5-5"), client(msgs))
    asyncio.run(llm.prose("writer", "s", "u", 9))
    assert "speed" not in msgs.seen[0] and msgs.seen[0]["model"] == "claude-sonnet-5-5"


def test_wire_format_through_the_real_sdk():
    """The real SDK end to end, with the network swapped for a mock: what goes out, and what comes back."""
    import json

    httpx2 = pytest.importorskip("httpx2")
    from chotta_bheem.schemas import FarField

    sent = []

    def handler(request):
        sent.append((request.headers, json.loads(request.content)))
        reply = FarField(field="mycology", bridge="b", fit=3, distance=2).model_dump_json()
        return httpx2.Response(
            200,
            json={
                "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
                "content": [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": reply}],
                "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 9},
            },
        )

    real = anthropic.AsyncAnthropic(
        api_key="sk-ant-test", max_retries=0, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    )
    out = asyncio.run(AnthropicLLM(settings(), real).structured("judges", "sys", "user", FarField, 4000))
    assert out == FarField(field="mycology", bridge="b", fit=3, distance=2)
    headers, body = sent[0]
    assert FALLBACK_BETA in headers["anthropic-beta"]
    assert body["fallbacks"] == "default" and body["model"] == "claude-opus-5-5"
    assert body["output_config"]["effort"] == "medium"
    assert body["output_config"]["format"]["type"] == "json_schema"
    schema = body["output_config"]["format"]["schema"]
    assert schema["additionalProperties"] is False and schema["properties"]["fit"]["enum"] == [0, 1, 2, 3]
    assert not {"temperature", "top_p", "top_k", "thinking"} & set(body)


def test_no_credentials_at_all_is_named_as_such(monkeypatch, tmp_path):
    """The real SDK, no key, no token, no signed-in profile: it fails building headers, before any network."""
    import os

    for var in [v for v in os.environ if v.startswith("ANTHROPIC_")]:
        monkeypatch.delenv(var)
    for var in ("HOME", "XDG_CONFIG_HOME", "APPDATA"):
        monkeypatch.setenv(var, str(tmp_path))
    llm = AnthropicLLM(settings(), anthropic.AsyncAnthropic(max_retries=0))
    with pytest.raises(MissingCredentials):
        asyncio.run(llm.prose("writer", "s", "u", 9))


def test_settings_from_env():
    s = settings(CHOTTA_MODEL="claude-sonnet-5-5", CHOTTA_MODEL_WRITER="claude-opus-5-5", CHOTTA_EFFORT_JUDGES="HIGH")
    assert s.models["columns"] == "claude-sonnet-5-5" and s.models["writer"] == "claude-opus-5-5"
    assert s.efforts["judges"] == "high"
    with pytest.raises(ValueError):
        settings(CHOTTA_EFFORT_WRITER="ludicrous")
    assert dataclasses.replace(s, trace_dir="x").trace_dir == "x"


def test_deadline_from_env():
    assert settings().deadline == 225.0
    assert settings(CHOTTA_DEADLINE="90").deadline == 90.0
    assert settings(CHOTTA_DEADLINE="off").deadline is None
    assert settings(CHOTTA_DEADLINE="0").deadline is None
    with pytest.raises(ValueError, match="CHOTTA_DEADLINE"):
        settings(CHOTTA_DEADLINE="soon")
