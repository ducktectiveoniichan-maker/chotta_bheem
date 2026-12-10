"""The host engine: no key and no model calls. The calling model does the generating."""

import asyncio
import json
import re

import pytest
from mcp import Client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from chotta_bheem import critic
from chotta_bheem.config import Settings
from chotta_bheem.host import EXPIRED, INSTRUCTIONS, NAME_OF, PRESENT, Runs
from chotta_bheem.lattice import BY_ID
from chotta_bheem.remote import HttpConfig, build_app
from chotta_bheem.server import build_server
from fakes import CAUSAL, FRAME, GOOD, LEAKY, PREMISE, REPORTS, STAKES, STILL_LEAKY
from test_remote import free_port, running

RUN = re.compile(r'run "([0-9a-f]{8})"')
CELL_IDS = re.compile(r"\b(?:home|rival|far)\.(?:base|next|break)\b")
POSITIONS = {NAME_OF[cell]: rep.model_dump() for cell, rep in REPORTS.items()}


def named(model) -> dict:
    """The review as a host writes it: positions by plain name, not engine id."""
    text = json.dumps(model.model_dump())
    for cell, name in NAME_OF.items():
        text = text.replace(f'"{cell}"', f'"{name}"')
    return json.loads(text)


def host_settings(**env) -> Settings:
    return Settings.from_env(env)


def text(result) -> str:
    return result.content[0].text


async def act(client, drafts=(GOOD,), causal=None, stakes=None):
    out = {"unfold": await client.call_tool("unfold", {"premise": PREMISE})}
    run = RUN.search(text(out["unfold"])).group(1)
    out["frame"] = await client.call_tool("unfold_frame", {"run": run, "frame": FRAME.model_dump()})
    out["positions"] = await client.call_tool("unfold_positions", {"run": run, "positions": POSITIONS})
    review = {"run": run, "causal": causal or named(CAUSAL), "stakes": stakes or named(STAKES)}
    out["review"] = await client.call_tool("unfold_review", review)
    out["finish"] = [await client.call_tool("unfold_finish", {"run": run, "draft": d}) for d in drafts]
    out["run"] = run
    return out


def perform(settings=None, **kw):
    server = build_server(settings or host_settings())

    async def go():
        async with Client(server) as client:
            return await act(client, **kw)

    return asyncio.run(go())


def test_no_key_means_the_host_engine():
    assert host_settings().engine == "host"
    assert host_settings(ANTHROPIC_API_KEY="sk-ant-x").engine == "api"
    assert host_settings(ANTHROPIC_AUTH_TOKEN="t").engine == "api"
    assert host_settings(ANTHROPIC_API_KEY="sk-ant-x", CHOTTA_ENGINE="host").engine == "host"
    assert host_settings(CHOTTA_ENGINE="api").engine == "api"
    with pytest.raises(ValueError, match="CHOTTA_ENGINE"):
        host_settings(CHOTTA_ENGINE="vibes")


def test_five_tools_and_nothing_backstage_in_their_faces():
    """What a connector listing shows: names, titles, descriptions, instructions.

    The input schemas and step results carry working vocabulary on purpose: the
    calling model has to be handed the method. The answer it ends with does not.
    """
    server = build_server(host_settings())

    async def go():
        async with Client(server) as client:
            return (await client.list_tools()).tools

    tools = asyncio.run(go())
    assert [t.name for t in tools] == ["unfold", "unfold_frame", "unfold_positions", "unfold_review", "unfold_finish"]
    face = " ".join([INSTRUCTIONS] + [f"{t.name} {t.title} {t.description}" for t in tools])
    assert not [m.group(0) for p in critic.HARD_LEAKS for m in re.finditer(p, face, re.I)]
    assert "\N{EM DASH}" not in face and "\N{EN DASH}" not in face


def test_a_premise_comes_back_finished():
    out = perform()
    final = out["finish"][-1]
    assert not final.is_error
    assert text(final) == f"{PRESENT}\n\n{critic.finish(GOOD)}"
    for key in ("unfold", "frame", "positions", "review"):
        assert not out[key].is_error, text(out[key])


def test_every_brief_names_the_next_call_and_only_plain_names():
    out = perform()
    run = out["run"]
    nexts = {"unfold": "unfold_frame", "frame": "unfold_positions", "positions": "unfold_review", "review": "unfold_finish"}
    for key, call in nexts.items():
        brief = text(out[key])
        assert f'call {call} with run "{run}"' in brief
        assert not CELL_IDS.search(brief), key
        assert "\N{EM DASH}" not in brief


def test_each_position_carries_its_ceiling():
    brief = text(perform()["frame"])
    for name, cell in [(n, c) for c, n in NAME_OF.items()]:
        cap = BY_ID[cell].tail_cap
        assert f"- {name} (ceiling {'none, take the strongest' if cap >= 0.99 else f'{cap:.2f}'})" in brief


def test_the_writing_plan_holds_only_what_survived():
    plan = text(perform()["review"])
    assert "Points, in order" in plan
    assert "doubles" not in plan and "spore traders" not in plan  # a false claim and its only player
    for word in (r"\btail\b", r"\bradius\b", r"\blattice\b", r"\bstance\b", r"0\.25", r"1\.25", r"0\.75"):
        assert not re.search(word, plan), word


def test_a_leaky_draft_gets_one_round_of_fixes():
    first, second = perform(drafts=(LEAKY, GOOD))["finish"]
    assert not first.is_error and text(first).startswith("One round of fixes first.")
    assert "Problems:" in text(first)
    assert text(second) == f"{PRESENT}\n\n{critic.finish(GOOD)}"


def test_a_leak_that_survives_the_fixes_is_cut_out():
    final = text(perform(drafts=(LEAKY, STILL_LEAKY))["finish"][-1])
    assert final.startswith(PRESENT)
    assert "lattice" not in final.lower() and "markovian" not in final.lower()
    assert "Your family absorbs the swings" in final


def test_engine_ids_are_understood_too():
    out = perform(causal=CAUSAL.model_dump(), stakes=STAKES.model_dump())
    assert text(out["finish"][-1]).startswith(PRESENT)


def test_runs_expire_steps_keep_their_order_and_bad_payloads_say_why():
    server = build_server(host_settings())

    async def go():
        async with Client(server) as client:
            missing = await client.call_tool("unfold_frame", {"run": "deadbeef", "frame": FRAME.model_dump()})
            started = await client.call_tool("unfold", {"premise": PREMISE})
            run = RUN.search(text(started)).group(1)
            early = await client.call_tool("unfold_positions", {"run": run, "positions": POSITIONS})
            await client.call_tool("unfold_frame", {"run": run, "frame": FRAME.model_dump()})
            broken = await client.call_tool("unfold_positions", {"run": run, "positions": {"case_for": POSITIONS["case_for"]}})
            return missing, early, broken

    missing, early, broken = asyncio.run(go())
    assert missing.is_error and text(missing) == EXPIRED
    assert early.is_error and "unfold_frame comes first" in text(early)
    assert broken.is_error and "what_follows" in text(broken)


def test_a_finished_run_is_closed():
    server = build_server(host_settings())

    async def go():
        async with Client(server) as client:
            out = await act(client)
            return await client.call_tool("unfold_finish", {"run": out["run"], "draft": GOOD})

    again = asyncio.run(go())
    assert again.is_error and text(again) == EXPIRED


def test_the_run_store_forgets():
    runs = Runs(ttl=60, cap=2)
    a, b, c = (runs.open(None, "standard") for _ in range(3))
    assert runs.get(a.id) is None and runs.get(c.id) is c
    runs.ttl = -1
    assert runs.get(c.id) is None


def test_trace_is_written_when_a_run_finishes(tmp_path):
    import dataclasses

    perform(settings=dataclasses.replace(host_settings(), trace_dir=str(tmp_path)))
    (path,) = tmp_path.glob("*.json")
    trace = json.loads(path.read_text(encoding="utf-8"))
    assert trace["engine"] == "host" and trace["final"] == critic.finish(GOOD) and trace["route"]


@pytest.mark.parametrize("mode", ["legacy", "auto"])
def test_the_whole_act_over_http_with_no_token_and_no_key(mode):
    port = free_port()
    app = build_app(host_settings(), HttpConfig(host="127.0.0.1", port=port))
    with running(app, port) as base:

        async def go():
            async with create_mcp_http_client() as http:
                async with Client(streamable_http_client(f"{base}/mcp", http_client=http), mode=mode) as client:
                    return await act(client)

        final = asyncio.run(go())["finish"][-1]
    assert text(final) == f"{PRESENT}\n\n{critic.finish(GOOD)}"


def test_a_public_host_engine_takes_any_hostname():
    """Bound beyond localhost with no token, a tunnel's hostname gets through: nothing to spend, nothing to pin."""
    import httpx2

    from test_remote import INIT, STREAMABLE

    port = free_port()
    app = build_app(host_settings(), HttpConfig(host="0.0.0.0", port=port))
    with running(app, port) as base:
        r = httpx2.post(f"{base}/mcp", json=INIT, headers={**STREAMABLE, "Host": "abc.trycloudflare.com"})
    assert r.status_code == 200 and "protocolVersion" in r.text
