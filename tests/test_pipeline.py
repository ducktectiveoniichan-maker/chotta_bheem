import asyncio
import re

import pytest

from chotta_bheem import critic, prompts
from chotta_bheem.config import DEPTHS
from chotta_bheem.conviction import Conviction
from chotta_bheem.lattice import BY_ID
from chotta_bheem.llm import Declined, EngineError
from chotta_bheem.pipeline import ORDER, assemble, plan_route, unfold
from fakes import CAUSAL, GOOD, LEAKY, PREMISE, REPORTS, STAKES, STILL_LEAKY, FakeLLM

CELL_IDS = re.compile(r"\b(?:home|rival|far)\.(?:base|next|break)\b")


def run(llm, **kw):
    return asyncio.run(unfold(llm, PREMISE, **kw))


def test_the_act_end_to_end():
    llm = FakeLLM()
    out = run(llm)
    assert out.text == critic.finish(GOOD)
    assert not critic.needs_revision(critic.audit(out.text, DEPTHS["standard"]["words"], "lean"))
    k_min, k_max = DEPTHS["standard"]["k"]
    assert k_min <= len(out.trace["route"]) <= k_max
    assert set(out.trace["route"]) <= set(ORDER)
    assert out.trace["conviction"]["label"] in prompts.CONVICTIONS
    assert [r for r, _, _ in llm.calls].count("columns") == 9


def test_every_position_gets_its_own_job_and_ceiling():
    llm = FakeLLM()
    run(llm)
    columns = llm.prompts_for("columns")
    assert len({user for _, user in columns}) == 9
    systems = [system for system, _ in columns]
    assert sum("p at or below" in s for s in systems) == 8  # every position but the home case reaches for the tail
    for cid in ORDER:
        cap = BY_ID[cid].tail_cap
        if cap < 0.99:
            assert any(f"p at or below {cap:.2f}" in s for s in systems), cid


def test_the_writer_never_sees_the_machinery():
    llm = FakeLLM()
    run(llm)
    (system, brief), = llm.prompts_for("writer")
    assert not CELL_IDS.search(brief)
    for word in (r"\btail\b", r"\bradius\b", r"\blattice\b", r"\bstance\b", r"\bp ?=", r"0\.25", r"1\.25", r"0\.75"):
        assert not re.search(word, brief), word


def test_false_claims_never_reach_the_writer():
    llm = FakeLLM()
    out = run(llm)
    (_, brief), = llm.prompts_for("writer")
    assert "doubles" not in brief and "spore traders" not in brief
    if "home.break" in out.trace["route"]:
        assert "do not state as fact: Typical first-year utilisation is around fifty percent" in brief


def test_a_leaky_draft_is_revised_once():
    llm = FakeLLM(drafts=[LEAKY], revisions=[GOOD])
    out = run(llm)
    assert len(llm.prompts_for("writer")) == 2
    assert out.text == critic.finish(GOOD)
    assert out.trace["issues"]
    assert "\u2014" not in out.text


def test_a_leak_that_survives_revision_is_cut_out():
    llm = FakeLLM(drafts=[LEAKY], revisions=[STILL_LEAKY])
    out = run(llm)
    assert "lattice" not in out.text.lower()
    assert "Your family absorbs the swings" in out.text


def test_one_lost_position_is_survivable():
    out = run(FakeLLM(fail_cells=("far.break",)))
    assert "far.break" not in out.trace["columns"]
    assert out.text


def test_too_many_lost_positions_stop_the_act():
    with pytest.raises(EngineError):
        run(FakeLLM(fail_cells=("home.base", "home.next", "rival.base", "rival.next", "far.base")))


def test_a_lost_stakes_review_is_survivable():
    out = run(FakeLLM(fail_stakes=True))
    assert out.trace["stakes"] is None
    assert out.text


def test_a_declined_writer_propagates():
    with pytest.raises(Declined):
        run(FakeLLM(fail_writer=Declined("writer declined")))


def test_trace_survives_a_failure():
    trace = {}
    with pytest.raises(EngineError):
        asyncio.run(unfold(FakeLLM(fail_causal=EngineError("review failed")), PREMISE, trace=trace))
    assert trace["frame"] and len(trace["columns"]) == 9


def test_stakes_need_a_true_claim_underneath():
    nodes, notes = assemble(dict(REPORTS), CAUSAL, STAKES)
    kept = {n.id for n in nodes}
    assert "far.next" not in kept and "rival.next" not in kept
    players = {p.player for n in nodes for p in n.players}
    assert "spore traders" not in players           # its only claim was false
    assert "a rival recruiter" in players           # its claim was a duplicate: handed to the original
    assert "first clients" not in players           # matters 0: fluff
    assert "current employer" in players            # matters 1, but first-order and locked
    recruiter_home = next(n.id for n in nodes for p in n.players if p.player == "a rival recruiter")
    assert recruiter_home == "rival.base"


@pytest.mark.parametrize("depth", sorted(DEPTHS))
def test_route_length_follows_depth(depth):
    nodes, _ = assemble(dict(REPORTS), CAUSAL, STAKES)
    route = plan_route(nodes, CAUSAL, Conviction(0.7, "lean"), depth)
    k_min, k_max = DEPTHS[depth]["k"]
    assert k_min <= len(route) <= min(k_max, len(nodes))
    assert len({n.id for n in route}) == len(route)


def test_no_revision_when_the_clock_is_short():
    llm = FakeLLM(drafts=[LEAKY], revisions=[GOOD])
    out = run(llm, deadline=1.0)  # less time left than a revision needs
    assert len(llm.prompts_for("writer")) == 1
    assert out.trace["revision"] == "skipped: out of time"
    assert "markovian" not in out.text.lower() and "\N{EM DASH}" not in out.text
    assert "Your family absorbs the swings" in out.text
