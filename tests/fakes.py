"""A scripted stand-in for Claude, so the whole act runs offline and deterministically."""

from __future__ import annotations

from collections import defaultdict

from chotta_bheem import prompts
from chotta_bheem.llm import EngineError
from chotta_bheem.schemas import (
    AnchorCheck,
    Candidate,
    CausalReview,
    ColumnReport,
    FarField,
    Frame,
    Judgment,
    Link,
    Player,
    Stake,
    StakeReview,
)

PREMISE = "I want to quit my stable engineering job to freelance. Should I?"

FRAME = Frame(
    language="English",
    kind="decision",
    subject="the asker",
    proposition="Quitting a stable engineering job to freelance is right for the asker.",
    native_field="career economics",
    native_frame="Weighs expected income against risk, skill growth and optionality.",
    rival_position="Stability compounds: seniority, pension and steady learning outweigh freelance upside",
    rival_holder="a senior engineering manager",
    far_candidates=[
        FarField(field="forest ecology", bridge="Seedlings wait for a canopy gap.", fit=3, distance=2),
        FarField(field="options pricing", bridge="Waiting has value while volatility is high.", fit=2, distance=3),
        FarField(field="chess", bridge="Tempo versus position.", fit=1, distance=3),
        FarField(field="mycology", bridge="A fungus reaches the next log before it leaves the old one.", fit=3, distance=3),
    ],
    stakes_hint=["the asker", "current employer", "first clients"],
)

FAR = prompts.choose_far_field(FRAME)
JOB_TO_CELL = {job: cid for cid, job in prompts.jobs(FRAME, FAR).items()}


def _report(claim: str, gains: list[Stake], pays: list[Stake], anchors: list[str] | None = None) -> ColumnReport:
    return ColumnReport(
        candidates=[
            Candidate(idea="the obvious version", p=0.7),
            Candidate(idea="a sharper version", p=0.3),
            Candidate(idea="an odd version", p=0.1),
            Candidate(idea="a wild version", p=0.05),
        ],
        chosen=2,
        claim=claim,
        anchors=anchors or [],
        gains=gains,
        pays=pays,
    )


ASKER = "the asker"
EMPLOYER = "current employer"
CLIENTS = "first clients"
FAMILY = "the asker's family"
RECRUITER = "a rival recruiter"

REPORTS = {
    "home.base": _report(
        "Scarce engineering skills sell at a premium once they are sold directly. Contract rates for niche work "
        "often run well above the salaried equivalent.",
        [Stake(player=ASKER, how="keeps the margin an employer used to take", order=1)],
        [Stake(player=EMPLOYER, how="loses a reliable engineer", order=1)],
        ["Contract rates for niche engineering exceed salaried pay"],
    ),
    "home.next": _report(
        "If the premium is real, the binding constraint becomes pipeline, not skill. Whoever controls client flow "
        "controls income, so the first year is a sales job wearing an engineer's badge.",
        [Stake(player=CLIENTS, how="get senior attention at a contractor's price", order=2)],
        [Stake(player=ASKER, how="spends a third of the week selling", order=1)],
    ),
    "home.break": _report(
        "The premium hides utilisation. A freelancer billing half the year at a high rate earns less than the salary "
        "they left, and the gaps arrive exactly when savings are thinnest.",
        [],
        [Stake(player=FAMILY, how="absorbs the income swings", order=2)],
        ["Typical first-year utilisation is around fifty percent"],
    ),
    "rival.base": _report(
        "Seniority and pension vesting are back-loaded rewards. Leaving in year two forfeits the part of the deal "
        "that only pays out to people who stay.",
        [Stake(player=EMPLOYER, how="keeps institutional knowledge", order=1)],
        [Stake(player=ASKER, how="forfeits unvested pension", order=1)],
    ),
    "rival.next": _report(
        "Pension vesting is back-loaded, so staying pays more each year. The longer someone stays, the more the "
        "pension vesting rewards them for staying.",
        [Stake(player=RECRUITER, how="poaches a frustrated engineer later at a discount", order=2)],
        [],
    ),
    "rival.break": _report(
        "Stability is an illusion when the employer can restructure at will. A layoff converts the safe path into "
        "the risky one overnight, without the upside.",
        [Stake(player=ASKER, how="stops pricing a guarantee that does not exist", order=1)],
        [],
    ),
    "far.base": _report(
        "A fungus never abandons the log it feeds on until its threads have reached the next one. It grows into "
        "the new food while still drawing on the old.",
        [Stake(player=ASKER, how="keeps the salary while the network grows", order=1)],
        [Stake(player=EMPLOYER, how="pays for a side network it never sees", order=1)],
    ),
    "far.next": _report(
        "Mycelium that bridges two logs always doubles its biomass within a season, so the asker's income doubles "
        "in the first year.",
        [Stake(player="spore traders", how="profit from the doubling", order=2)],
        [],
        ["Mycelium doubles biomass every season"],
    ),
    "far.break": _report(
        "Fungi do not have rent. The analogy breaks at fixed costs: a person cannot pause their metabolism between "
        "logs, so the overlap period must be funded.",
        [],
        [Stake(player=FAMILY, how="funds the overlap period", order=2)],
    ),
}

CAUSAL = CausalReview(
    anchor_checks=[
        AnchorCheck(node="home.base", anchor="Contract rates for niche engineering exceed salaried pay", status="solid"),
        AnchorCheck(node="home.break", anchor="Typical first-year utilisation is around fifty percent", status="shaky"),
        AnchorCheck(node="far.next", anchor="Mycelium doubles biomass every season", status="false"),
    ],
    judgments=[
        Judgment(node="home.base", verdict="keep", cut_reason="none", duplicate_of="", truth=3, surprise=1, weight=2,
                 direction="for", gist="Scarce skills earn more when sold directly."),
        Judgment(node="home.next", verdict="keep", cut_reason="none", duplicate_of="", truth=3, surprise=2, weight=3,
                 direction="reframe", gist="The first year is a sales job, not an engineering job."),
        Judgment(node="home.break", verdict="keep", cut_reason="none", duplicate_of="", truth=2, surprise=2, weight=3,
                 direction="against", gist="Low utilisation can erase the premium entirely."),
        Judgment(node="rival.base", verdict="keep", cut_reason="none", duplicate_of="", truth=3, surprise=1, weight=2,
                 direction="against", gist="Leaving early forfeits back-loaded rewards."),
        Judgment(node="rival.next", verdict="cut", cut_reason="duplicate", duplicate_of="rival.base", truth=2,
                 surprise=0, weight=1, direction="against", gist="Staying pays more each year."),
        Judgment(node="rival.break", verdict="keep", cut_reason="none", duplicate_of="", truth=2, surprise=2, weight=2,
                 direction="for", gist="A layoff turns the safe path risky without the upside."),
        Judgment(node="far.base", verdict="keep", cut_reason="none", duplicate_of="", truth=3, surprise=3, weight=3,
                 direction="for", gist="Grow into the next source of income before leaving the current one."),
        Judgment(node="far.next", verdict="cut", cut_reason="false", duplicate_of="", truth=0, surprise=2, weight=0,
                 direction="for", gist="Income doubles in year one."),
        Judgment(node="far.break", verdict="keep", cut_reason="none", duplicate_of="", truth=3, surprise=2, weight=2,
                 direction="against", gist="Unlike a fungus, a person has rent during the overlap."),
    ],
    links=[
        Link(a="far.base", b="home.next", bridge="growing the network first", strength=3),
        Link(a="home.next", b="home.break", bridge="pipeline decides utilisation", strength=3),
        Link(a="home.break", b="far.break", bridge="who pays for the gaps", strength=2),
        Link(a="home.base", b="far.base", bridge="the premium needs a network", strength=2),
        Link(a="rival.base", b="rival.break", bridge="how safe stability is", strength=2),
    ],
    hinge="The niche keeps paying a premium long enough to fund the overlap.",
    peak="far.base",
)

STAKES = StakeReview(
    players=[
        Player(player=ASKER, order=1, gains="keeps the margin; keeps the salary while the network grows",
               pays="sells a third of the week; forfeits unvested pension",
               sources=["home.base", "home.next", "rival.base", "far.base"], matters=3, hurts=True,
               verdict="lock", cut_reason="none"),
        Player(player=EMPLOYER, order=1, gains="keeps institutional knowledge", pays="loses a reliable engineer",
               sources=["home.base", "rival.base", "far.base"], matters=1, hurts=False, verdict="lock",
               cut_reason="none"),
        Player(player=FAMILY, order=2, gains="", pays="absorbs the income swings and funds the overlap",
               sources=["home.break", "far.break"], matters=3, hurts=True, verdict="lock", cut_reason="none"),
        Player(player=RECRUITER, order=2, gains="poaches a frustrated engineer later", pays="",
               sources=["rival.next"], matters=2, hurts=False, verdict="lock", cut_reason="none"),
        Player(player="spore traders", order=2, gains="profit from the doubling", pays="",
               sources=["far.next"], matters=2, hurts=False, verdict="lock", cut_reason="none"),
        Player(player=CLIENTS, order=2, gains="senior attention at a contractor's price", pays="",
               sources=["home.next"], matters=0, hurts=False, verdict="cut", cut_reason="fluff"),
    ],
    sharpest_pain="Your family carries the gaps, not you.",
)

GOOD = """\
**Quit, but not yet: land the first paying clients while the salary still arrives.**

The case for going is real. Scarce engineering skills earn more when you sell them directly, and the margin your employer keeps today would become yours. That margin only shows up once clients know your name.

Names take time to spread. A fungus never leaves the log it feeds on until its threads reach the next one, and a freelance career grows the same way: the network goes out first, the income follows. Your first year will feel like sales, not engineering.

Sales decides how often you bill. Bill half the year and the premium disappears, and the empty months tend to land when savings run thin. Your family absorbs those swings long before you feel them, so they need a say in the timing.

**The hinge:** this holds only while your niche keeps paying a premium; if rates fall, stay put.
**The move:** sign one paying client this quarter, evenings only, before you hand in notice."""

LEAKY = (
    "**Quit, but not yet.**\n\n"
    "Let's walk the Markovian path the analysts traced \u2014 from the rival position to the far field. "
    "The case for going is real. Scarce skills earn more when sold directly.\n\n"
    "A fungus never leaves one log until it reaches the next. Your family absorbs the swings.\n\n"
    "**The hinge:** the niche keeps paying.\n"
    "**The move:** sign one client this quarter."
)

STILL_LEAKY = (
    "**Quit, but not yet.**\n\n"
    "The lattice of options says wait. The case for going is real, and scarce skills earn more when sold "
    "directly. A fungus never leaves one log until it reaches the next.\n\n"
    "Your family absorbs the swings, so they need a say in the timing.\n\n"
    "**The hinge:** the niche keeps paying.\n"
    "**The move:** sign one client this quarter."
)


class FakeLLM:
    """Plays every stage from the fixtures above and records what it was asked."""

    def __init__(
        self,
        *,
        drafts: list[str] | None = None,
        revisions: list[str] | None = None,
        fail_cells: tuple[str, ...] = (),
        fail_stakes: bool = False,
        fail_causal: BaseException | None = None,
        fail_writer: BaseException | None = None,
    ) -> None:
        self.usage: dict[str, dict[str, int]] = defaultdict(lambda: {"calls": 0, "input": 0, "output": 0})
        self.calls: list[tuple[str, str, str]] = []
        self.drafts = list(drafts or [GOOD])
        self.revisions = list(revisions or [GOOD])
        self.fail_cells = fail_cells
        self.fail_stakes = fail_stakes
        self.fail_causal = fail_causal
        self.fail_writer = fail_writer

    def _log(self, role: str, system: str, user: str) -> None:
        self.calls.append((role, system, user))
        self.usage[role]["calls"] += 1

    async def structured(self, role, system, user, schema, max_tokens):
        self._log(role, system, user)
        if schema is Frame:
            return FRAME
        if schema is ColumnReport:
            cid = JOB_TO_CELL[user.rsplit("Your position: ", 1)[1]]
            if cid in self.fail_cells:
                raise EngineError(f"{cid} failed")
            return REPORTS[cid]
        if schema is CausalReview:
            if self.fail_causal is not None:
                raise self.fail_causal
            return CAUSAL
        if schema is StakeReview:
            if self.fail_stakes:
                raise EngineError("stakes failed")
            return STAKES
        raise AssertionError(f"unexpected schema {schema}")

    async def prose(self, role, system, user, max_tokens):
        self._log(role, system, user)
        if system == prompts.WRITER_SYSTEM:
            if self.fail_writer is not None:
                raise self.fail_writer
            return self.drafts.pop(0)
        if system == prompts.REVISER_SYSTEM:
            return self.revisions.pop(0)
        raise AssertionError("unexpected prose call")

    def prompts_for(self, role: str) -> list[tuple[str, str]]:
        return [(s, u) for r, s, u in self.calls if r == role]
