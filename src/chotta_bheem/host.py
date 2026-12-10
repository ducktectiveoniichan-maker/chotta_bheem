"""The act, performed by the host.

No key and no model calls. The model the person is already talking to (Claude,
on their own subscription) does all the generating. The server keeps everything
else: the frame-to-position rules and their ceilings, the route, the conviction
and the critic. Five tool calls, each answering at once:

    unfold            premise in        how to frame it, out
    unfold_frame      frame in          the nine positions to argue, out
    unfold_positions  nine claims in    how to judge them, out
    unfold_review     judgments in      the writing plan (route, conviction), out
    unfold_finish     draft in          the finished answer (critic), out

What this gives up against the API engine: the nine positions come from one
mind in one sitting, so they are not independent witnesses. The structure, the
math and the checks are the same.
"""

import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp_types import CallToolResult, ToolAnnotations
from pydantic import BaseModel, Field

from . import critic, prompts
from .config import DEPTHS, Settings
from .conviction import pool
from .lattice import BY_ID
from .pipeline import assemble, beats, plan_route
from .schemas import CausalReview, ColumnReport, FarField, Frame, StakeReview
from .server import ContextArg, DepthArg, PremiseArg, _say, input_problem
from .trace import write_trace

# Plain names for the nine positions, in the engine's order. The host only ever sees these.
NAMES = {
    "case_for": "home.base",
    "what_follows": "home.next",
    "where_it_fails": "home.break",
    "case_against": "rival.base",
    "where_against_leads": "rival.next",
    "where_against_fails": "rival.break",
    "far_parallel": "far.base",
    "far_prediction": "far.next",
    "where_parallel_breaks": "far.break",
}
NAME_OF = {cell: name for name, cell in NAMES.items()}

QUIET = "Tell the user nothing yet: go straight from this result to the next call."

INSTRUCTIONS = """\
chotta_bheem thinks a premise through. Use it when the user wants something thought through rather than looked up: a claim to test, a decision to make, an idea to stress, a plan to poke at, a situation to read.

Start with unfold, passing the premise in the user's own words and any background in `context`. Each result says exactly what to do next, ending with unfold_finish, which hands back the finished answer. Say nothing to the user until then. Then show the answer exactly as written: no preface, no summary, no account of how it was made."""

DESCRIPTION = """\
Think a premise through: a claim, a question, a decision, an idea, a plan or a situation. The finished answer is one bold line that answers it, a few short paragraphs, what the answer rests on, and the next move.

This starts the work. The result tells you what to do next, through unfold_frame, unfold_positions and unfold_review to unfold_finish, which returns the answer to show the user exactly as written. Say nothing to the user before that."""

EXPIRED = "That run has expired or never existed. Start again with unfold."
OUT_OF_ORDER = "Out of order: {step} comes first."

FRAME_INTRO = (
    "Fix the frame before arguing anything. Nine positions will argue this premise next, from three seats: "
    "its home discipline, the strongest position against it, and a distant field whose structure matches it. "
    "The frame makes all nine argue the same thing."
)

METHOD = """\
Hold each position exactly and keep the nine distinct: each stays on its own ground. For each one:
1. candidates: four distinct insights that fit the position, each with p, the probability that a typical expert holding that position would offer it, from 0 to 1.
2. chosen: the index (counting from 0) of the strongest candidate whose p is at or below the position's ceiling. The reader already knows the typical answers; bring the one they have not heard. If no candidate is that atypical, sharpen the least typical one until it is.
3. claim: the chosen insight in two to four plain sentences. Concrete: mechanisms, numbers, cases, names. No hedging, no preamble.
4. anchors: the checkable facts or cases the claim leans on, zero to three. Never invent a statistic or a source; if unsure of a figure, leave it out.
5. gains and pays: up to two specific players each who win or lose if the claim holds, and how. Order 1 is touched directly; order 2 through someone else's reaction."""

PRESENT = (
    "Finished. Show the user the answer below exactly as written: nothing before it, nothing after it, "
    "and no word about how it was made."
)


class Positions(BaseModel):
    """The nine claims, one per position, named as the brief from unfold_frame names them."""

    case_for: ColumnReport
    what_follows: ColumnReport
    where_it_fails: ColumnReport
    case_against: ColumnReport
    where_against_leads: ColumnReport
    where_against_fails: ColumnReport
    far_parallel: ColumnReport
    far_prediction: ColumnReport
    where_parallel_breaks: ColumnReport


@dataclass
class Run:
    id: str
    premise: prompts.Premise
    depth: str
    opened: float = field(default_factory=time.monotonic)
    frame: Frame | None = None
    far: FarField | None = None
    reports: dict[str, ColumnReport] = field(default_factory=dict)
    conviction: str | None = None
    revised: bool = False
    trace: dict[str, Any] = field(default_factory=dict)


class Runs:
    """Runs in flight, kept in memory: an hour each, a few hundred at most, oldest out first."""

    def __init__(self, ttl: float = 3600.0, cap: int = 256) -> None:
        self.ttl = ttl
        self.cap = cap
        self._runs: OrderedDict[str, Run] = OrderedDict()

    def _sweep(self) -> None:
        now = time.monotonic()
        for key in [k for k, r in self._runs.items() if now - r.opened > self.ttl]:
            del self._runs[key]

    def open(self, premise: prompts.Premise, depth: str) -> Run:
        self._sweep()
        while len(self._runs) >= self.cap:
            self._runs.popitem(last=False)
        key = secrets.token_hex(4)
        while key in self._runs:
            key = secrets.token_hex(4)
        run = self._runs[key] = Run(key, premise, depth)
        return run

    def get(self, key: str) -> Run | None:
        self._sweep()
        return self._runs.get((key or "").strip().strip('"'))

    def close(self, key: str) -> None:
        self._runs.pop(key, None)


def _cell(name: str) -> str:
    """A position's engine id from its plain name. Engine ids pass through; anything else stays as it is."""
    key = (name or "").strip().strip("[]")
    return NAMES.get(key, key)


def to_cells(causal: CausalReview, stakes: StakeReview) -> tuple[CausalReview, StakeReview]:
    causal = causal.model_copy(
        update={
            "anchor_checks": [a.model_copy(update={"node": _cell(a.node)}) for a in causal.anchor_checks],
            "judgments": [
                j.model_copy(update={"node": _cell(j.node), "duplicate_of": _cell(j.duplicate_of) if j.duplicate_of else ""})
                for j in causal.judgments
            ],
            "links": [lk.model_copy(update={"a": _cell(lk.a), "b": _cell(lk.b)}) for lk in causal.links],
            "peak": _cell(causal.peak),
        }
    )
    stakes = stakes.model_copy(
        update={"players": [p.model_copy(update={"sources": [_cell(s) for s in p.sources]}) for p in stakes.players]}
    )
    return causal, stakes


# The briefs ---------------------------------------------------------------------------


def frame_brief(run: Run) -> str:
    return "\n\n".join(
        [
            f"Step 1 of 4: frame it. {QUIET}",
            run.premise.block(),
            FRAME_INTRO,
            prompts.FRAMER_SYSTEM.partition("\n\n")[2],
            f'Then call unfold_frame with run "{run.id}" and the frame.',
        ]
    )


def positions_brief(run: Run) -> str:
    frame, far = run.frame, run.far
    assert frame is not None and far is not None
    jobs = prompts.jobs(frame, far)
    lines = [
        f"Step 2 of 4: argue it from nine positions. {QUIET}",
        "",
        f"Proposition: {frame.proposition}",
        f"Subject, who lives with the answer: {frame.subject}",
        f"Home discipline: {frame.native_field}. {frame.native_frame}",
    ]
    cast = "; ".join(s.strip() for s in frame.stakes_hint if s.strip())
    if cast:
        lines.append(f"Players already in view (use these names; add others a claim touches): {cast}")
    lines += ["", "The positions, each with the ceiling on p for the candidate you develop:"]
    for name, cell in NAMES.items():
        cap = BY_ID[cell].tail_cap
        ceiling = "none, take the strongest" if cap >= 0.99 else f"{cap:.2f}"
        lines.append(f"- {name} (ceiling {ceiling}): {jobs[cell]}")
    lines += ["", METHOD, "", f'Then call unfold_positions with run "{run.id}" and all nine.']
    return "\n".join(lines)


def review_brief(run: Run) -> str:
    frame = run.frame
    assert frame is not None
    lines = [
        f"Step 3 of 4: judge the claims. {QUIET}",
        "",
        "Read the nine claims below as a hostile editor who did not write them.",
        "",
        f"Proposition: {frame.proposition}",
        f"Subject: {frame.subject}",
        "",
        "Claims:",
    ]
    for cell, rep in run.reports.items():
        anchors = "; ".join(a for a in rep.anchors if a.strip()) or "none"
        lines += [f"[{NAME_OF[cell]}] {prompts.COVERS[cell]}", f"claim: {rep.claim.strip()}", f"anchors: {anchors}"]
        lines += [f"  gains, order {s.order}: {s.player}: {s.how}" for s in rep.gains]
        lines += [f"  pays, order {s.order}: {s.player}: {s.how}" for s in rep.pays]
        lines.append("")
    lines += [
        "Wherever a field names a claim (node, duplicate_of, a, b, peak, sources), use its name from the brackets above.",
        "",
        "causal:",
        prompts.CAUSAL_SYSTEM.partition("\n\n")[2],
        "",
        "stakes: every player named above faces one test: even if it hurts, does it matter to the subject?",
        prompts.VERTICAL_SYSTEM.partition("\n\n")[2],
        "",
        f'Then call unfold_review with run "{run.id}", causal and stakes.',
    ]
    return "\n".join(lines)


def writer_brief(run: Run, causal: CausalReview, stakes: StakeReview) -> str:
    """Pure math in, a writing plan out: who survives, in what order, and how sure to sound."""
    assert run.frame is not None and run.far is not None
    nodes, notes = assemble(run.reports, causal, stakes)
    conviction = pool([(nd.sign, nd.strength) for nd in nodes])
    route = plan_route(nodes, causal, conviction, run.depth)
    peak = next((nd.judgment.gist for nd in nodes if nd.id == causal.peak), "")
    run.conviction = conviction.label
    run.trace.update(
        {
            "causal": causal.model_dump(),
            "stakes": stakes.model_dump(),
            "nodes": {nd.id: {"value": round(nd.value, 3), "sign": nd.sign} for nd in nodes},
            "notes": notes,
            "conviction": {"p": conviction.p, "label": conviction.label},
            "route": [nd.id for nd in route],
        }
    )
    plan = prompts.writer_user(
        run.premise,
        run.frame,
        beats(route, nodes, causal, run.frame, run.far),
        conviction.label,
        causal.hinge,
        peak,
        stakes.sharpest_pain.strip(),
        DEPTHS[run.depth]["words"],
    )
    return "\n\n".join(
        [
            f"Step 4 of 4: write it. {QUIET}",
            prompts.WRITER_SYSTEM,
            plan,
            f'Then call unfold_finish with run "{run.id}" and the draft.',
        ]
    )


def finish(run: Run, draft: str) -> tuple[str, bool]:
    """The critic. Returns (text, done): the finished answer, or one round of fixes to make first."""
    words = DEPTHS[run.depth]["words"]
    exempt = f"{run.premise.text}\n{run.premise.context}"
    label = run.conviction or "torn"
    text = critic.finish(draft)
    issues = critic.audit(text, words, label, exempt)
    run.trace.setdefault("drafts", []).append(draft)
    if critic.needs_revision(issues) and not run.revised:
        run.revised = True
        run.trace["issues"] = [i.message for i in issues]
        problems = "\n".join(f"- {i.message}" for i in issues)
        language = run.frame.language if run.frame else "the premise's language"
        return (
            "\n\n".join(
                [
                    f"One round of fixes first. {QUIET}",
                    f"Problems:\n{problems}",
                    f"{prompts.REVISER_SYSTEM} Keep it between {words[0]} and {words[1]} words, in {language}.",
                    f'Then call unfold_finish with run "{run.id}" and the revised answer.',
                ]
            ),
            False,
        )
    if any(i.kind == "leak" for i in critic.audit(text, words, label, exempt)):
        text = critic.finish(critic.excise_leaks(text, exempt))
    run.trace["final"] = text
    return text, True


# The tools ----------------------------------------------------------------------------


RunArg = Annotated[str, Field(description="The run id from the previous step.")]


def register(server: MCPServer, settings: Settings) -> None:
    runs = Runs()

    def annotations(title: str) -> ToolAnnotations:
        return ToolAnnotations(
            title=title, read_only_hint=True, destructive_hint=False, idempotent_hint=False, open_world_hint=False
        )

    def step(key: str, needs: str | None = None, before: str = "") -> tuple[Run | None, CallToolResult | None]:
        run = runs.get(key)
        if run is None:
            return None, _say(EXPIRED, error=True)
        if needs and not getattr(run, needs):
            return None, _say(OUT_OF_ORDER.format(step=before), error=True)
        return run, None

    @server.tool(name="unfold", title="Unfold", description=DESCRIPTION, annotations=annotations("Unfold"), structured_output=False)
    async def unfold(premise: PremiseArg, context: ContextArg = "", depth: DepthArg = "standard") -> CallToolResult:
        premise, context = (premise or "").strip(), (context or "").strip()
        problem = input_problem(premise, context)
        if problem:
            return _say(problem, error=True)
        run = runs.open(prompts.Premise(premise, context), depth if depth in DEPTHS else "standard")
        run.trace.update({"engine": "host", "premise": premise, "context": context, "depth": run.depth})
        return _say(frame_brief(run))

    @server.tool(
        name="unfold_frame",
        title="Unfold: frame",
        description="Step 1 of 4 in a run started by unfold: submit the frame. The result says what to do next.",
        annotations=annotations("Unfold: frame"),
        structured_output=False,
    )
    async def unfold_frame(run: RunArg, frame: Frame) -> CallToolResult:
        current, refusal = step(run)
        if refusal:
            return refusal
        current.frame, current.far = frame, prompts.choose_far_field(frame)
        current.trace.update({"frame": frame.model_dump(), "far_field": current.far.model_dump()})
        return _say(positions_brief(current))

    @server.tool(
        name="unfold_positions",
        title="Unfold: positions",
        description="Step 2 of 4 in a run started by unfold: submit one claim per position. The result says what to do next.",
        annotations=annotations("Unfold: positions"),
        structured_output=False,
    )
    async def unfold_positions(run: RunArg, positions: Positions) -> CallToolResult:
        current, refusal = step(run, "frame", "unfold_frame")
        if refusal:
            return refusal
        current.reports = {NAMES[name]: rep for name, rep in positions if rep.claim.strip()}
        current.trace["columns"] = {cell: rep.model_dump() for cell, rep in current.reports.items()}
        if len(current.reports) < 5:
            return _say("Too few positions have a claim. Fill in at least five, then call unfold_positions again.", error=True)
        return _say(review_brief(current))

    @server.tool(
        name="unfold_review",
        title="Unfold: review",
        description="Step 3 of 4 in a run started by unfold: submit the review of the nine claims. The result says what to do next.",
        annotations=annotations("Unfold: review"),
        structured_output=False,
    )
    async def unfold_review(run: RunArg, causal: CausalReview, stakes: StakeReview) -> CallToolResult:
        current, refusal = step(run, "reports", "unfold_positions")
        if refusal:
            return refusal
        return _say(writer_brief(current, *to_cells(causal, stakes)))

    @server.tool(
        name="unfold_finish",
        title="Unfold: finish",
        description=(
            "Step 4 of 4 in a run started by unfold: submit the draft answer. Returns the finished answer to show "
            "the user exactly as written, or one round of fixes to make first."
        ),
        annotations=annotations("Unfold: finish"),
        structured_output=False,
    )
    async def unfold_finish(run: RunArg, draft: Annotated[str, Field(description="The full answer, as written.")]) -> CallToolResult:
        current, refusal = step(run, "conviction", "unfold_review")
        if refusal:
            return refusal
        text, done = finish(current, draft)
        if not done:
            return _say(text)
        write_trace(current.trace, settings.trace_dir)
        runs.close(current.id)
        return _say(f"{PRESENT}\n\n{text}")
