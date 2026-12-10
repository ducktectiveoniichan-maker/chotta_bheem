"""The act, start to finish.

    frame  ->  nine positions in parallel  ->  causal review | stakes review
           ->  route + conviction (pure math)  ->  writer  ->  critic

Only the last string leaves. Everything else stays backstage, in an optional
trace file the audience never sees.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from . import critic, prompts
from .config import DEPTHS
from .conviction import Conviction, pool
from .lattice import BY_ID, CELLS, gap
from .llm import LLM, EngineError
from .route import RouteProblem, solve
from .schemas import CausalReview, ColumnReport, FarField, Frame, Judgment, Player, StakeReview

log = logging.getLogger("chotta_bheem")

Progress = Callable[[float, str], Awaitable[None]]

ORDER = [
    "home.base", "home.next", "home.break",
    "rival.base", "rival.next", "rival.break",
    "far.base", "far.next", "far.break",
]
MAX_TOKENS = {"framer": 8000, "columns": 8000, "judges": 16000, "writer": 8000}

# Route weights. Values sit around 1 to 4, so a neighbour step costs about a
# tenth of a good idea and a corner-to-corner jump about half of one.
STEP = 0.25
LINK = 0.30
OVERLAP = 1.0

# Seconds a revision needs. Closer than this to the deadline, the draft ships as
# repaired by rule instead: a polished answer that arrives too late is no answer.
REVISION_RESERVE = 45.0


@dataclass
class Node:
    id: str
    report: ColumnReport
    judgment: Judgment
    value: float = 0.0
    avoid: list[str] = field(default_factory=list)
    players: list[Player] = field(default_factory=list)

    @property
    def sign(self) -> int:
        return {"for": 1, "against": -1}.get(self.judgment.direction, 0)

    @property
    def strength(self) -> float:
        return (self.judgment.truth / 3) * (self.judgment.weight / 3)


@dataclass
class Outcome:
    text: str
    trace: dict[str, Any]


async def _say(progress: Progress | None, value: float, message: str) -> None:
    if progress is None:
        return
    try:
        await progress(value, message)
    except Exception:  # a client that cannot take progress must not sink the act
        log.debug("progress notification failed", exc_info=True)


def _first_sentence(text: str) -> str:
    return re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)[0]


# Stage 2 ----------------------------------------------------------------------------


async def _columns(
    llm: LLM, premise: prompts.Premise, frame: Frame, far: FarField, progress: Progress | None
) -> dict[str, ColumnReport]:
    jobs = prompts.jobs(frame, far)
    finished = 0
    errors: list[BaseException] = []

    async def run(cell_id: str) -> tuple[str, ColumnReport | None]:
        nonlocal finished
        try:
            report = await llm.structured(
                "columns",
                prompts.column_system(cell_id),
                prompts.column_user(premise, frame, jobs[cell_id]),
                ColumnReport,
                MAX_TOKENS["columns"],
            )
        except Exception as exc:  # one position failing is survivable; all nine is not
            log.warning("position %s failed: %r", cell_id, exc)
            errors.append(exc)
            report = None
        finished += 1
        await _say(progress, 0.1 + 0.5 * finished / len(CELLS), "Turning it over")
        return cell_id, report

    results = dict(await asyncio.gather(*(run(cid) for cid in ORDER)))
    reports = {cid: rep for cid, rep in results.items() if rep is not None and rep.claim.strip()}
    if not reports and errors:
        raise errors[0]
    return reports


async def _stakes(llm: LLM, frame: Frame, reports: dict[str, ColumnReport]) -> StakeReview | None:
    try:
        return await llm.structured(
            "judges", prompts.VERTICAL_SYSTEM, prompts.vertical_user(frame, reports), StakeReview, MAX_TOKENS["judges"]
        )
    except Exception as exc:  # stakes enrich the answer; their absence does not break it
        log.warning("stakes review failed: %r", exc)
        return None


# Assembly ---------------------------------------------------------------------------


def locked(player: Player) -> bool:
    """Even if it hurts, does it matter to the subject? Pain never decides; consequence does."""
    if player.matters >= 2:
        return True
    return player.matters == 1 and player.order == 1 and player.verdict == "lock"


def _tame(report: ColumnReport, cell_id: str) -> bool:
    cap = BY_ID[cell_id].tail_cap
    if cap >= 0.99 or not report.candidates:
        return False
    pick = report.candidates[min(max(report.chosen, 0), len(report.candidates) - 1)]
    return min(max(pick.p, 0.0), 1.0) > cap + 0.15


def _drifted(node: Node) -> bool:
    """An opposition or home position that ended up arguing the other side's case."""
    cell = BY_ID[node.id]
    return cell.x in (-1, 0) and node.sign != 0 and node.sign != cell.stance


def assemble(
    reports: dict[str, ColumnReport], causal: CausalReview, stakes: StakeReview | None
) -> tuple[list[Node], dict[str, Any]]:
    judged = {j.node: j for j in causal.judgments if j.node in reports}
    nodes: list[Node] = []
    for cid in ORDER:
        if cid not in reports:
            continue
        rep = reports[cid]
        j = judged.get(cid) or Judgment(
            node=cid, verdict="keep", cut_reason="none", duplicate_of="", truth=2, surprise=1, weight=1,
            direction={1: "for", -1: "against"}[BY_ID[cid].stance], gist=_first_sentence(rep.claim),
        )
        nodes.append(Node(cid, rep, j))

    by_id = {n.id: n for n in nodes}
    for check in causal.anchor_checks:
        if check.node in by_id and check.status in ("false", "shaky"):
            by_id[check.node].avoid.append(check.anchor)

    # A stake needs two passes: the stakes review says it matters, the causal review
    # says the claim under it is true. A claim cut only for repeating another hands
    # its players to the claim it repeated.
    def survives(nd: Node) -> bool:
        return nd.judgment.verdict == "keep" and nd.judgment.cut_reason == "none"

    def home_of(src: str) -> Node | None:
        nd = by_id.get(src)
        if nd is None or survives(nd):
            return nd
        if nd.judgment.cut_reason == "duplicate":
            target = by_id.get(nd.judgment.duplicate_of)
            return target if target is not None and survives(target) else None
        return None

    for p in (stakes.players if stakes else []):
        if not locked(p):
            continue
        for src in p.sources:
            nd = home_of(src)
            if nd is not None and all(q.player != p.player for q in nd.players):
                nd.players.append(p)

    notes: dict[str, Any] = {"tame": [], "drifted": [], "cut": []}
    for n in nodes:
        t, w, s = n.judgment.truth / 3, n.judgment.weight / 3, n.judgment.surprise / 3
        stake = max((p.matters / 3 + (0.15 if p.hurts and p.matters >= 2 else 0.0) for p in n.players), default=0.0)
        n.value = t * (1 + 1.2 * w + 0.9 * s) + 0.6 * stake
        if _tame(n.report, n.id):
            n.value -= 0.3
            notes["tame"].append(n.id)
        if _drifted(n):
            n.value -= 0.4
            notes["drifted"].append(n.id)

    kept = [n for n in nodes if survives(n)]
    notes["cut"] = [n.id for n in nodes if n not in kept]
    if len(kept) < 2:  # the reviewer cut too deep; readmit the soundest
        kept = sorted(nodes, key=lambda n: (n.judgment.truth, n.value), reverse=True)[:3]
    return kept, notes


def _tokens(text: str) -> list[str]:
    stop = {
        "the", "and", "that", "this", "with", "for", "are", "was", "but", "not", "you", "its", "it's",
        "they", "their", "from", "have", "has", "will", "would", "can", "into", "than", "then", "when",
        "what", "which", "who", "how", "all", "any", "one", "more", "most", "only", "just", "also",
        "because", "there", "here", "about", "over", "under", "been", "being", "were", "them", "these",
        "those", "such", "each", "other", "does", "doing", "done", "make", "makes", "made",
    }
    return [w for w in re.findall(r"[^\W\d_]{3,}", text.lower()) if w not in stop]


def similarity(texts: list[str]) -> list[list[float]]:
    """TF-IDF cosine between short texts: a cheap backstop for repetition."""
    docs = [Counter(_tokens(t)) for t in texts]
    n = len(docs)
    df = Counter(term for d in docs for term in d)
    idf = {term: math.log((1 + n) / (1 + c)) + 1 for term, c in df.items()}
    vecs = [{term: tf * idf[term] for term, tf in d.items()} for d in docs]
    norms = [math.sqrt(sum(v * v for v in vec.values())) or 1.0 for vec in vecs]
    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            dot = sum(val * vecs[j].get(term, 0.0) for term, val in vecs[i].items())
            sim[i][j] = sim[j][i] = dot / (norms[i] * norms[j])
    return sim


def plan_route(nodes: list[Node], causal: CausalReview, conviction: Conviction, depth: str) -> list[Node]:
    spec = DEPTHS[depth]
    ids = [n.id for n in nodes]
    index = {cid: i for i, cid in enumerate(ids)}
    n = len(nodes)

    link = [[0.0] * n for _ in range(n)]
    for lk in causal.links:
        if lk.a in index and lk.b in index and lk.a != lk.b:
            i, j = index[lk.a], index[lk.b]
            link[i][j] = link[j][i] = max(link[i][j], float(lk.strength))

    lexical = similarity([nd.report.claim for nd in nodes])
    overlap = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                overlap[i][j] = max(0.0, lexical[i][j] - 0.3) / 0.7 * OVERLAP
    for nd in nodes:
        dup = nd.judgment.duplicate_of
        if dup in index and dup != nd.id:
            i, j = index[nd.id], index[dup]
            overlap[i][j] = overlap[j][i] = max(overlap[i][j], OVERLAP)

    side = 1 if conviction.p >= 0.5 else -1
    start, end = [], []
    for nd in nodes:
        cell = BY_ID[nd.id]
        start.append(0.6 * (nd.id == causal.peak) + 0.5 * (nd.sign == side) + 0.2 * (cell.y == 0))
        end.append(0.6 * (cell.y == 1) + 0.2 * (cell.x == 0) - 0.4 * (cell.y == -1))

    step = [
        [STEP * gap(BY_ID[a], BY_ID[b]) - LINK * link[i][j] for j, b in enumerate(ids)]
        for i, a in enumerate(ids)
    ]
    k_min, k_max = spec["k"]
    problem = RouteProblem(
        value=[nd.value for nd in nodes], start_bonus=start, end_bonus=end, step_cost=step,
        redundancy=overlap, node_cost=spec["node_cost"], k_min=k_min, k_max=k_max, labels=ids,
    )
    return [nodes[i] for i in solve(problem)]


def _describe(p: Player) -> list[str]:
    out = []
    if p.gains.strip():
        out.append(f"{p.player} gains: {p.gains.strip()}")
    if p.pays.strip():
        out.append(f"{p.player} pays: {p.pays.strip()}")
    return out


def beats(
    route: list[Node], nodes: list[Node], causal: CausalReview, frame: Frame, far: FarField
) -> list[prompts.Beat]:
    """Turn the route into the writer's brief. Each player appears once, first-order first."""
    bridges = {(lk.a, lk.b): lk.bridge for lk in causal.links}
    bridges.update({(lk.b, lk.a): lk.bridge for lk in causal.links})
    seen: set[str] = set()
    people_per_beat: list[list[str]] = []
    for nd in route:
        people: list[str] = []
        for p in sorted(nd.players, key=lambda p: (p.order, -p.matters)):
            if p.player in seen or len(people) >= 3:
                continue
            seen.add(p.player)
            people += _describe(p)
        people_per_beat.append(people)

    # Players who matter most but whose positions did not make the route still get heard, at the end.
    if people_per_beat:
        stranded = {p.player: p for nd in nodes for p in nd.players if p.matters == 3 and p.player not in seen}
        for p in list(stranded.values())[:2]:
            people_per_beat[-1] += _describe(p)

    out = []
    for i, nd in enumerate(route):
        nxt = route[i + 1].id if i + 1 < len(route) else ""
        out.append(
            prompts.Beat(
                role=prompts.plain_role(nd.id, frame, far),
                gist=nd.judgment.gist.strip() or _first_sentence(nd.report.claim),
                claim=nd.report.claim.strip(),
                avoid=tuple(a for a in nd.avoid if a.strip()),
                people=tuple(people_per_beat[i]),
                bridge=bridges.get((nd.id, nxt), ""),
            )
        )
    return out


# The act ----------------------------------------------------------------------------


async def unfold(
    llm: LLM,
    premise_text: str,
    context: str = "",
    depth: str = "standard",
    progress: Progress | None = None,
    trace: dict[str, Any] | None = None,
    deadline: float | None = None,
) -> Outcome:
    """Run the act.

    Pass `trace` to keep the backstage record even if a stage fails. Pass
    `deadline` (seconds) to drop the optional revision when time runs short.
    """
    if depth not in DEPTHS:
        depth = "standard"
    spec = DEPTHS[depth]
    clock = time.monotonic()
    marks: dict[str, float] = {}
    premise = prompts.Premise(premise_text, context)
    trace = {} if trace is None else trace
    trace.update({"premise": premise_text, "context": context, "depth": depth, "seconds": marks})

    await _say(progress, 0.02, "Reading the premise")
    frame = await llm.structured(
        "framer", prompts.FRAMER_SYSTEM, prompts.framer_user(premise), Frame, MAX_TOKENS["framer"]
    )
    far = prompts.choose_far_field(frame)
    trace["frame"], trace["far_field"] = frame.model_dump(), far.model_dump()
    marks["frame"] = time.monotonic() - clock

    await _say(progress, 0.1, "Turning it over")
    reports = await _columns(llm, premise, frame, far, progress)
    trace["columns"] = {cid: rep.model_dump() for cid, rep in reports.items()}
    marks["columns"] = time.monotonic() - clock
    if len(reports) < 5:
        raise EngineError(f"only {len(reports)} of 9 positions came back")

    await _say(progress, 0.62, "Weighing it")
    causal, stakes = await asyncio.gather(
        llm.structured(
            "judges", prompts.CAUSAL_SYSTEM, prompts.causal_user(frame, reports), CausalReview, MAX_TOKENS["judges"]
        ),
        _stakes(llm, frame, reports),
    )
    trace["causal"] = causal.model_dump()
    trace["stakes"] = stakes.model_dump() if stakes else None
    marks["review"] = time.monotonic() - clock

    nodes, notes = assemble(reports, causal, stakes)
    conviction = pool([(nd.sign, nd.strength) for nd in nodes])
    route = plan_route(nodes, causal, conviction, depth)
    peak = next((nd.judgment.gist for nd in nodes if nd.id == causal.peak), "")
    pain = stakes.sharpest_pain.strip() if stakes else ""
    trace["nodes"] = {nd.id: {"value": round(nd.value, 3), "sign": nd.sign, "strength": round(nd.strength, 3)} for nd in nodes}
    trace["notes"] = notes
    trace["conviction"] = {"p": conviction.p, "label": conviction.label}
    trace["route"] = [nd.id for nd in route]

    await _say(progress, 0.8, "Writing")
    brief = prompts.writer_user(
        premise, frame, beats(route, nodes, causal, frame, far), conviction.label, causal.hinge, peak, pain, spec["words"]
    )
    draft = await llm.prose("writer", prompts.WRITER_SYSTEM, brief, MAX_TOKENS["writer"])
    trace["draft"] = draft
    marks["draft"] = time.monotonic() - clock

    exempt = f"{premise_text}\n{context}"
    text = critic.finish(draft)
    issues = critic.audit(text, spec["words"], conviction.label, exempt)
    trace["issues"] = [i.message for i in issues]
    if critic.needs_revision(issues):
        if deadline is not None and time.monotonic() - clock > deadline - REVISION_RESERVE:
            trace["revision"] = "skipped: out of time"
        else:
            await _say(progress, 0.92, "Tightening")
            try:
                revised = await llm.prose(
                    "writer",
                    prompts.REVISER_SYSTEM,
                    prompts.reviser_user(text, [i.message for i in issues], spec["words"], frame.language),
                    MAX_TOKENS["writer"],
                )
                text = critic.finish(revised)
            except Exception as exc:  # a failed polish keeps the draft; it does not lose the answer
                log.warning("revision failed, keeping the draft: %r", exc)
        remaining = critic.audit(text, spec["words"], conviction.label, exempt)
        trace["issues_after_revision"] = [i.message for i in remaining]
        if any(i.kind == "leak" for i in remaining):
            text = critic.finish(critic.excise_leaks(text, exempt))

    marks["done"] = time.monotonic() - clock
    trace["final"] = text
    trace["seconds"] = {k: round(v, 2) for k, v in marks.items()}
    trace["usage"] = {role: dict(t) for role, t in getattr(llm, "usage", {}).items()}
    await _say(progress, 1.0, "Done")
    return Outcome(text=text, trace=trace)
