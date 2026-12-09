"""Every word the engine says to the models.

Nothing here reaches the user. The only text that leaves the server is what
the writer produces, after the critic has been over it.
"""

from __future__ import annotations

from dataclasses import dataclass

from .lattice import BY_ID
from .schemas import ColumnReport, FarField, Frame

# What each position covers, in a phrase. Used to fence the analysts apart.
COVERS = {
    "home.base": "the case for it, at full strength",
    "home.next": "what follows if it holds",
    "home.break": "where it fails on its own terms",
    "rival.base": "the case against it",
    "rival.next": "where the case against it leads",
    "rival.break": "where the case against it fails",
    "far.base": "the parallel in a distant field",
    "far.next": "what that distant field predicts next",
    "far.break": "where the distant parallel breaks",
}


@dataclass(frozen=True)
class Premise:
    text: str
    context: str = ""

    def block(self) -> str:
        out = f"Premise:\n{self.text.strip()}"
        if self.context.strip():
            out += f"\n\nBackground from the asker:\n{self.context.strip()}"
        return out


# Stage 1 ----------------------------------------------------------------------------

FRAMER_SYSTEM = """\
You set up a premise for analysis. Nine analysts will each argue it from a fixed position: the premise's home discipline, the strongest rival position, and a distant field whose structure matches it. Fix those positions so that all nine work on the same thing. Do not analyze the premise yourself.

- proposition: restate the premise as one sentence that can be argued for or against, faithful to what was asked. A question becomes its most plausible answer. A decision becomes "doing X is right for the subject". An idea becomes "this works as intended". A situation becomes its most natural reading.
- subject: who has to live with the answer. When the premise is about the asker's own life, work or choice, write "the asker".
- rival_position: the strongest position against the whole proposition, as its best advocate would put it. Not a quibble with a detail.
- far_candidates: four disciplines far from the premise's own whose internal structure matches it: the same causal skeleton under a different surface. Rate fit (how exactly the structure maps) and distance (how far the field sits from the native one). Skip stock analogies (evolution, chess, war, sport, markets, the brain as a computer) unless the structure leaves no better choice.
- stakes_hint: up to five specific players with something riding on the answer."""


def framer_user(premise: Premise) -> str:
    return premise.block()


def choose_far_field(frame: Frame) -> FarField:
    """Structure-mapping rule: the best structural fit at the greatest distance.

    The framer proposes; this disposes. Candidates that barely fit are dropped
    before distance gets a vote, so a far field is never chosen for being far.
    """
    candidates = [c for c in frame.far_candidates if c.fit >= 2] or list(frame.far_candidates)
    if not candidates:
        return FarField(field="systems ecology", bridge="the same feedback structure", fit=1, distance=2)
    return max(candidates, key=lambda c: (c.fit * c.distance, c.fit))


# Stage 2 ----------------------------------------------------------------------------


def jobs(frame: Frame, far: FarField) -> dict[str, str]:
    home = frame.native_field
    rival = frame.rival_position.rstrip(".")
    holder = frame.rival_holder
    bridge = far.bridge.rstrip(".")
    return {
        "home.base": f"State the case for the proposition at full strength, the way {home} would make it: its core logic and its best evidence.",
        "home.next": f"Assume the proposition is right and push it one or two steps further inside {home}: what must follow, what it predicts, what it commits the subject to next.",
        "home.break": f"Break the proposition on its own terms inside {home}: the edge case, hidden assumption, counterexample, broken link, or the base rate for cases like it, wherever its logic fails.",
        "rival.base": f"Make the case against the proposition at full strength. The rival position: {rival}. Argue it as {holder} would at their best.",
        "rival.next": f"Assume the rival position ({rival}) is right and follow it forward: where does it lead, what does it predict, what would the subject do instead?",
        "rival.break": f"Break the case against the proposition: find where the rival position ({rival}) fails by its own logic. Your result supports the proposition, but only through the rival's weakness.",
        "far.base": f"Map the premise onto {far.field}. The bridge: {bridge}. Show the parallel at full strength: what the structure looks like there and what it already explains.",
        "far.next": f"Use what {far.field} knows about how structures like this develop to predict what comes next for the premise. Carry the prediction back in plain terms.",
        "far.break": f"Find where the parallel with {far.field} breaks, or what {far.field} warns goes wrong in structures like this, and say what that means for the premise.",
    }


COLUMN_SYSTEM = """\
You are one of nine analysts working on the same premise, each from a fixed position. Hold yours exactly. The others are covering: {fences}. Stay off their ground.

Method:
1. candidates: four distinct insights that fit your position. For each, p is the probability that a typical expert holding this position would offer it, from 0 to 1.
2. chosen: {selection}
3. claim: the chosen insight in two to four plain sentences. Concrete: mechanisms, numbers, cases, names. No hedging, no preamble.
4. anchors: the specific, checkable facts or cases the claim leans on, zero to three. Never invent a statistic or a source; if you are unsure of a figure, leave it out.
5. gains and pays: up to two specific players each who win or lose if your claim holds, and how. Order 1 is touched directly; order 2 is touched through someone else's reaction."""


def column_system(cell_id: str) -> str:
    cap = BY_ID[cell_id].tail_cap
    if cap >= 0.99:
        selection = "the strongest candidate."
    else:
        selection = (
            f"the strongest candidate with p at or below {cap:.2f}. The reader already knows the typical answers; "
            "bring the one they have not heard. If no candidate is that atypical, sharpen the least typical one until it is."
        )
    fences = "; ".join(f"{text}" for cid, text in COVERS.items() if cid != cell_id)
    return COLUMN_SYSTEM.format(fences=fences, selection=selection)


def column_user(premise: Premise, frame: Frame, job: str) -> str:
    cast = "; ".join(s.strip() for s in frame.stakes_hint if s.strip())
    return (
        f"{premise.block()}\n\n"
        f"Proposition under test: {frame.proposition}\n"
        f"Subject, who lives with the answer: {frame.subject}\n"
        f"Home discipline: {frame.native_field}. {frame.native_frame}\n"
        + (f"Players already in view (use these names; add others your claim touches): {cast}\n" if cast else "")
        + f"\nYour position: {job}"
    )


# Stage 3a ---------------------------------------------------------------------------

CAUSAL_SYSTEM = """\
You are the causal editor. Analysts each produced one claim about the same proposition, each from a fixed position. Judge the claims.

1. anchor_checks: mark every factual anchor solid, shaky or false.
2. judgments, one per claim:
   - Cut a claim only if it is false, misleading (true pieces arranged to imply something false), empty (nothing a reader could use), or a duplicate of a stronger claim (name that claim in duplicate_of).
   - Never cut a claim for disagreeing with the proposition, for being unconventional, or for coming from a distant field. The counterarguments and the distant parallels are the point; protect them.
   - truth, 0 to 3: factual and logical soundness. For a distant parallel, judge how exactly the structure maps, not whether the fields look alike.
   - surprise, 0 to 3: how unlikely a well-read person is to have thought of it already.
   - weight, 0 to 3: how much it should move the answer.
   - direction: for, against or reframe, relative to the proposition.
   - gist: the claim in one sharp sentence, corrected if an anchor was shaky.
3. links: pairs of surviving claims where one leads naturally to the other, with the bridge (the idea that carries a reader across) and strength 1 to 3. Only real bridges.
4. hinge: the single assumption the whole answer rests on. If it fails, the answer flips.
5. peak: the id of the most arresting claim that is also true."""


def causal_user(frame: Frame, reports: dict[str, ColumnReport]) -> str:
    lines = [f"Proposition: {frame.proposition}", f"Subject: {frame.subject}", "", "Claims:"]
    for cid, rep in reports.items():
        anchors = "; ".join(a for a in rep.anchors if a.strip()) or "none"
        lines += [f"[{cid}] position: {COVERS[cid]}", f"claim: {rep.claim.strip()}", f"anchors: {anchors}", ""]
    return "\n".join(lines).rstrip()


# Stage 3b ---------------------------------------------------------------------------

VERTICAL_SYSTEM = """\
You are the stakes editor. Analysts named players who win and lose under each claim about a proposition. Every player faces one test: even if it hurts, does it matter to the subject?

- Merge duplicates: the same player named in different words is one player. Keep all their sources.
- For each player give the merged gain and the merged cost (mechanisms, one line each, empty if none), the order (1 direct, 2 through someone else's reaction) and matters, 0 to 3: how much this player's fate changes the subject's outcome or what the subject should do.
- hurts: true when the subject would rather not hear it.
- Pain is never a reason to cut. Lock a player who matters, especially when the truth is uncomfortable. Cut only fluff: generic players ("society", "everyone"), mechanisms with no consequence for the subject, and duplicates.
- sharpest_pain: the one uncomfortable truth the subject most needs to hear, in one sentence, or empty."""


def vertical_user(frame: Frame, reports: dict[str, ColumnReport]) -> str:
    lines = [f"Proposition: {frame.proposition}", f"Subject: {frame.subject}", ""]
    for cid, rep in reports.items():
        lines.append(f"[{cid}] claim: {rep.claim.strip()}")
        for s in rep.gains:
            lines.append(f"  gains, order {s.order}: {s.player}: {s.how}")
        for s in rep.pays:
            lines.append(f"  pays, order {s.order}: {s.player}: {s.how}")
        lines.append("")
    return "\n".join(lines).rstrip()


# Stage 4 ----------------------------------------------------------------------------

WRITER_SYSTEM = """\
You write the final answer. You receive points that have already been checked, in the order they should run. Turn them into one piece of reasoning that reads as if a sharp person thought it through on the spot.

Shape, exactly:
**<one sentence in bold: the answer, with the conviction you are given>**

<two to four short paragraphs>

**The hinge:** <one sentence: what this rests on, and what would flip it>
**The move:** <one sentence: the concrete next step for the subject>

The paragraphs:
- Run the points in the order given. Fold two points into one paragraph when they share an idea.
- Open each paragraph with a sentence that states its point.
- Old before new: begin each paragraph with what the previous one ended on, and end each sentence on its new information. That is what makes it flow.
- Name the people involved and what they gain or lose, concretely. Keep the uncomfortable parts.
- Plain words, concrete nouns, active verbs. Vary sentence length. No hype, no throat-clearing, no summary at the end.
- Never mention points, analysts, perspectives, angles, lenses, frameworks or how this answer was produced.
- No em dashes and no en dashes: use commas, colons or full stops.
- No headings and no bullet lists.
- Write the whole answer, labels included, in the language you are given."""

CONVICTIONS = {
    "firm": "firm. Commit to the answer and state it plainly, without hedging.",
    "lean": "leaning. Commit to the answer, and let the hinge name the one condition that would flip it.",
    "torn": "torn. Do not split the difference: say what the answer depends on, which way you would bet, and why.",
    "lean_against": "leaning against the premise. Reject it as stated, and say what would rescue it.",
    "firm_against": "firmly against the premise. Reject it plainly.",
}


@dataclass(frozen=True)
class Beat:
    role: str
    gist: str
    claim: str
    avoid: tuple[str, ...]
    people: tuple[str, ...]
    bridge: str


def plain_role(cell_id: str, frame: Frame, far: FarField) -> str:
    return {
        "home.base": "the case for it",
        "home.next": "what follows if it holds",
        "home.break": "where it fails on its own terms",
        "rival.base": f"the strongest case against it, as {frame.rival_holder} would make it",
        "rival.next": "where the case against it leads",
        "rival.break": "where the case against it fails",
        "far.base": f"the same pattern in {far.field}",
        "far.next": f"what {far.field} says comes next",
        "far.break": f"where the parallel with {far.field} breaks",
    }[cell_id]


def writer_user(
    premise: Premise,
    frame: Frame,
    beats: list[Beat],
    conviction: str,
    hinge: str,
    peak: str,
    pain: str,
    words: tuple[int, int],
) -> str:
    subject = frame.subject.strip()
    you = subject.lower() in {"the asker", "asker", "the user", "user", "you"}
    lines = [
        premise.block(),
        "",
        f"Subject: {'the asker; address them as you' if you else subject}",
        f"Conviction: {CONVICTIONS[conviction]}",
    ]
    if peak:
        lines.append(f"Most arresting point, for the opening line if it answers the premise: {peak}")
    lines += ["", "Points, in order:"]
    for i, b in enumerate(beats, 1):
        lines.append(f"{i}. {b.role}")
        lines.append(f"   point: {b.gist}")
        lines.append(f"   detail: {b.claim}")
        if b.avoid:
            lines.append(f"   do not state as fact: {'; '.join(b.avoid)}")
        if b.people:
            lines.append(f"   people: {'; '.join(b.people)}")
        if b.bridge and i < len(beats):
            lines.append(f"   carries into point {i + 1} through: {b.bridge}")
    lines.append("")
    lines.append(f"What it rests on: {hinge}")
    if pain:
        lines.append(f"Uncomfortable truth to keep: {pain}")
    lines.append(f"The move follows from point {len(beats)}: make it concrete and doable for the subject.")
    lines.append(f"Length: {words[0]} to {words[1]} words in total.")
    lines.append(f"Language: {frame.language}.")
    return "\n".join(lines)


# Stage 5 ----------------------------------------------------------------------------

REVISER_SYSTEM = """\
You revise a finished answer to fix the problems listed. Change only what the problems require and keep everything else, including the bold opening sentence and the two closing lines. Return the full revised answer and nothing else. No em dashes, no en dashes."""


def reviser_user(draft: str, problems: list[str], words: tuple[int, int], language: str) -> str:
    listed = "\n".join(f"- {p}" for p in problems)
    return (
        f"Problems to fix:\n{listed}\n\n"
        f"Keep it between {words[0]} and {words[1]} words, in {language}.\n\n"
        f"The answer:\n{draft}"
    )
