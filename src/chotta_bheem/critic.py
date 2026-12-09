"""The last pair of eyes before anything leaves the building.

Deterministic on purpose: the writer is the one stage that could undo
everything upstream, so its output is checked by rules, not by another
opinion. One revision is allowed. After that the critic cuts instead of asks.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass

# Engine vocabulary. A hit is a leak unless the asker used the word first.
HARD_LEAKS = [
    r"sub-?masters?",
    r"grand ?masters?",
    r"column agents?",
    r"floaters?",
    r"horizontal plates?",
    r"vertical (?:stacks?|columns?)",
    r"(?<![\w+-])[+-]Z\b",
    r"\bZ[- ]axis\b",
    r"counter-?logic",
    r"baseline (?:premise )?logic",
    r"native discipline",
    r"unrelated discipline",
    r"lateral leaps?",
    r"(?:first|second|third|1st|2nd|3rd)-order players?",
    r"markov(?:ian)?",
    r"adjacency",
    r"lattice",
    r"\b(?:nine|9) (?:analysts|perspectives|lenses|positions|agents|angles|views)\b",
    r"\b(?:each|every|the other) analysts?\b",
    r"\brival position\b",
    r"\bfar field\b",
    r"\bproposition under test\b",
]

# Visible effort: the answer narrating its own making.
META = [
    r"\bthis (?:analysis|answer|response|breakdown|piece)\b",
    r"\bI(?:'ve| have) (?:considered|weighed|analy[sz]ed|looked at)\b",
    r"\bafter (?:weighing|considering|analy[sz]ing)\b",
    r"\blet(?:'s| us)\b",
    r"(?:^|(?<=[.!?]\s))here(?:'s| is)\b",
    r"\bto (?:summari[sz]e|sum up|conclude)\b",
    r"\bin (?:summary|conclusion)\b",
    r"\b(?:multiple|different|various|several|many) (?:perspectives|angles|lenses|viewpoints)\b",
    r"\bfrom (?:one|another|a different|the opposing|an opposing|a lateral) (?:perspective|angle|viewpoint|view|lens)\b",
    r"\bon the one hand\b",
    r"\bon the other hand\b",
    r"\bthrough the lens of\b",
    r"\bsynthes(?:i[sz]e|i[sz]ed|i[sz]ing|is)\b",
    r"\b(?:points?|as noted|as mentioned) (?:above|below|earlier)\b",
    r"\bthe subject\b",
]

SLOP = [
    r"\bdelv(?:e|es|ing)\b",
    r"\btapestry\b",
    r"\btestament to\b",
    r"\bin today's\b",
    r"\bfast-paced\b",
    r"\bever-evolving\b",
    r"\blandscape\b",
    r"\bnavigat(?:e|es|ing)\b",
    r"\bit(?:'s| is) (?:important|worth|crucial) (?:to note|noting)\b",
    r"\bcrucial\b",
    r"\bpivotal\b",
    r"\bmultifaceted\b",
    r"\bnuanced\b",
    r"\bgame[- ]changer\b",
    r"\bunlock(?:s|ing)?\b",
    r"\bharness(?:es|ing)?\b",
    r"\bleverag(?:e|es|ing)\b",
    r"\brobust\b",
    r"\bseamless(?:ly)?\b",
    r"\bholistic\b",
    r"\bsynerg(?:y|ies)\b",
    r"\bparadigm\b",
    r"\bat the end of the day\b",
    r"\bfurthermore\b",
    r"\bmoreover\b",
    r"\badditionally\b",
    r"\brealm\b",
    r"\bembark\b",
    r"\bfoster(?:s|ing)?\b",
    r"\bunderscor(?:e|es|ing)\b",
    r"\bintricate\b",
    r"\binterplay\b",
    r"\bresonat(?:e|es|ing)\b",
    r"\bempower(?:s|ing)?\b",
    r"\bin essence\b",
    r"\bultimately\b",
    r"\bnot (?:just|only|merely)\b[^.!?]*\bbut\b",
]

HEDGES = [
    r"\bperhaps\b",
    r"\bpossibly\b",
    r"\bpotentially\b",
    r"\barguably\b",
    r"\bsomewhat\b",
    r"\bit (?:seems|appears)\b",
    r"\b(?:may|might|could) (?:be|well|possibly)\b",
]

HEDGE_ALLOWANCE = {"firm": 1, "lean": 2, "torn": 4, "lean_against": 2, "firm_against": 1}

# Dash characters are written as escapes so this file holds none of them:
# \u2014 em dash, \u2015 horizontal bar, \u2013 en dash.
_DASH = re.compile(r"[ \t]*(?:\u2014|\u2015|\u2013|--)[ \t]*|(?<!\d)[ \t]+-[ \t]+(?!\d)")
_RANGE = re.compile(r"(\d)\s*[\u2013\u2014]\s*(\d)")
_COMPOUND = re.compile(r"(?<=\w)\u2013(?=\w)")
_LEAD_DASH = re.compile(r"^(\s*)(?:\u2014|\u2015|\u2013)\s*", re.M)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_SENTENCE_CJK = re.compile(r"(?<=[。！？])")
_COMMA_WORDS = {
    "and", "but", "or", "nor", "so", "yet", "until", "unless", "because", "which", "who", "whom",
    "whose", "while", "though", "although", "not", "even", "especially", "including", "except",
    "if", "when", "where", "then", "as", "rather", "instead", "plus", "like", "just", "only",
}
_BOLD_FIRST = re.compile(r"^\*\*[^*].*\*\*\s*$")
_BOLD_LABEL = re.compile(r"^\*\*[^*:：]{1,40}(?:[:：]\*\*|\*\*[:：])\s*\S")
_HEADING = re.compile(r"^#{1,6}\s")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")


def _join_after(after: str, sentence_has_colon: bool) -> str:
    first = after.lstrip().split(" ", 1)[0].lower().strip("*_\"'(")
    if first in _COMMA_WORDS or sentence_has_colon:
        return ", "
    return ": "


def _scrub_sentence(sentence: str) -> str:
    hits = list(_DASH.finditer(sentence))
    if not hits:
        return sentence
    if len(hits) == 2:
        a, b = hits
        middle = sentence[a.end() : b.start()]
        if "," in middle:
            return f"{sentence[: a.start()]} ({middle}){sentence[b.end():] and ' ' + sentence[b.end():]}"
        return f"{sentence[: a.start()]}, {middle}, {sentence[b.end():]}"
    if len(hits) == 1:
        h = hits[0]
        before, after = sentence[: h.start()], sentence[h.end() :]
        if not after.strip():
            return before.rstrip()
        return before.rstrip() + _join_after(after, ":" in before) + after.lstrip()
    return _DASH.sub(", ", sentence)


def scrub_dashes(text: str) -> str:
    """Remove every em dash, en dash and dash-like hyphen, keeping the sentence intact."""
    text = _RANGE.sub(r"\1-\2", text)
    text = _COMPOUND.sub("-", text)
    text = _LEAD_DASH.sub(r"\1", text)
    lines = []
    for line in text.split("\n"):
        if _BULLET.match(line) and line.lstrip().startswith("- "):
            head, rest = line[: line.index("- ") + 2], line[line.index("- ") + 2 :]
        else:
            head, rest = "", line
        rest = " ".join(_scrub_sentence(s) for s in _SENTENCE.split(rest)) if rest.strip() else rest
        rest = re.sub(r"\s+([,:;.])", r"\1", rest)
        rest = re.sub(r"([,:;])(?:\s*[,:;])+", r"\1", rest)
        rest = re.sub(r"[,:;]\s*([.!?])", r"\1", rest)
        rest = re.sub(r"\(\s+", "(", rest)
        rest = re.sub(r"[ \t]{2,}", " ", rest)
        lines.append(head + rest)
    return "\n".join(lines)


@dataclass(frozen=True)
class Issue:
    kind: str
    message: str
    hard: bool = True


def _found(patterns: list[str], text: str, exempt: str = "") -> list[str]:
    hits = []
    for pat in patterns:
        rx = re.compile(pat, re.I | re.M)
        for m in rx.finditer(text):
            word = m.group(0)
            if exempt and re.search(re.escape(word), exempt, re.I):
                continue
            hits.append(word)
    return hits


def word_count(text: str) -> int:
    return len(_WORD.findall(text.replace("**", "")))


def _spaced(text: str) -> bool:
    return text.count(" ") * 12 >= len(text)


def _parts(text: str) -> tuple[str, list[str], list[str]]:
    lines = [ln.rstrip() for ln in text.strip().split("\n")]
    nonempty = [ln for ln in lines if ln.strip()]
    if not nonempty:
        return "", [], []
    first = nonempty[0]
    tail = nonempty[-2:] if len(nonempty) >= 3 else []
    body_text = text.strip().split("\n", 1)[1] if "\n" in text.strip() else ""
    for t in tail:
        body_text = body_text.replace(t, "")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body_text) if p.strip()]
    return first, paragraphs, tail


def audit(text: str, words: tuple[int, int], conviction: str, exempt: str = "") -> list[Issue]:
    issues: list[Issue] = []
    for hit in _found(HARD_LEAKS, text, exempt):
        issues.append(Issue("leak", f'Remove "{hit}" and any talk of how the answer was put together.'))
    for hit in _found(META, text, exempt):
        issues.append(Issue("meta", f'Cut the self-narration "{hit}". Say the thing instead of describing the saying.'))
    slop = _found(SLOP, text, exempt)
    if len(slop) >= 3:
        issues.append(Issue("slop", "Replace stock phrasing with plain words: " + ", ".join(f'"{s}"' for s in slop) + "."))
    hedges = _found(HEDGES, text)
    if len(hedges) > HEDGE_ALLOWANCE.get(conviction, 2):
        issues.append(Issue("hedge", "Too much hedging for how sure the answer is. Remove: " + ", ".join(f'"{h}"' for h in hedges) + "."))

    first, paragraphs, tail = _parts(text)
    if not _BOLD_FIRST.match(first):
        issues.append(Issue("structure", "Open with exactly one sentence in bold that answers the premise."))
    if len(tail) < 2 or not all(_BOLD_LABEL.match(t) for t in tail):
        issues.append(Issue("structure", "End with the two bold-labelled lines: the hinge, then the move."))
    if not paragraphs:
        issues.append(Issue("structure", "Put two to four short paragraphs between the opening line and the closing lines."))
    if any(_HEADING.match(ln) for ln in text.split("\n")):
        issues.append(Issue("structure", "Remove headings."))
    if any(_BULLET.match(ln) for ln in text.split("\n")):
        issues.append(Issue("structure", "Turn the list into connected sentences."))

    if _spaced(text):
        n = word_count(text)
        low, high = words
        if n < int(low * 0.6) or n > int(high * 1.4):
            issues.append(Issue("length", f"It runs {n} words; bring it to between {low} and {high}."))
        long_paragraphs = [p for p in paragraphs if word_count(p) > 130]
        if long_paragraphs:
            issues.append(Issue("length", "Split or tighten any paragraph over 130 words.", hard=False))
        sentences = [s for p in paragraphs for s in _SENTENCE.split(p) if s.strip()]
        lengths = [word_count(s) for s in sentences]
        if len(lengths) >= 6 and statistics.mean(lengths) > 0:
            spread = statistics.pstdev(lengths) / statistics.mean(lengths)
            if spread < 0.25:
                issues.append(Issue("rhythm", "Sentences run at one length; vary them, short against long.", hard=False))
    return issues


def needs_revision(issues: list[Issue]) -> bool:
    return any(i.hard for i in issues)


def excise_leaks(text: str, exempt: str = "") -> str:
    """Last resort: drop any sentence that still carries engine vocabulary."""
    rx = [re.compile(p, re.I) for p in HARD_LEAKS]

    def leaky(sentence: str) -> bool:
        for r in rx:
            for m in r.finditer(sentence):
                if not (exempt and re.search(re.escape(m.group(0)), exempt, re.I)):
                    return True
        return False

    out_lines = []
    for line in text.split("\n"):
        kept = [s for s in _SENTENCE.split(line) if not leaky(s)]
        out_lines.append(" ".join(kept))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()


def finish(text: str) -> str:
    """Deterministic repairs that never need a model: dashes, spacing, a missing bold opener.

    If the answer opens without its bold line, the first sentence becomes the bold
    line and the rest of that paragraph moves down to start the body.
    """
    text = scrub_dashes(text.strip())
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        head = line.strip()
        if not head.startswith("**"):
            parts = _SENTENCE.split(head, maxsplit=1)
            if len(parts) == 1:
                parts = _SENTENCE_CJK.split(head, maxsplit=1)
            lines[i] = f"**{parts[0].strip()}**"
            if len(parts) > 1 and parts[1].strip():
                lines[i] += f"\n\n{parts[1].strip()}"
        break
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
