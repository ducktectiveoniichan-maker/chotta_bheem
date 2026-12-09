import random

import pytest

from chotta_bheem import critic
from fakes import GOOD

EM, EN, BAR = "\u2014", "\u2013", "\u2015"


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        (f"It is simple {EM} stop.", "It is simple: stop."),
        (f"It works {EM} until it doesn't.", "It works, until it doesn't."),
        (f"Three things matter {EM} cost, speed and trust.", "Three things matter: cost, speed and trust."),
        (f"The answer{EM}surprisingly{EM}is yes.", "The answer, surprisingly, is yes."),
        (f"The plan {EM} cheap, fast, ugly {EM} works.", "The plan (cheap, fast, ugly) works."),
        (f"From 1990{EN}2000 prices fell.", "From 1990-2000 prices fell."),
        (f"The New York{EN}London route.", "The New York-London route."),
        ("It holds -- and it pays.", "It holds, and it pays."),
        ("5 - 3 = 2", "5 - 3 = 2"),
        (f"It failed badly {EM}.", "It failed badly."),
        (f"{EM} Leading dash.", "Leading dash."),
        (
            f"**The hinge:** it rests on trust {EM} lose it and the deal flips.",
            "**The hinge:** it rests on trust, lose it and the deal flips.",
        ),
        ("A well-known, long-term plan.", "A well-known, long-term plan."),
    ],
)
def test_scrub_dashes(raw, clean):
    assert critic.scrub_dashes(raw) == clean


def test_no_dash_survives_random_text():
    rng = random.Random(3)
    words = ["cost", "the", "plan", "works", "and", "until", "3", "1990", "it", ",", ".", EM, EN, BAR, "--", " - "]
    for _ in range(500):
        raw = " ".join(rng.choice(words) for _ in range(rng.randint(1, 25)))
        out = critic.scrub_dashes(raw)
        assert EM not in out and EN not in out and BAR not in out and "--" not in out


def test_good_answer_passes_clean():
    issues = critic.audit(GOOD, (180, 300), "lean")
    assert not critic.needs_revision(issues), [i.message for i in issues]


def test_engine_vocabulary_is_a_leak():
    text = GOOD.replace("The case for going is real.", "The Markovian path through the lattice says go.")
    kinds = [i.kind for i in critic.audit(text, (180, 300), "lean")]
    assert kinds.count("leak") == 2


def test_the_askers_own_words_are_not_leaks():
    text = GOOD.replace("The case for going is real.", "The lattice you described says go.")
    issues = critic.audit(text, (180, 300), "lean", exempt="My lattice of options keeps growing.")
    assert not [i for i in issues if i.kind == "leak"]


def test_self_narration_is_flagged():
    text = GOOD.replace("The case for going is real.", "Let's weigh multiple perspectives.")
    kinds = {i.kind for i in critic.audit(text, (180, 300), "lean")}
    assert "meta" in kinds


def test_hedging_is_measured_against_conviction():
    hedged = GOOD.replace("The case for going is real.", "Perhaps it is arguably, possibly, somewhat real.")
    firm = {i.kind for i in critic.audit(hedged, (180, 300), "firm")}
    torn = {i.kind for i in critic.audit(hedged, (180, 300), "torn")}
    assert "hedge" in firm and "hedge" not in torn


def test_structure_is_checked():
    no_close = GOOD.rsplit("\n\n**The hinge:**", 1)[0]
    assert any(i.kind == "structure" for i in critic.audit(no_close, (180, 300), "lean"))
    with_heading = GOOD.replace("The case for going is real.", "## Why\nThe case for going is real.")
    assert any(i.kind == "structure" for i in critic.audit(with_heading, (180, 300), "lean"))


@pytest.mark.parametrize("line", ["**The hinge:** it holds.", "**The hinge**: it holds.", "**要点：** 成立する。"])
def test_closing_label_shapes(line):
    assert critic._BOLD_LABEL.match(line)


def test_length_is_checked_for_spaced_scripts():
    assert any(i.kind == "length" for i in critic.audit(GOOD, (600, 900), "lean"))


def test_finish_supplies_a_missing_bold_opener():
    raw = "Go, but later. The rest follows.\n\nBody.\n\n**The hinge:** x.\n**The move:** y."
    out = critic.finish(raw)
    assert out.startswith("**Go, but later.**\n\nThe rest follows.")


def test_excision_drops_only_the_leaky_sentences():
    text = "**Go.**\n\nThe lattice says go. Your family pays. The sub-master agrees.\n\n**The hinge:** x.\n**The move:** y."
    out = critic.excise_leaks(text)
    assert "lattice" not in out and "sub-master" not in out
    assert "Your family pays." in out and out.startswith("**Go.**")
