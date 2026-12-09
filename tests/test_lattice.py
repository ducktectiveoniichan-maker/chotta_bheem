import math

from chotta_bheem.lattice import BY_ID, CELLS, Cell, gap, label

# What each position is for, read off its job description: does it argue for the premise or against it?
SEMANTIC_STANCE = {
    "home.base": +1,   # the case for it
    "home.next": +1,   # what follows if it holds
    "home.break": -1,  # where it fails on its own terms
    "rival.base": -1,  # the case against it
    "rival.next": -1,  # where the case against it leads
    "rival.break": +1,  # where the case against it fails: a double negative
    "far.base": +1,    # the parallel, at full strength
    "far.next": +1,    # what the parallel predicts
    "far.break": -1,   # where the parallel warns or breaks
}


def test_labels_match_the_blueprint():
    assert [label(i) for i in (-1, 0, 1)] == [-0.75, 0.25, 1.25]


def test_nine_unique_cells():
    assert len(CELLS) == 9
    assert len(BY_ID) == 9
    assert {(c.x, c.y) for c in CELLS} == {(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)}


def test_stance_sign_matches_every_job():
    for cid, expected in SEMANTIC_STANCE.items():
        assert BY_ID[cid].stance == expected, cid


def test_without_the_shift_the_sign_says_nothing_on_five_cells():
    zeros = sum(1 for c in CELLS if c.x * c.y == 0)
    assert zeros == 5
    assert all(c.vx * c.vy != 0 for c in CELLS)


def test_home_case_is_closest_to_neutral_and_far_leap_is_farthest():
    radii = {c.id: c.radius for c in CELLS}
    assert min(radii, key=radii.get) == "home.base"
    assert max(radii, key=radii.get) == "far.next"
    assert math.isclose(radii["home.base"], math.hypot(0.25, 0.25))


def test_tail_cap_falls_as_radius_grows():
    ordered = sorted(CELLS, key=lambda c: c.radius)
    caps = [c.tail_cap for c in ordered]
    assert caps == sorted(caps, reverse=True)
    assert BY_ID["home.base"].tail_cap == 1.0
    assert all(0 < c.tail_cap <= 1 for c in CELLS)


def test_gap_is_squared_lattice_distance():
    assert gap(Cell(0, 0), Cell(1, 0)) == 1
    assert gap(Cell(0, 0), Cell(1, 1)) == 2
    assert gap(Cell(-1, -1), Cell(1, 1)) == 8
    assert all(gap(c, c) == 0 for c in CELLS)
