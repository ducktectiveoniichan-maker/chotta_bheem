from chotta_bheem.conviction import pool


def test_no_evidence_is_torn():
    c = pool([])
    assert (c.p, c.label) == (0.5, "torn")


def test_one_sided_strong_evidence_is_firm():
    assert pool([(1, 1.0)] * 5).label == "firm"
    assert pool([(-1, 1.0)] * 5).label == "firm_against"


def test_balanced_evidence_is_torn():
    assert pool([(1, 0.6), (-1, 0.6), (1, 0.4), (-1, 0.4), (0, 1.0)]).label == "torn"


def test_reframes_do_not_push():
    assert pool([(0, 1.0)] * 4).p == 0.5


def test_stronger_support_never_lowers_conviction():
    base = [(1, 0.4), (-1, 0.5), (1, 0.3), (-1, 0.2)]
    previous = 0.0
    for s in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        p = pool(base + [(1, s)]).p
        assert p >= previous
        previous = p


def test_damping_keeps_nine_weak_echoes_from_sounding_certain():
    assert pool([(1, 0.2)] * 9).label != "firm"
