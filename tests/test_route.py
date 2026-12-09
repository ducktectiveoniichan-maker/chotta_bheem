import itertools
import math
import random

from chotta_bheem.lattice import CELLS, gap
from chotta_bheem.route import RouteProblem, score, solve


def brute_force(p: RouteProblem) -> float:
    best = -math.inf
    for k in range(max(1, p.k_min), min(p.k_max, p.n) + 1):
        for subset in itertools.combinations(range(p.n), k):
            for order in itertools.permutations(subset):
                best = max(best, score(p, list(order)))
    return best


def random_problem(rng: random.Random, n: int) -> RouteProblem:
    def matrix(lo, hi, symmetric=False):
        m = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i != j and (not symmetric or i < j):
                    m[i][j] = rng.uniform(lo, hi)
                    if symmetric:
                        m[j][i] = m[i][j]
        return m

    k_min = rng.randint(1, min(3, n))
    return RouteProblem(
        value=[rng.uniform(0, 4) for _ in range(n)],
        start_bonus=[rng.uniform(-0.5, 1) for _ in range(n)],
        end_bonus=[rng.uniform(-0.5, 1) for _ in range(n)],
        step_cost=matrix(-0.5, 2),
        redundancy=matrix(0, 1.5, symmetric=True),
        node_cost=rng.uniform(0, 1.5),
        k_min=k_min,
        k_max=rng.randint(k_min, n),
    )


def test_solver_matches_brute_force():
    rng = random.Random(7)
    for _ in range(60):
        p = random_problem(rng, rng.randint(2, 6))
        path = solve(p)
        assert p.k_min <= len(path) <= p.k_max
        assert len(set(path)) == len(path)
        assert math.isclose(score(p, path), brute_force(p), rel_tol=1e-9, abs_tol=1e-9)


def test_a_walk_through_all_nine_needs_only_neighbour_steps():
    """The ternary reflected Gray code: nine positions, eight unit steps."""
    n = len(CELLS)
    p = RouteProblem(
        value=[10.0] * n,
        start_bonus=[0.0] * n,
        end_bonus=[0.0] * n,
        step_cost=[[float(gap(a, b)) for b in CELLS] for a in CELLS],
        redundancy=[[0.0] * n for _ in range(n)],
        k_min=n,
        k_max=n,
    )
    path = solve(p)
    assert sorted(path) == list(range(n))
    assert all(gap(CELLS[a], CELLS[b]) == 1 for a, b in zip(path, path[1:]))


def test_single_node_and_empty():
    assert solve(RouteProblem(value=[], start_bonus=[], end_bonus=[], step_cost=[], redundancy=[])) == []
    p = RouteProblem(value=[1.0], start_bonus=[0.0], end_bonus=[0.0], step_cost=[[0.0]], redundancy=[[0.0]])
    assert solve(p) == [0]
