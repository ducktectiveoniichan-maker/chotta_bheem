"""Which surviving ideas make the cut, and in what order.

The causal pass asks for a walk across the surviving positions where each step
lands on a neighbour, so the reader is never asked to jump. Taken seriously,
that is a prize-collecting Hamiltonian path:

    maximise   sum(value[i] for i in S) - node_cost * |S|
             + start_bonus[first] + end_bonus[last]
             - sum(step_cost[a][b] for consecutive a, b)
             - sum(redundancy[i][j] for unordered pairs i, j in S)

over every subset S of size k_min..k_max and every ordering of it. Choosing S
is what keeps the answer short; ordering S is what makes it flow. With at most
nine positions, Held-Karp dynamic programming over bitmasks solves it exactly
in about forty thousand steps: no heuristic, no approximation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

NEG = -math.inf


@dataclass
class RouteProblem:
    value: list[float]
    start_bonus: list[float]
    end_bonus: list[float]
    step_cost: list[list[float]]
    redundancy: list[list[float]]
    node_cost: float = 0.0
    k_min: int = 1
    k_max: int = 9
    labels: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.value)


def score(p: RouteProblem, path: list[int]) -> float:
    """The objective for one ordered path. The solver maximises exactly this."""
    if not path:
        return NEG
    total = p.start_bonus[path[0]] + p.end_bonus[path[-1]]
    total += sum(p.value[i] for i in path) - p.node_cost * len(path)
    total -= sum(p.step_cost[a][b] for a, b in zip(path, path[1:]))
    chosen = sorted(set(path))
    total -= sum(p.redundancy[i][j] for k, i in enumerate(chosen) for j in chosen[k + 1 :])
    return total


def solve(p: RouteProblem) -> list[int]:
    n = p.n
    if n == 0:
        return []
    k_max = max(1, min(p.k_max, n))
    k_min = max(1, min(p.k_min, k_max))
    size = 1 << n

    best_path = [[NEG] * n for _ in range(size)]
    parent = [[-1] * n for _ in range(size)]
    for i in range(n):
        best_path[1 << i][i] = p.value[i] + p.start_bonus[i]

    for mask in range(1, size):
        if mask.bit_count() >= k_max:
            continue
        row = best_path[mask]
        for last in range(n):
            here = row[last]
            if here == NEG:
                continue
            for nxt in range(n):
                if mask >> nxt & 1:
                    continue
                cand = here + p.value[nxt] - p.step_cost[last][nxt]
                grown = mask | (1 << nxt)
                if cand > best_path[grown][nxt]:
                    best_path[grown][nxt] = cand
                    parent[grown][nxt] = last

    best = (NEG, 0, -1)
    for mask in range(1, size):
        count = mask.bit_count()
        if count < k_min or count > k_max:
            continue
        members = [i for i in range(n) if mask >> i & 1]
        overlap = sum(p.redundancy[i][j] for k, i in enumerate(members) for j in members[k + 1 :])
        for last in members:
            here = best_path[mask][last]
            if here == NEG:
                continue
            total = here + p.end_bonus[last] - p.node_cost * count - overlap
            if total > best[0]:
                best = (total, mask, last)

    _, mask, last = best
    path: list[int] = []
    while last != -1:
        path.append(last)
        prev = parent[mask][last]
        mask &= ~(1 << last)
        last = prev
    return path[::-1]
