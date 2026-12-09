"""How sure the answer is allowed to sound.

Each surviving claim pushes for or against the proposition with a strength of
(truth / 3) * (weight / 3). The pushes are pooled in log-odds space, the
standard way to combine independent probabilistic evidence, then damped by
sqrt(n) because nine claims about one premise are not nine independent
witnesses. The result sets the writer's tone: polish without this would make a
coin flip read like a verdict.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Label = Literal["firm", "lean", "torn", "lean_against", "firm_against"]

ALPHA = 2.0


@dataclass(frozen=True)
class Conviction:
    p: float
    label: Label


def pool(signals: list[tuple[int, float]], alpha: float = ALPHA) -> Conviction:
    """signals: (direction, strength) with direction in {-1, 0, +1}, strength in [0, 1]."""
    if not signals:
        return Conviction(0.5, "torn")
    log_odds = alpha * sum(d * s for d, s in signals) / math.sqrt(len(signals))
    p = 1.0 / (1.0 + math.exp(-log_odds))
    if p >= 0.85:
        label: Label = "firm"
    elif p >= 0.65:
        label = "lean"
    elif p > 0.35:
        label = "torn"
    elif p > 0.15:
        label = "lean_against"
    else:
        label = "firm_against"
    return Conviction(round(p, 3), label)
