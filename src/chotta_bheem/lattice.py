"""The plane.

Nine positions on a 3 x 3 lattice, S = {(x, y) in Z^2 : -1 <= x, y <= 1}.

x is the view:      -1 the rival position, 0 home ground, +1 a far field.
y is the operation: -1 break it, 0 state it at full strength, +1 follow it forward.

Each index i carries the label i + 0.25, so -1, 0, +1 read as -0.75, +0.25, +1.25.
The shift does work:

* radius. |(x, y)| measures how far a position stands from true neutrality,
  the origin, which no position occupies. It runs from the home case (0.35)
  to the far field's forward leap (1.77) and sets how deep into the tail of
  its own ideas each position has to reach (see `tail_cap`).

* stance. sign(x * y) is each position's default stance toward the premise,
  and it is right on all nine, including the double negative at (-1, -1):
  breaking the case against the premise supports the premise. With unshifted
  labels, x * y is zero on five of the nine positions and says nothing.

Moving between positions costs the squared lattice distance in index space,
so a move that changes one thing at a time is cheapest. A walk through all
nine at unit cost is a ternary reflected Gray code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SHIFT = 0.25
TAIL_SLOPE = 1.5
R_MIN = math.hypot(SHIFT, SHIFT)

VIEWS = {-1: "rival", 0: "home", 1: "far"}
OPERATIONS = {-1: "break", 0: "base", 1: "next"}


def label(index: int) -> float:
    """The behavioural label of a lattice index: -1 -> -0.75, 0 -> 0.25, 1 -> 1.25."""
    return index + SHIFT


@dataclass(frozen=True, order=True)
class Cell:
    x: int
    y: int

    @property
    def id(self) -> str:
        return f"{VIEWS[self.x]}.{OPERATIONS[self.y]}"

    @property
    def vx(self) -> float:
        return label(self.x)

    @property
    def vy(self) -> float:
        return label(self.y)

    @property
    def radius(self) -> float:
        return math.hypot(self.vx, self.vy)

    @property
    def stance(self) -> int:
        """+1 if this position leans toward the premise by construction, -1 if against."""
        return 1 if self.vx * self.vy > 0 else -1

    @property
    def tail_cap(self) -> float:
        """How typical this position's chosen idea may be, as a probability ceiling.

        The home case keeps its most natural idea (1.0). Every step away from
        neutral pushes the ceiling down, to 0.12 for the far field's forward leap.
        """
        return round(math.exp(-TAIL_SLOPE * (self.radius - R_MIN)), 2)


def gap(a: Cell, b: Cell) -> int:
    """Squared lattice distance: 1 for a neighbour, 2 for a diagonal, up to 8."""
    return (a.x - b.x) ** 2 + (a.y - b.y) ** 2


CELLS: tuple[Cell, ...] = tuple(Cell(x, y) for y in (1, 0, -1) for x in (-1, 0, 1))
BY_ID: dict[str, Cell] = {cell.id: cell for cell in CELLS}
