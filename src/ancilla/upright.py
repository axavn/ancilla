"""Turning a book upright, so that it can stand in a row with its spine facing the user, and laying it back on its edge.

A book is picked up by its middle while it rests on a long edge, and the hand can't turn it a quarter from there: it
would have to point sideways above the table. So the arm lets the table help:

  1. come in from the side with the hand level, and pinch the end where the top of the page is;
  2. swing that end up over the other one, which stays on the table and carries most of the weight;
  3. now the hand points straight down and the book hangs from it, ready to be carried to the row.

Taking a book out of the row is the same thing backwards. This file only plans. Mover carries it out and checks it.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .flat import EDGE, level_poses
from .paths import Legs, NoPath, Planner
from .reach import Tip

PULL_IN = 0.10  # the level hand comes in from this far away
HOLDS = ((0.03, 0.5), (0.03, 0.65), (0.03, 0.8), (0.04, 0.65))  # how far in from the end, and how high up
FROM_EDGE = 0.03  # a book has to stay this far from the front of the table, also once it is upright
LIFTS = 0.05  # once the book is upright, the hand has to be able to go up at least this far
IN_FROM = (0.30, 0.22, 0.16)  # the height at which the level hand arrives


@dataclass(frozen=True)
class OnEdge:
    """A book resting on one of its long edges."""

    middle: np.ndarray  # the point on the table under its middle
    bottom_end: np.ndarray  # a level direction: from the top of the page to the bottom
    length: float
    height: float

    @property
    def over(self) -> np.ndarray:
        """The level direction it turns about to stand up."""
        return np.cross(-self.bottom_end, (0.0, 0.0, 1.0))


@dataclass(frozen=True)
class Swing:
    """How the hand gets to a book on its long edge, and the way it swings it upright."""

    way_in: Legs  # from high up, level, to around the end of the book
    up: np.ndarray  # joint poses, from pinching it level to holding it upright
    hold: tuple[float, float]

    @property
    def way_out(self) -> Legs:
        """From where the book is pinched level, back out the way the hand came in."""
        return [leg[::-1] for leg in reversed(self.way_in)]


def swings(
    planner: Planner, book: OnEdge, holds: tuple[tuple[float, float], ...] = HOLDS, half: float | None = None
) -> Iterator[Swing]:
    """Every way found to take hold of this book and swing it upright.

    The hand can be half a turn further round. `half` (0 or 1) picks one of the two, for a book already in the hand.
    """
    solver = planner.solver
    solver.ignored |= solver.target
    along = book.bottom_end
    # It turns over its bottom end, so upright it stands beyond that end, by as much as it is high now.
    foot = book.middle + along * book.length / 2
    if max(foot[0], (foot + along * book.height)[0]) > EDGE - FROM_EDGE:
        return
    level = np.column_stack([book.over, np.cross(along, book.over), along])
    for inn, high in holds:
        at = book.middle - along * (book.length / 2 - inn) + (0, 0, high * book.height)
        for turned in (0, 1) if half is None else (half,):
            hand = level @ np.diag([-1, -1, 1]) if turned else level
            for start in level_poses(planner, at, hand):
                if (solver.at(start.joints)[1][:, 0] @ hand[:, 0]) < 0:
                    continue  # the same grip, but it came out the other way round
                out = at - PULL_IN * along
                back = solver.straight_line(start, at, out, hand)
                if back is None:
                    continue
                up = _swing_up(planner, book, start)
                if up is None:
                    continue
                for height in IN_FROM:
                    lift = solver.straight_line(back[-1], out, (*out[:2], height), hand, steps=18)
                    if lift is not None:
                        way_in = [np.array([pose.joints for pose in leg[::-1]]) for leg in (lift, back)]
                        yield Swing(way_in, up, (inn, high))
                        break


def _swing_up(planner: Planner, book: OnEdge, start) -> np.ndarray | None:
    """A quarter turn about the bottom end, which has to stay where it is on the table.

    Drawing the book closer meanwhile would bring more places within reach, but the table holds on to that end and twists
    the book in the fingers: by 8 degrees after 5 cm, and 0 of 67 books came up properly after 10 cm or more.
    """
    foot = book.middle + book.bottom_end * book.length / 2
    path = planner.solver.tip(
        start, Tip(tuple(map(float, foot + (0, 0, 0.002))), tuple(book.over), right_up=True)
    )
    if len(path) < 2:
        return None
    # A stretched arm can end up unable to lift its hand at all, and then it can't let go and leave either.
    at, hand = planner.solver.at(path[-1].joints)
    if planner.solver.straight_line(path[-1], at, at + (0, 0, LIFTS), hand, steps=5) is None:
        return None
    return np.array([pose.joints for pose in path])


def reach_for(planner: Planner, joints: np.ndarray, book: OnEdge) -> tuple[Legs, Swing]:
    """The whole way to a book on its edge, and the swing that follows."""
    found = False
    solver = planner.solver
    for swing in swings(planner, book):
        found = True
        solver.ignored &= ~solver.target  # only the last stretch may touch the book
        try:
            return [*planner.cross(joints, swing.way_in[0][0], "the end of it"), *swing.way_in], swing
        except NoPath:
            solver.ignored |= solver.target
            continue
    raise NoPath(
        f"the {planner.arm} arm has no clear way to the end of it"
        if found
        else f"the {planner.arm} arm can't swing it upright there"
    )
