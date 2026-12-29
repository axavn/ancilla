"""Pushing a book that lies flat along the table, and pinching what sticks out over the edge of it.

Two hands stand a flat book up (tilting.py), but only where both can reach it and where nothing is in the way. If it lies
somewhere else, one hand comes down beside or behind it and pushes it there first, never over the edge of the table.

Only a napkin, slid off its stack (napkins.py), is taken at the edge: the hand comes in from the side, level and half of it
below the table top, pinches what sticks out, and swings it up. This file only plans. Mover carries it out.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np

from . import layout as L
from .paths import Legs, NoPath, Planner
from .reach import JOINT_MARGIN, Reach, Tip, hand_down, turn_about

EDGE = L.TABLE_SIZE[0] / 2  # x of the table's front edge
PINCH_X = (0.046, 0.056, 0.064)  # this far beyond the edge: the hand is about 9 cm deep, wrist included
PINCH_IN = 0.03  # how far the fingertips reach in over the side
SQUARE = 25.0  # a book turned further than this from straight can't be pushed squarely
FINGER = 0.012  # half the depth of a finger, seen from the side
FINGERS_APART = 0.08  # between the open fingertips
ON_THE_EDGE = 0.005  # a finger that pushes stays this far from the corner
NEARLY_STRAIGHT = 0.09  # radians: turned less than this, any push will do
ASIDE = (0.0, 0.015, -0.015, 0.03, -0.03, 0.05, -0.05)  # places to push, from the middle of the book
MOST_SKEW = 0.35  # radians: how crooked the hand may come down behind a crooked book
LOW = 0.0075  # the height to push at: the fingertips are 3 mm above the table
# A hand that pushes gives way by a degree or two, and then the fingers face a little downwards. They press the book onto the
# table (60 N forwards gave 60 N down) and it jams: pushing harder only makes it stick more. So the fingertips lean forwards,
# and then the push always points slightly up. The hand also rises a little as it starts.
LEAN = np.radians(8)
RISE = (0.004, 0.007)
PUSH = (0.4, 0.9)
GETS_AWAY = 0.10  # afterwards the hand has to be able to rise this far. A stretched arm got stuck right above the book
NEARLY_SQUARE = np.radians(1.0)  # turned less than this, in line with the book is as good as straight
STANDS_IN = (
    0.03  # it has to stand with its middle at least this far from the edge of the table, or it falls off
)
PULL_IN = 0.10  # the hand comes in from this far to the side


@dataclass(frozen=True)
class Lying:
    """A book on the table: where its middle is, how far it is turned from straight (radians), and its size."""

    x: float
    y: float
    turn: float
    length: float  # towards the user
    width: float
    thick: float
    on: float = 0.0  # height of what it lies on

    @property
    def half_depth(self) -> float:
        """From its middle to its front, allowing for how it is turned."""
        return self.length / 2 * abs(np.cos(self.turn)) + self.width / 2 * abs(np.sin(self.turn))

    def straightens(self, aside: float, skew: float) -> bool:
        """Would a push from here, this far beside its middle and with the hand this crooked, turn it straight?

        The back edge of a crooked book has swung out to one side. So behind its middle, one finger may miss it, and the
        other then spins the book further round. What counts is the finger that touches it first, and on which side of
        the middle that is.
        """
        if abs(self.turn) < NEARLY_STRAIGHT:
            return True
        edge, half = -self.length / 2 * np.sin(self.turn), self.width / 2 * np.cos(self.turn) - ON_THE_EDGE
        apart = FINGERS_APART / 2 * np.cos(skew)
        touching = [y for y in (aside - apart, aside + apart) if abs(y - edge) < half]
        if len(touching) == 2 and abs(skew - self.turn) < NEARLY_STRAIGHT:
            return touching[0] < 0 < touching[1]  # both at once
        gaps = {y: (y - aside) * np.tan(skew) - y * np.tan(self.turn) for y in touching}
        return bool(gaps) and min(gaps, key=gaps.get) * self.turn > 0

    @property
    def half_width(self) -> float:
        """The same sideways."""
        return self.width / 2 * abs(np.cos(self.turn)) + self.length / 2 * abs(np.sin(self.turn))

    @property
    def sticks_out(self) -> float:
        return self.x + self.length / 2 - EDGE


@dataclass(frozen=True)
class Shove:
    """One push over the table: straight ahead, and until the edge that is being pushed gets here."""

    towards: tuple[float, float]  # (1, 0) is towards the user
    until: float  # measured along `towards`, from the middle of the table

    def turned(self, book: Lying) -> Lying:
        """The same book, seen with the direction of the push as x."""
        (x, y), sideways = self.towards, self.towards[0] == 0
        length, width = (book.width, book.length) if sideways else (book.length, book.width)
        return Lying(x * book.x + y * book.y, x * book.y - y * book.x, book.turn, length, width, book.thick)

    def far(self, book: Lying) -> float:
        """How far the book will go."""
        seen = self.turned(book)
        return self.until + seen.length / 2 - seen.x


def push(planner: Planner, joints: np.ndarray, book: Lying, shove: Shove, rise: float = RISE[0]) -> Legs:
    """Come down behind the book and push it along. Both fingers push, 8 cm apart, so it goes straight."""
    solver, problem = planner.solver, None
    book_only, seen, (dx, dy) = solver.target.copy(), shove.turned(book), shove.towards
    skews = [0.0, float(np.clip(book.turn, -MOST_SKEW, MOST_SKEW)), 0.26, -0.26]
    if abs(book.turn) >= NEARLY_STRAIGHT:
        skews[:2] = skews[1::-1]  # as crooked as the book, so that both fingers touch it from the start
    for gap in (0.018, 0.006):
        for aside in ASIDE:
            for skew in skews:
                if not seen.straightens(aside, skew):
                    continue
                x, y = seen.x - seen.half_depth - FINGER - gap, seen.y + aside
                start = (dx * x - dy * y, dy * x + dx * y, 0.0)
                solver.ignored &= ~book_only
                try:
                    legs = planner.to_place(
                        joints,
                        start,
                        "the table behind it",
                        LOW,
                        closing=(np.arctan2(dy, dx) + np.pi / 2 + skew,),
                    )
                except NoPath as no_way:
                    problem = problem or no_way
                    continue
                solver.ignored |= book_only
                path = _push_straight(planner, legs[-1][-1], skew, shove, rise)
                if path is not None:
                    return [*legs, path]
    blockers = problem.blockers if problem else []
    why = f" because of the {' and the '.join(blockers)}" if blockers else ""
    raise NoPath(f"the {planner.arm} arm can't get behind it to push it{why}", blockers)


def _push_straight(
    planner: Planner, start: np.ndarray, skew: float, shove: Shove, rise: float
) -> np.ndarray | None:
    """Push along, straightening the hand on the way if it had to come down at an angle.

    The book turns until it is square against both fingers, so it ends up as straight as the hand does.
    """
    solver, path = planner.solver, [Reach(start, 0.0, JOINT_MARGIN)]
    begin, ahead = solver.at(start)[0], np.array([*shove.towards, 0.0])
    across = np.arctan2(ahead[1], ahead[0]) + np.pi / 2
    # A little further than needed, because the arm lags behind by a few mm while it pushes.
    far = shove.until + 0.005 - FINGER - begin @ ahead
    leaning = turn_about(np.cross(ahead, (0.0, 0.0, 1.0)), LEAN)
    for part in (1 / 3, 2 / 3, 1.0):  # still behind the book
        lean = turn_about(np.cross(ahead, (0.0, 0.0, 1.0)), LEAN * part)
        pose = solver.solve(path[-1].joints, begin, lean @ hand_down(across + skew))
        if pose is None or solver.touching():
            return None
        path.append(pose)
    for t in np.linspace(0, 1, 21)[1:]:
        turned, up = skew * max(1 - 2 * t, 0.0), rise * min(4 * t, 1.0)
        at = begin + ahead * far * t + (0, 0, up)
        pose = solver.solve(path[-1].joints, at, leaning @ hand_down(across + turned))
        if pose is None or pose.margin < JOINT_MARGIN or solver.touching():
            return None
        if np.abs(pose.joints - path[-1].joints).max() > np.radians(15):
            return None
        path.append(pose)
    return np.array([pose.joints for pose in path])


def pinch(planner: Planner, joints: np.ndarray, book: Lying) -> tuple[Legs, np.ndarray]:
    """The way in to pinch what sticks out over the edge, and then the swing that stands the book up."""
    solver, side = planner.solver, 1 if planner.arm == "right" else -1
    solver.ignored |= solver.target
    along = np.array([np.cos(book.turn), np.sin(book.turn), 0.0])
    outward = side * np.array([-along[1], along[0], 0.0])
    near_side = np.array([book.x, book.y, 0.0]) + outward * (book.width / 2 - PINCH_IN)
    # The fingers close from above and below, so the hand needn't be as crooked as the book. In line with a crooked book,
    # the outer side of the hand can swing into the edge of the table. Coming in straight, it never does.
    ways = [-outward] if abs(book.turn) < NEARLY_SQUARE else [-outward, np.array([0.0, -side, 0.0])]
    # A crooked book swings towards the edge or away from it. If its middle would come too close, it is pulled back meanwhile.
    stands_at = book.x - outward[0] * book.width / 2
    back_on = max(0.0, stands_at - (EDGE - STANDS_IN)) * along
    swung_too_little = False
    # The closest first, for the best hold. A thin book lies lower, and then the wrist needs more room.
    for fingers, beyond in product(ways, PINCH_X):
        if beyond > book.sticks_out - FINGER:
            continue
        at = (
            near_side
            + along * (EDGE + beyond - near_side[0]) / along[0]
            + (0, 0, book.on + book.thick / 2 + 0.0005)
        )
        far_edge = at - outward * (book.width - PINCH_IN)
        for start in level_poses(planner, at, _level(fingers)):
            rotation = solver.at(start.joints)[1]
            out = at - PULL_IN * fingers
            back = solver.straight_line(start, at, out, rotation)
            if back is None:
                continue
            for height in (0.30, 0.22, 0.16):
                lift = solver.straight_line(back[-1], out, (*out[:2], height), rotation, steps=18)
                if lift is None:
                    continue
                try:
                    there = planner.cross(joints, lift[-1].joints, "the edge of the table")
                except NoPath:
                    continue
                # In the centre the arm can't swing the book right up on the spot, so it draws it closer on the way.
                for closer in (0.0, 0.05, 0.10, 0.15):
                    tip = Tip(
                        (far_edge[0], far_edge[1], book.on + 0.002),
                        tuple(side * along),
                        tuple(np.array([0.0, side * closer, 0.0]) - back_on),
                        True,
                    )
                    swing = solver.tip(start, tip)
                    if len(swing) > 1 and _can_leave(planner, swing[-1].joints):
                        way = [np.array([pose.joints for pose in leg[::-1]]) for leg in (lift, back)]
                        return [*there, *way], np.array([pose.joints for pose in swing])
                swung_too_little = True
                break
    raise NoPath(
        f"the {planner.arm} arm can't swing it up"
        if swung_too_little
        else f"the {planner.arm} arm can't get its hand to the edge of the table there"
    )


def _level(fingers: np.ndarray) -> np.ndarray:
    """The hand level, with its fingers pointing this way and closing up and down."""
    up = np.array([0.0, 0.0, 1.0])
    return np.column_stack([up, np.cross(fingers, up), fingers])


def _can_leave(planner: Planner, joints: np.ndarray) -> bool:
    """Once the book stands and has been let go of, can the hand get up and away from it?"""
    try:
        legs = planner.back_up(joints)
        return bool(legs) and bool(
            planner.solver.at(legs[-1][-1])[0][2] > planner.solver.at(joints)[0][2] + GETS_AWAY
        )
    except NoPath:
        return False
    finally:
        planner.solver.ignored |= planner.solver.target


def level_poses(planner: Planner, at: np.ndarray, rotation: np.ndarray):
    """Arm shapes that hold the hand level at this point."""
    solver, seen = planner.solver, []
    for guess in solver.guesses(at):
        for bend in (0.0, 1.2, -1.2):
            shape = np.clip(guess + (0, 0.5, 0, 0, bend, 0.4, 0), solver.low + 0.06, solver.high - 0.06)
            pose = solver.solve(shape, at, rotation)
            if pose is None or any(np.abs(pose.joints - old).max() < 0.1 for old in seen):
                continue
            seen.append(pose.joints)
            if pose.margin >= JOINT_MARGIN and not solver.touching():
                yield pose
