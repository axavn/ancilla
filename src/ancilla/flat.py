"""Standing up a book that lies flat, so that it can then be picked up like anything else.

Fingers can't get under it, so the arm makes room for them:
  1. push it from behind until its front sticks out over the edge of the table;
  2. come in from the side, with the hand level and half of it below the table top, and pinch what sticks out;
  3. swing it up over its far edge, which stays on the table and carries most of the weight, and let go.

The right arm pinches the right-hand side and the left arm the left, so the book ends up on its left or its right
long edge. This file only plans. Mover carries it out and checks the result.
"""

from dataclasses import dataclass

import numpy as np

from . import layout as L
from .paths import Legs, NoPath, Planner
from .reach import JOINT_MARGIN, Reach, Tip, hand_down

EDGE = L.TABLE_SIZE[0] / 2  # x of the table's front edge
STICKS_OUT = 0.075  # push until this much is past the edge
AT_LEAST = 0.055  # less than this and the hand would hit the table
PINCH_X = (0.046, 0.056, 0.064)  # this far beyond the edge: the hand is about 9 cm deep, wrist included
PINCH_IN = 0.03  # how far the fingertips reach in over the side
SQUARE = 25.0  # a book turned further than this from straight can't be pushed squarely
FINGER = 0.012  # half the depth of a finger, seen from the side
LOW = 0.0075  # the height to push at: the fingertips are 3 mm above the table
# If the fingers drag the book down while they push, it jams on the table. So the hand rises a little as it starts,
# and leans slightly upwards. If it jams all the same, the second push does more of both.
RISE = (0.004, 0.007)
PUSH = ((1.0, 0.0, 0.4), (1.0, 0.0, 0.9))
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

    @property
    def half_depth(self) -> float:
        """From its middle to its front, allowing for how it is turned."""
        return self.length / 2 * abs(np.cos(self.turn)) + self.width / 2 * abs(np.sin(self.turn))

    @property
    def sticks_out(self) -> float:
        return self.x + self.length / 2 - EDGE

    @property
    def to_go(self) -> float:
        """How far it still has to be pushed, once the hand has pushed it straight."""
        return STICKS_OUT - self.sticks_out


def push(planner: Planner, joints: np.ndarray, book: Lying, rise: float = RISE[0]) -> Legs:
    """Come down behind the book and push it towards the user. Both fingers push, 8 cm apart, so it goes straight."""
    solver, problem = planner.solver, None
    book_only = solver.target.copy()
    for gap in (0.018, 0.006):
        for aside in (0.0, 0.03, -0.03, 0.05, -0.05):
            for skew in (0.0, 0.26, -0.26):
                start = (book.x - book.half_depth - FINGER - gap, book.y + aside, 0.0)
                solver.ignored &= ~book_only
                try:
                    legs = planner.to_place(
                        joints, start, "the table behind it", LOW, closing=(np.pi / 2 + skew,)
                    )
                except NoPath as no_way:
                    problem = problem or no_way
                    continue
                solver.ignored |= book_only
                path = _push_straight(planner, legs[-1][-1], skew, book, rise)
                if path is not None:
                    return [*legs, path]
    raise NoPath(
        f"the {planner.arm} arm can't get behind it to push it", problem.blockers if problem else None
    )


def _push_straight(
    planner: Planner, start: np.ndarray, skew: float, book: Lying, rise: float
) -> np.ndarray | None:
    """Push towards the user, straightening the hand on the way if it had to come down at an angle.

    The book turns until it is square against both fingers, so it ends up as straight as the hand does.
    """
    solver, path = planner.solver, [Reach(start, 0.0, JOINT_MARGIN)]
    x, y, z = solver.at(start)[0]
    # A little further than needed, because the arm lags behind by a few mm while it pushes.
    end = EDGE + STICKS_OUT + 0.005 - book.length - FINGER
    for t in np.linspace(0, 1, 21)[1:]:
        turned, up = skew * max(1 - 2 * t, 0.0), rise * min(4 * t, 1.0)
        pose = solver.solve(path[-1].joints, (x + (end - x) * t, y, z + up), hand_down(np.pi / 2 + turned))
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
    outward, up = side * np.array([-along[1], along[0], 0.0]), np.array([0.0, 0.0, 1.0])
    fingers = -outward
    level = np.column_stack([up, np.cross(fingers, up), fingers])  # closing up and down
    near_side = np.array([book.x, book.y, 0.0]) + outward * (book.width / 2 - PINCH_IN)
    swung_too_little = False
    # The closest first, for the best hold. A thin book lies lower, and then the wrist needs more room.
    for beyond in PINCH_X:
        if beyond > book.sticks_out - FINGER:
            break
        at = near_side + along * (EDGE + beyond - near_side[0]) / along[0] + (0, 0, book.thick / 2 + 0.0005)
        far_edge = at + fingers * (book.width - PINCH_IN)
        for start in _level_poses(planner, at, level):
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
                        (far_edge[0], far_edge[1], 0.002),
                        tuple(side * along),
                        (0.0, side * closer, 0.0),
                        True,
                    )
                    swing = solver.tip(start, tip)
                    if len(swing) > 1:
                        way = [np.array([pose.joints for pose in leg[::-1]]) for leg in (lift, back)]
                        return [*there, *way], np.array([pose.joints for pose in swing])
                swung_too_little = True
                break
    raise NoPath(
        f"the {planner.arm} arm can't swing it up"
        if swung_too_little
        else f"the {planner.arm} arm can't get its hand to the edge of the table there"
    )


def _level_poses(planner: Planner, at: np.ndarray, rotation: np.ndarray):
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
