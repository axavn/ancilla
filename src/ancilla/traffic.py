"""Keeps two arms apart while both are moving.

Before an arm sets off, it is worked out which space it will sweep through: the arm, its hand and what it carries, all the
way to the end of its move. It may only go once that space is clear of everything the other arm still has to sweep
through. So whoever is first has the right of way, and the other one waits. As an arm gets on, it gives up the space
behind it.

An arm and what it holds are made up of balls here, a little larger than the real shapes. Comparing balls is so quick that
thousands of pairs of poses can be compared, where asking the simulator about each pair would take minutes.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import pairwise

import mujoco
import numpy as np

from . import layout as L
from .reach import ArmSolver

SPARE = 0.03  # metres of room to keep between the arms when a whole move is planned...
LEAST = 0.015  # ...and when the arm sets off, because it never comes out exactly as planned
SAMPLE = np.radians(5)  # look at the arm this often along its way
FLAT_ENOUGH = 0.03  # a box is covered with balls whose middles are at most twice this far apart
LOOK_AGAIN = 10  # ticks. A waiting arm checks five times a second whether it may go

Balls = tuple[np.ndarray, np.ndarray]  # where the middles are in the shape's own frame, and one radius each


@dataclass(frozen=True)
class Sweep:
    """The space that something takes up along a stretch of its way."""

    middles: np.ndarray  # poses x balls x 3
    radii: np.ndarray
    joints: np.ndarray  # the arm in each of these poses

    def after(self, pose: int) -> "Sweep":
        return replace(self, middles=self.middles[pose:], joints=self.joints[pose:])

    def meets(self, other: "Sweep", room: float) -> bool:
        """Does any part of one come this close to any part of the other, at whatever moment?"""
        near, far = _box(self, room), _box(other, 0.0)
        mine = self.middles[_overlaps(near, far[0].min(axis=0), far[1].max(axis=0))]
        theirs = other.middles[_overlaps(far, near[0].min(axis=0), near[1].max(axis=0))]
        if not len(mine) or not len(theirs):
            return False
        b = theirs.reshape(-1, 3)
        touch = np.tile(other.radii, len(theirs)) + room
        for pose in mine:
            gaps = ((pose[:, None] - b[None]) ** 2).sum(axis=2)
            if (gaps < (self.radii[:, None] + touch[None]) ** 2).any():
                return True
        return False


def _box(sweep: Sweep, room: float) -> tuple[np.ndarray, np.ndarray]:
    """The corners of a box around everything, for each pose."""
    out = (sweep.radii + room)[None, :, None]
    return (sweep.middles - out).min(axis=1), (sweep.middles + out).max(axis=1)


def _overlaps(boxes: tuple[np.ndarray, np.ndarray], low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return ((boxes[0] < high) & (boxes[1] > low)).all(axis=1)


def _cover(middle: np.ndarray, half: np.ndarray) -> Balls:
    """Balls that together cover a box."""
    many = np.ceil(half / max(FLAT_ENOUGH, half.min())).astype(int)
    cell = half / many
    steps = [(-h + c * (2 * np.arange(n) + 1)) for h, c, n in zip(half, cell, many, strict=True)]
    middles = np.stack(np.meshgrid(*steps, indexing="ij"), axis=-1).reshape(-1, 3) + middle
    return middles, np.full(len(middles), np.linalg.norm(cell))


class Outline:
    """An arm as a set of balls."""

    def __init__(self, solver: ArmSolver, arm: str):
        self.solver, model = solver, solver.model
        fixed = (f"{arm}/link0", f"{arm}/link1")  # these stay over the base, where the other arm never comes
        self.arm = {
            g: self._balls(g)
            for g in np.flatnonzero(solver.arm_geoms & solver.solid)
            if solver.owner[g] not in fixed and model.geom_aabb[g][3:].max() > 0.01
        }

    def _balls(self, geom: int) -> Balls:
        aabb = self.solver.model.geom_aabb[geom]
        return _cover(aabb[:3], aabb[3:])

    def sweep(self, legs: list[np.ndarray]) -> Sweep | None:
        """Everything the arm, and what it holds or is imagined to hold, passes through on these legs."""
        poses = _along(legs)
        if not len(poses):
            return None
        solver, shapes = self.solver, list(self.arm.items())
        if solver.held_qpos is not None:
            names = [
                solver.holds[0],
                *(name for name, cup in solver.inside.items() if cup == solver.holds[0]),
            ]
            shapes += self._held(names)
        middles = []
        for joints in poses:
            solver.at(joints)
            data = solver.data
            now = [
                data.geom_xpos[g] + balls @ data.geom_xmat[g].reshape(3, 3).T
                for g, (balls, _) in shapes
                if g >= 0
            ]
            if solver.held_qpos is not None:
                site = data.site_xmat[solver.site].reshape(3, 3)
                now += [data.site_xpos[solver.site] + balls @ site.T for g, (balls, _) in shapes if g < 0]
            middles.append(np.concatenate(now))
        return Sweep(np.array(middles), np.concatenate([radii for _, (_, radii) in shapes]), np.array(poses))

    def _held(self, names: list[str]) -> list[tuple[int, Balls]]:
        """What is in the hand, seen from the hand. What stands in a cup goes along with it."""
        solver, model, found = self.solver, self.solver.model, []
        name, offset, turn, _ = solver.holds
        cup = solver.data.body(name)
        for geom in np.flatnonzero(np.isin(solver.owner, names) & solver.solid):
            balls, radii = self._balls(geom)
            shape = np.zeros(9)
            mujoco.mju_quat2Mat(shape, model.geom_quat[geom])
            in_body = model.geom_pos[geom] + balls @ shape.reshape(3, 3).T
            if solver.owner[geom] != name:  # from its own frame to that of the cup it stands in
                body, frame = solver.data.body(solver.owner[geom]), cup.xmat.reshape(3, 3)
                in_body = (body.xpos + in_body @ body.xmat.reshape(3, 3).T - cup.xpos) @ frame
            found.append((-1, (offset + in_body @ turn.T, radii)))
        return found


def _along(legs: list[np.ndarray]) -> list[np.ndarray]:
    poses: list[np.ndarray] = []
    for leg in legs:
        for a, b in pairwise(leg):
            count = max(int(np.ceil(np.abs(b - a).max() / SAMPLE)), 1)
            poses += [a + (b - a) * t for t in np.linspace(0, 1, count, endpoint=False)]
        poses.append(leg[-1])
    return poses


class Traffic:
    """Who may go where. `now` is the movement an arm is making, `later` the rest of its move as it was planned."""

    def __init__(self, solvers: dict[str, ArmSolver], where: Callable[[str], np.ndarray]):
        """`where` gives the joint angles of an arm at this moment."""
        self.outlines = {arm: Outline(solver, arm) for arm, solver in solvers.items()}
        self.where = where
        self.now: dict[str, Sweep | None] = dict.fromkeys(L.ARMS)
        self.later: dict[str, list[Sweep]] = {arm: [] for arm in L.ARMS}
        self.resting: set[str] = set()  # arms in their resting pose. Every plan already leaves room for those
        self.waiting: list[str] = []  # the one that has waited longest comes first
        self.retreating: set[str] = set()  # arms that only want to go back to rest
        self.idle: set[str] = set()  # arms without a job. They stay where they are
        self.no_way_round: set[str] = (
            set()
        )  # arms that found no way past the other one, as it stands there now

    def _claimed(self, arm: str) -> list[Sweep]:
        """All the space an arm still needs."""
        if arm in self.resting:
            return []
        now = self.now[arm]
        if now is not None:  # what lies behind it is free again
            passed = int(np.abs(now.joints - self.where(arm)).max(axis=1).argmin())
            now = self.now[arm] = now.after(max(passed - 1, 0))
        return [sweep for sweep in (now, *self.later[arm]) if sweep is not None]

    def clear(self, arm: str, sweeps: list[Sweep], room: float = SPARE) -> bool:
        """Is this space free of all that the other arm still needs?"""
        other = next(name for name in L.ARMS if name != arm)
        theirs = self._claimed(other)
        return not any(mine.meets(their, room) for mine in sweeps for their in theirs)

    def may_go(self, arm: str, legs: list[np.ndarray], around_it: bool = False) -> bool:
        """May the arm set off along these legs? If so, the space is its own from now on.

        With `around_it` the other arm is standing still, and only has a right to the space where it stands.
        """
        sweep = self.outlines[arm].sweep(legs)
        if sweep is None:
            return True
        if around_it:
            other = next(name for name in L.ARMS if name != arm)
            if sweep.meets(self.outlines[other].sweep([self.where(other)[None]]), LEAST):
                return False
        elif not self.clear(arm, [sweep], LEAST):
            return False
        self.no_way_round.clear()
        self.now[arm] = sweep
        self.resting.discard(arm)
        return True

    def standing(self, arm: str) -> bool:
        """Is the other arm not going to move, because it has nothing to do or is waiting itself?"""
        other = next(name for name in L.ARMS if name != arm)
        return other in self.waiting or other in self.idle

    def jammed(self, arm: str) -> bool:
        """Is this arm going to wait forever? It is if it can't get past one that has nothing to do.

        If both wait and neither gets past the other, the one that began to wait last has to give in.
        Unless that one is only making room: then it is the other one.
        """
        if arm not in self.no_way_round or not self.standing(arm):
            return False
        if len(self.waiting) < len(L.ARMS):
            return True
        if len(self.no_way_round) < len(L.ARMS):
            return False  # the other one may still find a way
        working = [name for name in self.waiting if name not in self.retreating]
        return (working or self.waiting)[-1] == arm
