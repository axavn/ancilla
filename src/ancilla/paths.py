"""Plans how an arm gets from where it is to a spot: lift straight up, travel across, come straight down.

A path is a list of legs. Each leg is a list of joint poses, and the arm pauses between legs.
"""

from collections.abc import Callable
from itertools import pairwise

import numpy as np

from .reach import CLEARANCE, GRASP_HEIGHT, HOME, JOINT_MARGIN, ArmSolver, Reach, reach_spot

TRAVEL_HEIGHT = 0.30  # the hand crosses the table at least this high, clear of the bin and tall objects
CHECK_EVERY = np.radians(2)  # test for bumps at least this often along the way

Legs = list[np.ndarray]
Closing = tuple[float, ...] | None  # directions the fingers may close along; None means any


class NoPath(Exception):
    """The arm can't get there. The message says why, in words the agent can use."""

    def __init__(self, reason: str, blockers: list[str] | None = None):
        super().__init__(reason)
        self.blockers = blockers or []  # loose objects that are the only thing in the way


class Planner:
    """Plans for one arm, and remembers the way down to each place it has already worked out."""

    def __init__(self, solver: ArmSolver, arm: str):
        self.solver, self.arm = solver, arm
        self._ways_down: dict[tuple, list[Reach]] = {}

    def to_place(
        self,
        joints: np.ndarray,
        position,
        name: str,
        height: float = GRASP_HEIGHT,
        travel: float = TRAVEL_HEIGHT,
        closing: Closing = None,
    ) -> Legs:
        """Legs from the current joint angles to `height` above a surface, crossing at `travel` height."""
        last = np.array([pose.joints for pose in self.way_down(position, name, height, travel, closing)])
        for climb in self._lifts(
            last[0], travel
        ):  # come down the whole way from travelling height, not just the end
            whole = last if climb is None else np.concatenate([climb[::-1], last[1:]])
            try:
                return [*self._across(joints, whole[0], name, travel), whole]
            except NoPath:
                continue
        raise NoPath(f"the {self.arm} arm has no clear way to {name}")

    def home(self, joints: np.ndarray) -> Legs:
        return self._across(joints, HOME, "its resting pose")

    def up(self, joints: np.ndarray) -> Legs:
        """Straight up and out of the way."""
        for lift in self._lifts(joints, TRAVEL_HEIGHT):
            return [] if lift is None else [lift]
        raise NoPath(f"the {self.arm} arm has no clear way up")

    def way_down(
        self,
        position,
        name: str,
        height: float = GRASP_HEIGHT,
        travel: float = TRAVEL_HEIGHT,
        closing: Closing = None,
    ) -> list[Reach]:
        """The last stretch, straight down. Raises NoPath with the reason if there isn't one.

        Only ways that the arm can also get to, crossing at `travel` height from its resting pose, count.
        """
        key = (*(round(float(v), 5) for v in position), round(height, 5), round(travel, 5), closing)
        known = self._ways_down.get(key)
        if known and all(self._clear(pose.joints, 0.0) for pose in known) and self._from_rest(known, travel):
            return known

        def search() -> list[Reach] | None:
            return reach_spot(
                self.solver, position, height, closing, lambda way: self._from_rest(way, travel)
            )

        found = search()
        if found:
            self._ways_down[key] = found
            return found
        in_the_way = self._what_is_in_the_way(search)
        if in_the_way is None:
            raise NoPath(f"the {self.arm} arm can't reach {name}")
        if in_the_way:
            raise NoPath(
                f"the {self.arm} arm can't get to {name} because of the {' and the '.join(in_the_way)}",
                in_the_way,
            )
        raise NoPath(f"the {self.arm} arm has no clear way to {name}")

    def _from_rest(self, way: list[Reach], travel: float) -> bool:
        """Can the arm get from its resting pose to the top of this way down?"""
        start = way[0].joints
        return any(
            self._hop_is_clear(HOME, start if climb is None else climb[-1])
            for climb in self._lifts(start, travel)
        )

    def _what_is_in_the_way(self, search: Callable[[], list[Reach] | None]) -> list[str] | None:
        """The loose objects that spoil an otherwise good way down, or None if there is no way anyhow."""
        solver = self.solver
        obstacles = solver.loose & ~solver.held & ~solver.target
        if solver.ignored[obstacles].all():
            return None
        solver.ignored[obstacles] = True
        way = search()
        solver.ignored[obstacles] = False
        if way is None:
            return None
        hit = set()
        for pose in way:
            solver.at(pose.joints)
            hit.update(name for pair in solver.touching() for name in pair)
        return sorted(hit & set(solver.owner[obstacles]))

    def _across(self, start: np.ndarray, end: np.ndarray, name: str, travel: float = TRAVEL_HEIGHT) -> Legs:
        """Lift, then travel, straight there if nothing is in the way and by way of the resting pose if not."""
        for lift in self._lifts(start, travel):
            top = start if lift is None else lift[-1]
            for stops in ([top, end], [top, HOME, end]):
                hops = [np.array(hop) for hop in pairwise(stops)]
                if all(self._hop_is_clear(*hop) for hop in hops):
                    legs = ([] if lift is None else [lift]) + hops
                    return [leg for leg in legs if np.abs(leg[-1] - leg[0]).max() > 1e-3]
        raise NoPath(f"the {self.arm} arm has no clear way to {name}")

    def _lifts(self, start: np.ndarray, travel: float):
        """Ways to raise the hand before travelling, highest first. None means it is high enough already."""
        position, rotation = self.solver.at(start)
        if position[2] >= travel - 0.005:
            yield None
            return
        here = Reach(start, 0.0, max(self.solver.room(start), JOINT_MARGIN))
        for height in (travel, position[2] + 0.12, position[2] + 0.06):
            path = self.solver.straight_line(here, position, (*position[:2], height), rotation)
            if path is not None:
                yield np.array([pose.joints for pose in path])

    def _hop_is_clear(self, a: np.ndarray, b: np.ndarray) -> bool:
        steps = int(np.ceil(np.abs(b - a).max() / CHECK_EVERY)) + 1
        return all(self._clear(a + (b - a) * t, CLEARANCE) for t in np.linspace(0, 1, steps))

    def _clear(self, joints: np.ndarray, clearance: float) -> bool:
        self.solver.at(joints)
        return not self.solver.touching(clearance)
