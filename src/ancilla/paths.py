"""Plans how an arm gets from where it is to a spot: lift straight up, travel across, come straight down.

A path is a list of legs. Each leg is a list of joint poses, and the arm pauses between legs.
"""

from itertools import pairwise

import numpy as np

from .reach import CLEARANCE, HOME, JOINT_MARGIN, ArmSolver, Reach, reach_spot

TRAVEL_HEIGHT = 0.30  # the hand crosses the table at least this high, clear of the bin and tall objects
CHECK_EVERY = np.radians(2)  # test for bumps at least this often along the way

Legs = list[np.ndarray]


class NoPath(Exception):
    """The arm can't get there. The message says why, in words the agent can use."""


class Planner:
    """Plans for one arm, and remembers the way down to each place it has already worked out."""

    def __init__(self, solver: ArmSolver, arm: str):
        self.solver, self.arm = solver, arm
        self._ways_down: dict[tuple[float, ...], list[Reach]] = {}

    def to_place(self, joints: np.ndarray, position, name: str) -> Legs:
        """Legs from the current joint angles to just above a surface at `position`."""
        down = self._way_down(tuple(float(v) for v in position))
        if down is None:
            raise NoPath(f"the {self.arm} arm can't reach {name}")
        last = np.array([pose.joints for pose in down])
        for climb in self._lifts(last[0]):  # come down the whole way from travelling height, not just the end
            whole = last if climb is None else np.concatenate([climb[::-1], last[1:]])
            try:
                return [*self._across(joints, whole[0], name), whole]
            except NoPath:
                continue
        raise NoPath(f"the {self.arm} arm has no clear way to {name}")

    def home(self, joints: np.ndarray) -> Legs:
        return self._across(joints, HOME, "its resting pose")

    def _way_down(self, position) -> list[Reach] | None:
        known = self._ways_down.get(position)
        if known and all(self._clear(pose.joints, 0.0) for pose in known):
            return known
        found = reach_spot(self.solver, position)
        if found:
            self._ways_down[position] = found
        return found

    def _across(self, start: np.ndarray, end: np.ndarray, name: str) -> Legs:
        """Lift, then travel, straight there if nothing is in the way and by way of the resting pose if not."""
        for lift in self._lifts(start):
            top = start if lift is None else lift[-1]
            for stops in ([top, end], [top, HOME, end]):
                hops = [np.array(hop) for hop in pairwise(stops)]
                if all(self._hop_is_clear(*hop) for hop in hops):
                    legs = ([] if lift is None else [lift]) + hops
                    return [leg for leg in legs if np.abs(leg[-1] - leg[0]).max() > 1e-3]
        raise NoPath(f"the {self.arm} arm has no clear way to {name}")

    def _lifts(self, start: np.ndarray):
        """Ways to raise the hand before travelling, highest first. None means it is high enough already."""
        position, rotation = self.solver.at(start)
        if position[2] >= TRAVEL_HEIGHT - 0.005:
            yield None
            return
        here = Reach(start, 0.0, max(self.solver.room(start), JOINT_MARGIN))
        for height in (TRAVEL_HEIGHT, position[2] + 0.12, position[2] + 0.06):
            path = self.solver.straight_line(here, position, (*position[:2], height), rotation)
            if path is not None:
                yield np.array([pose.joints for pose in path])

    def _hop_is_clear(self, a: np.ndarray, b: np.ndarray) -> bool:
        steps = int(np.ceil(np.abs(b - a).max() / CHECK_EVERY)) + 1
        return all(self._clear(a + (b - a) * t, CLEARANCE) for t in np.linspace(0, 1, steps))

    def _clear(self, joints: np.ndarray, clearance: float) -> bool:
        self.solver.at(joints)
        return not self.solver.touching(clearance)
