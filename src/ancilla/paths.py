"""Plans how an arm gets from where it is to a spot: lift straight up, travel across, come straight down.

A path is a list of legs. Each leg is a list of joint poses, and the arm pauses between legs.
"""

from collections.abc import Callable
from itertools import pairwise

import numpy as np

from .reach import (
    CLEARANCE,
    GRASP_HEIGHT,
    HOME,
    JOINT_MARGIN,
    TIP_LEAST,
    TIP_STEP,
    ArmSolver,
    Reach,
    Tip,
    reach_spot,
)

TRAVEL_HEIGHT = 0.30  # the hand crosses the table at least this high, clear of the bin and tall objects
BACK_OUT = (0.09, 0.075, 0.06)  # how far the hand pulls back after laying something down, best first
MOST_TILT = np.radians(20)  # while crossing with something in the hand. At 49 degrees the textbook slid out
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
        self._hopeless: dict[tuple, NoPath] = {}  # what couldn't be done, for as long as nothing moves

    def to_place(
        self,
        joints: np.ndarray,
        position,
        name: str,
        height: float = GRASP_HEIGHT,
        travel: float = TRAVEL_HEIGHT,
        closing: Closing = None,
        exact: bool = False,
        tip: Tip | None = None,
    ) -> Legs:
        """Legs from the current joint angles to `height` above a surface, crossing at `travel` height.

        With a `tip`, a last leg tips over what the hand is holding.
        """
        way = self.way_down(position, name, height, travel, closing, exact, tip)
        last = np.array([pose.joints for pose in way])
        tipping = [np.array([pose.joints for pose in self._tipping(way[-1], tip)])] if tip else []
        for climb in self._lifts(
            last[0], travel
        ):  # come down the whole way from travelling height, not just the end
            whole = last if climb is None else np.concatenate([climb[::-1], last[1:]])
            try:
                return [*self._across(joints, whole[0], name, travel), whole, *tipping]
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

    def cross(self, joints: np.ndarray, end: np.ndarray, name: str) -> Legs:
        """Lift and travel to some other pose."""
        return self._across(joints, end, name)

    def back_up(self, joints: np.ndarray) -> Legs:
        """Straight up, away from an object that the open fingers are still touching or around."""
        self.solver.ignored |= self.solver.target
        return self.up(joints)

    def back_off(self, joints: np.ndarray) -> Legs:
        """Pull the open fingers straight back off something they have just laid down, then go up."""
        self.solver.ignored |= self.solver.target  # it rests on the lower finger until that has slid out
        for far in BACK_OUT:
            position, rotation = self.solver.at(joints)
            here = Reach(joints, 0.0, max(self.solver.room(joints), JOINT_MARGIN))
            path = self.solver.straight_line(here, position, position - far * rotation[:, 2], rotation)
            if path is None:
                continue
            back = np.array([pose.joints for pose in path])
            try:
                return [back, *self.up(back[-1])]
            except NoPath:
                continue
        raise NoPath(f"the {self.arm} arm has no clear way back")

    def _tipping(self, start: Reach, tip: Tip) -> list[Reach]:
        """Poses that lay down what the hand holds, as low as it can go and still get its fingers out again.

        Empty if there are none.
        """
        path = self.solver.tip(start, tip)
        for end in range(len(path), round(TIP_LEAST / TIP_STEP), -1):
            with self.solver.empty_handed():
                try:
                    self.back_off(path[end - 1].joints)
                    return path[:end]
                except NoPath:
                    continue
        return []

    def way_down(
        self,
        position,
        name: str,
        height: float = GRASP_HEIGHT,
        travel: float = TRAVEL_HEIGHT,
        closing: Closing = None,
        exact: bool = False,
        tip: Tip | None = None,
        explain: bool = True,
    ) -> list[Reach]:
        """The last stretch, straight down. Raises NoPath with the reason if there isn't one.

        Only ways that the arm can also get to, crossing at `travel` height from its resting pose, count.
        Finding out what is in the way takes as long as the search itself. Leave out `explain` if nobody will ask.
        """
        spot = tuple(round(float(v), 5) for v in position)
        key = (*spot, round(height, 5), round(travel, 5), closing, exact, tip)

        def good(way: list[Reach]) -> bool:
            return self._from_rest(way, travel) and (tip is None or bool(self._tipping(way[-1], tip)))

        known = self._ways_down.get(key)
        if known and all(self._clear(pose.joints, 0.0) for pose in known) and good(known):
            return known

        now = (key, self.solver.situation())
        if now in self._hopeless and (self._hopeless[now].explained or not explain):
            raise self._hopeless[now]

        def fail(reason: str, blockers: list[str] | None = None, explained: bool = True) -> NoPath:
            if len(self._hopeless) > 500:
                self._hopeless.clear()
            self._hopeless[now] = NoPath(reason, blockers)
            self._hopeless[now].explained = explained
            return self._hopeless[now]

        def search() -> list[Reach] | None:
            return reach_spot(self.solver, position, height, closing, good, exact)

        found = search()
        if found:
            self._ways_down[key] = found
            return found
        if not explain:
            raise fail(f"the {self.arm} arm has no clear way to {name}", explained=False)
        in_the_way = self._what_is_in_the_way(search, tip)
        if in_the_way is None:
            raise fail(f"the {self.arm} arm can't reach {name}")
        if in_the_way:
            raise fail(
                f"the {self.arm} arm can't get to {name} because of the {' and the '.join(in_the_way)}",
                in_the_way,
            )
        raise fail(f"the {self.arm} arm has no clear way to {name}")

    def _from_rest(self, way: list[Reach], travel: float) -> bool:
        """Can the arm get from its resting pose to the top of this way down?"""
        start = way[0].joints
        return any(
            self._hop_is_clear(HOME, start if climb is None else climb[-1])
            for climb in self._lifts(start, travel)
        )

    def _what_is_in_the_way(
        self, search: Callable[[], list[Reach] | None], tip: Tip | None
    ) -> list[str] | None:
        """The loose objects that spoil an otherwise good way down, or None if there is no way anyhow."""
        solver = self.solver
        obstacles = solver.loose & ~solver.held & ~solver.target
        if solver.ignored[obstacles].all():
            return None
        solver.ignored[obstacles] = True
        way = search()
        if way and tip:
            way = [*way, *self._tipping(way[-1], tip)]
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
        for lift in self._lifts(start, travel, leaving=True):
            top = start if lift is None else lift[-1]
            for stops in ([top, end], [top, HOME, end]):
                hops = [np.array(hop) for hop in pairwise(stops)]
                if all(self._hop_is_clear(*hop) for hop in hops):
                    legs = ([] if lift is None else [lift]) + hops
                    return [leg for leg in legs if np.abs(leg[-1] - leg[0]).max() > 1e-3]
        raise NoPath(f"the {self.arm} arm has no clear way to {name}")

    def _lifts(self, start: np.ndarray, travel: float, leaving: bool = False):
        """Ways to raise the hand before travelling, best first. None means travelling from where it is.

        Straight up if possible. A stretched or tightly folded arm can't always do that, so when it is leaving, it
        may also go up a little and then slant towards the resting position, or not go up first at all. The whole
        way is checked for bumps. Never when coming down to something: the hand could sweep it off its place.
        """
        position, rotation = self.solver.at(start)
        if position[2] >= travel - 0.005:
            yield None
            return
        here = Reach(start, 0.0, max(self.solver.room(start), JOINT_MARGIN))
        for height in (travel, position[2] + 0.12, position[2] + 0.06):
            path = self.solver.straight_line(here, position, (*position[:2], height), rotation)
            if path is not None:
                yield np.array([pose.joints for pose in path])
        if not leaving:
            return
        if path is None:
            path, height = [here], position[2]
        towards = self.solver.at(HOME)[0][:2] - position[:2]
        towards = towards / max(np.linalg.norm(towards), 1e-6)
        for far in (0.10, 0.20):
            end = (*(position[:2] + far * towards), max(travel, position[2] + 0.06))
            slant = self.solver.straight_line(path[-1], (*position[:2], height), end, rotation)
            if slant is not None:
                yield np.array([pose.joints for pose in [*path, *slant[1:]]])
        yield None

    def _hop_is_clear(self, a: np.ndarray, b: np.ndarray) -> bool:
        steps = int(np.ceil(np.abs(b - a).max() / CHECK_EVERY)) + 1
        # Every eighth point first, then the ones in between: a blocked way is found out sooner like that.
        order = [i for start in (0, 4, 2, 6, 1, 3, 5, 7) for i in range(start, steps, 8)]
        return all(
            self._clear(a + (b - a) * t, CLEARANCE) and self._level_enough()
            for t in np.linspace(0, 1, steps)[order]
        )

    def _level_enough(self) -> bool:
        """In the pose just checked, is the hand upright enough for what it carries not to slide out?"""
        solver = self.solver
        return solver.held_qpos is None or solver.data.site_xmat[solver.site][8] < -np.cos(MOST_TILT)

    def _clear(self, joints: np.ndarray, clearance: float) -> bool:
        self.solver.at(joints)
        return not self.solver.touching(clearance)
