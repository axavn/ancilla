"""Plans how an arm gets from where it is to a spot: rise straight up, find a way across, come straight down.

The way across is found with A*: the shortest way for the hand, with everything else on the table as an obstacle.

A path is a list of legs. Each leg is a list of joint poses, and the arm pauses between legs.
"""

import heapq
from collections.abc import Callable
from itertools import count, product

import mujoco
import numpy as np

from .objects import OBJECTS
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
MOST_TILT_LIGHT = np.radians(40)  # a pen or a fork, which weighs next to nothing, can't slide out so easily
CHECK_EVERY = np.radians(2)  # test for bumps at least this often along the way

RISE = 0.02  # going straight up is worked out in steps of this many metres
STEP = 0.08  # A* looks at places this far apart...
MOST_PLACES = 150  # ...and gives up after this many
MOST_SWING = np.radians(60)  # no joint may turn further than this between two of them
ROOM = ((-0.45, 0.60), (-0.75, 0.75), (0.10, 0.66))  # the hand stays inside this box: x, y and z ranges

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
        self.curious = (
            True  # False while only asking whether something can be done: then nobody hears the reason
        )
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
        from_here: bool = False,
    ) -> Legs:
        """Legs from the current joint angles to `height` above a surface, crossing at `travel` height.

        With a `tip`, a last leg tips over what the hand is holding. `from_here` is explained at `way_down`.
        """
        begin = joints if from_here else None
        way = self.way_down(position, name, height, travel, closing, exact, tip, begin=begin)
        last = np.array([pose.joints for pose in way])
        tipping = [np.array([pose.joints for pose in self._tipping(way[-1], tip)])] if tip else []
        climb = self._rise(last[0], travel, name)  # come down the whole way from there, not just the end
        whole = np.concatenate([climb[::-1], last[1:]])
        try:
            there = self._across(joints, whole[0], name, travel)
        except NoPath:
            if from_here:
                raise
            # From its resting pose there is a way, or `way_down` would have said so. So go by there.
            there = [*self.home(joints), *self._across(HOME, whole[0], name, travel)]
        return [*there, whole, *tipping]

    def home(self, joints: np.ndarray) -> Legs:
        return self._across(joints, HOME, "its resting pose")

    def up(self, joints: np.ndarray) -> Legs:
        """Straight up and out of the way."""
        return _moving([self._rise(joints, TRAVEL_HEIGHT, "a place above it")])

    def cross(self, joints: np.ndarray, end: np.ndarray, name: str) -> Legs:
        """Lift and travel to some other pose."""
        return self._across(joints, end, name)

    def onto(self, joints: np.ndarray, end: np.ndarray, name: str, travel: float = TRAVEL_HEIGHT) -> Legs:
        """Travel to above some pose, then straight down into exactly that one."""
        climb = self._rise(end, travel, name)
        return [*self._across(joints, climb[-1], name, travel), climb[::-1]]

    def lift_by(self, joints: np.ndarray, height: float) -> Legs:
        """A little straight up, or down."""
        position, rotation = self.solver.at(joints)
        here = Reach(joints, 0.0, max(self.solver.room(joints), JOINT_MARGIN))
        self.solver.ignored[:] = True
        path = self.solver.straight_line(here, position, position + (0, 0, height), rotation, steps=2)
        if path is None:
            raise NoPath(f"the {self.arm} arm can't move straight up from there")
        return [np.array([pose.joints for pose in path])]

    def pull_out(self, joints: np.ndarray, height: float) -> Legs:
        """Straight up out of a cup, brushing past the cup and what else is in it."""
        solver = self.solver
        solver.ignored |= solver.target
        position, rotation = solver.at(joints)
        here = Reach(joints, 0.0, max(solver.room(joints), JOINT_MARGIN))
        steps = int(np.ceil(height / 0.01))
        path = solver.straight_line(here, position, position + (0, 0, height), rotation, steps)
        if path is None:
            raise NoPath(f"the {self.arm} arm can't pull it straight up from there")
        return [np.array([pose.joints for pose in path])]

    def back_up(self, joints: np.ndarray) -> Legs:
        """Straight up, away from an object that the open fingers are still touching or around.

        Other loose things right beside the hand don't count either. Seen a few millimetres off, they can seem to be in the
        hand, and then no way out would look clear. What is beside a hand isn't above it, so rising is safe.
        """
        solver, before = self.solver, self.solver.ignored.copy()
        solver.at(joints)
        beside = [name for pair in solver.touching() for name in pair]
        solver.ignored |= solver.target | solver.loose & np.isin(solver.owner, beside)
        try:
            legs = self.up(joints)
        finally:
            solver.ignored[:] = before
        if not self._free(legs[-1][-1] if legs else joints):  # not high enough to get away from it
            raise self._blocked("a place above it", [joints])
        return legs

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
        begin: np.ndarray | None = None,
    ) -> list[Reach]:
        """The last stretch, straight down. Raises NoPath with the reason if there isn't one.

        Only ways that the arm can also get to, crossing at `travel` height, count. It is taken to come from its resting
        pose, or from `begin`. Something long that hangs from the hand needs that: the arm rests right above the rack,
        where there is no room for a tall book, though it never has to go there with one.
        Finding out what is in the way takes as long as the search itself. Leave out `explain` if nobody will ask.
        """
        explain = explain and self.curious
        spot = tuple(round(float(v), 5) for v in position)
        come_from = None if begin is None else tuple(round(float(v), 3) for v in begin)
        key = (*spot, round(height, 5), round(travel, 5), closing, exact, tip, come_from)

        def good(way: list[Reach]) -> bool:
            return self._gets_to(way, travel, begin) and (tip is None or bool(self._tipping(way[-1], tip)))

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

    def _gets_to(self, way: list[Reach], travel: float, begin: np.ndarray | None) -> bool:
        """Can the arm get to the top of this way down, from its resting pose or from `begin`?"""
        try:
            top = self._rise(way[0].joints, travel, "")[-1]
            start = self._rise(HOME, 0.0, "") if begin is None else self._rise(begin, travel, "")
            return self._around(start[-1], top) is not None
        except NoPath:
            return False

    def _what_is_in_the_way(
        self, search: Callable[[], list[Reach] | None], tip: Tip | None
    ) -> list[str] | None:
        """The loose objects that spoil an otherwise good way down, or None if there is no way anyhow."""
        solver = self.solver
        obstacles = solver.loose & ~solver.held & ~solver.target
        if solver.ignored[obstacles].all():
            return None
        already = solver.ignored.copy()
        solver.ignored[obstacles] = True
        way = search()
        if way and tip:
            way = [*way, *self._tipping(way[-1], tip)]
        solver.ignored[:] = already
        if way is None:
            return None
        hit = set()
        for pose in way:
            solver.at(pose.joints)
            hit.update(name for pair in solver.touching() for name in pair)
        names = {str(name) for name in solver.owner[obstacles]}
        if found := solver.without_contents(hit & names):
            return found
        # Nothing is at the spot itself, so it is on the way there. Which one, if it alone were gone, would open it?
        for name in sorted(names):
            one = obstacles & (solver.owner == name)
            before = solver.ignored[one].copy()
            solver.ignored[one] = True
            way = search()
            solver.ignored[one] = before
            if way:
                found.append(name)
        return found

    def _across(self, start: np.ndarray, end: np.ndarray, name: str, travel: float = TRAVEL_HEIGHT) -> Legs:
        """Rise, then take the shortest way there."""
        rise = self._rise(start, travel, name)
        way = self._around(rise[-1], end)
        if (
            way is None
        ):  # rising can fold an arm into a corner that it gets out of more easily from lower down
            low = next((k for k, pose in enumerate(rise[:-1]) if self._free(pose)), None)
            if low is not None and (way := self._around(rise[low], end)) is not None:
                rise = rise[: low + 1]
        if way is None:
            straight = [rise[-1] + (end - rise[-1]) * t for t in np.linspace(0, 1, 20)]
            raise self._blocked(name, straight)
        return _moving([rise, *way])

    def _blocked(self, name: str, poses: list[np.ndarray]) -> NoPath:
        """Says which loose things are close to the arm, or to what it carries, in these poses."""
        solver, near = self.solver, set()
        loose = set(solver.owner[solver.loose & ~solver.held & ~solver.target])
        for joints in poses:
            solver.at(joints)
            near.update(str(thing) for pair in solver.touching(CLEARANCE) for thing in pair if thing in loose)
        near = solver.without_contents(near)
        why = f" because of the {' and the '.join(near)}" if near else ""
        return NoPath(f"the {self.arm} arm has no clear way to {name}{why}", near)

    def _rise(self, start: np.ndarray, height: float, name: str) -> np.ndarray:
        """Straight up to this height, and on until nothing is close any more.

        A stretched or tightly folded arm can't always get that high. Then as high as it can, if nothing is close there.
        """
        position, rotation = self.solver.at(start)
        poses = [Reach(start, 0.0, max(self.solver.room(start), JOINT_MARGIN))]
        while True:
            if position[2] >= height - 0.005 and self._free(poses[-1].joints):
                break
            above = position + (0, 0, RISE)
            # In steps of 1 cm: a stretched arm has to turn its joints a lot for each of them, and further looks like a flip.
            step = self.solver.straight_line(poses[-1], position, above, rotation, steps=2)
            if step is None or above[2] > ROOM[2][1]:
                while poses and not self._free(poses[-1].joints):
                    poses.pop()
                break
            poses += step[1:]
            position = above
        if not poses:
            raise self._blocked(name, [start])
        return np.array([pose.joints for pose in poses])

    def _around(self, start: np.ndarray, end: np.ndarray) -> Legs | None:
        """The shortest way for the hand from one pose to another. What is clear one way is clear the other way too.

        From a corner the search may find no way out, where it does find one in: it can only try so many places.
        """
        way = self._search(start, end)
        if way is None and (back := self._search(end, start)) is not None:
            way = [leg[::-1] for leg in back[::-1]]
        return way

    def _search(self, start: np.ndarray, end: np.ndarray) -> Legs | None:
        """The shortest way for the hand from one pose to another, round everything that is in between.

        This is A*, as drones use it. A drone is a point, but an arm has seven joints, and trying out every combination
        of those would take forever. So it searches the places where the hand can be, on a grid in 3D. At each one it
        works out the joints, and checks that neither the arm nor what it carries touches anything on the way there.
        """
        if self._hop_is_clear(start, end):
            return [np.array([start, end])]
        solver = self.solver
        (begin, turned), (goal, wanted) = solver.at(start), solver.at(end)
        turning = _turning(turned, wanted)
        whole = max(float(np.linalg.norm(goal - begin)), 1e-6)
        steps = [step for step in product((-1, 0, 1), repeat=3) if any(step)]
        poses, came_from, order, looked = {}, {}, count(), 0
        # Waiting: how long the whole way would be at least, how long it is up to here, the place, and the one before.
        waiting = [(whole, next(order), 0.0, (0, 0, 0), None)]
        while waiting and looked < MOST_PLACES:
            _, _, so_far, here, before = heapq.heappop(waiting)
            if here in poses:
                continue
            place = begin + STEP * np.array(here)
            if before is None:
                poses[here] = start
            else:
                looked += 1
                hand = turning(1 - np.linalg.norm(goal - place) / whole)
                pose = solver.solve(poses[before], place, hand)
                if pose is None or pose.margin < JOINT_MARGIN:
                    continue
                if np.abs(pose.joints - poses[before]).max() > MOST_SWING or not self._free(pose.joints):
                    continue
                if not self._hop_is_clear(poses[before], pose.joints):
                    continue
                poses[here], came_from[here] = pose.joints, before
                if self._hop_is_clear(pose.joints, end):
                    way = [end, pose.joints]
                    while here in came_from:
                        here = came_from[here]
                        way.append(poses[here])
                    return self._straightened(way[::-1])
            for step in steps:
                there = tuple(a + b for a, b in zip(here, step, strict=True))
                place = begin + STEP * np.array(there)
                if there in poses or any(not lo <= v <= hi for v, (lo, hi) in zip(place, ROOM, strict=True)):
                    continue
                far = so_far + STEP * float(np.linalg.norm(step))
                least = far + float(np.linalg.norm(goal - place))
                heapq.heappush(waiting, (least, next(order), far, there, here))
        return None

    def _straightened(self, way: list[np.ndarray]) -> Legs:
        """Leave out every stop that isn't needed to get past something."""
        legs, at = [], 0
        while at < len(way) - 1:
            to = next(
                k for k in range(len(way) - 1, at, -1) if k == at + 1 or self._hop_is_clear(way[at], way[k])
            )
            legs.append(np.array([way[at], way[to]]))
            at = to
        return legs

    def _hop_is_clear(self, a: np.ndarray, b: np.ndarray) -> bool:
        steps = int(np.ceil(np.abs(b - a).max() / CHECK_EVERY)) + 1
        # Every eighth point first, then the ones in between: a blocked way is found out sooner like that.
        order = [i for start in (0, 4, 2, 6, 1, 3, 5, 7) for i in range(start, steps, 8)]
        return all(self._free(a + (b - a) * t) for t in np.linspace(0, 1, steps)[order])

    def _free(self, joints: np.ndarray) -> bool:
        """Is nothing close to the arm like this, and would it hold on to what it carries?"""
        return self._clear(joints, CLEARANCE) and self._level_enough()

    def _level_enough(self) -> bool:
        """In the pose just checked, is the hand upright enough for what it carries not to slide out?"""
        solver = self.solver
        if solver.held_qpos is None:
            return True
        most = MOST_TILT_LIGHT if OBJECTS[solver.holds[0]].kept_in else MOST_TILT
        return bool(solver.data.site_xmat[solver.site][8] < -np.cos(most))

    def _clear(self, joints: np.ndarray, clearance: float) -> bool:
        self.solver.at(joints)
        return not self.solver.touching(clearance)


def _moving(legs: Legs) -> Legs:
    """Without the legs that go nowhere."""
    return [leg for leg in legs if np.abs(leg[-1] - leg[0]).max() > 1e-3]


def _turning(begin: np.ndarray, end: np.ndarray) -> Callable[[float], np.ndarray]:
    """The rotation of a hand that has done this part, 0 to 1, of the turn from one to the other."""
    quat, twist = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(quat, (end @ begin.T).ravel())
    mujoco.mju_quat2Vel(twist, quat, 1.0)
    angle = float(np.linalg.norm(twist))
    axis = twist / angle if angle > 1e-9 else np.array([0.0, 0.0, 1.0])

    def at(part: float) -> np.ndarray:
        turn, matrix = np.zeros(4), np.zeros(9)
        mujoco.mju_axisAngle2Quat(turn, axis, angle * float(np.clip(part, 0, 1)))
        mujoco.mju_quat2Mat(matrix, turn)
        return matrix.reshape(3, 3) @ begin

    return at
