"""Measuring how long something is with the tape measure.

One hand holds the case, and the other pulls out the hook. Both are brought up beside the thing with the hook past its far
end, and then they close in: the hook catches on one end and the case comes up against the other. The answer is read off
the tape. The size that the simulator knows is only used to work out where the hands have to go, never as the answer.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import pairwise, product

import numpy as np

from . import layout as L
from .arms import Result
from .both_hands import TwoHands
from .grips import _surface, solid_size
from .objects import OBJECTS, TAPE, TAPE_CASE, TAPE_LONGEST, TAPE_SHUT, TAPE_TAB
from .paths import NoPath
from .reach import JOINT_MARGIN, hand_down, turn_about
from .scene import HOME

TOOL = "tape_measure"
UP = np.array([0.0, 0.0, 1.0])
SIDEWAYS, LENGTHWAYS = "side to side", "front to back"  # the directions, as the agent knows them
LEANS = (15.0, 30.0, 45.0, 55.0)  # degrees. The hands lean away from each other, or the palms would touch
ABOVE = 0.28
BEHIND = 0.045  # the case waits this far before the near end...
BESIDE = 0.045  # ...and this far to the side, where closed fingers go past it
PAST = 0.030  # the hook goes this far past the far end
OVERLAP = (
    0.006  # the side of the thing goes this far from the middle of the case, on the side away from the tape
)
DEEPER = (
    0.0,
    0.009,
)  # things are seen up to 1 cm off, so if the hook slides past, try again this much further in
MISSED = 0.02  # if the hook comes this much further in than where the end was seen, it has slid past
CASE_AT, TAB_AT = 0.044, (TAPE_TAB[2] + TAPE_TAB[3]) / 2 + 0.002  # how high to take hold of them
OFF_TABLE = 0.002  # carried this high, so that nothing drags
CLOSER = 0.002
MOST_CLOSER = 60  # steps
ASKEW = 30.0  # degrees that a side may be from straight
FLAT = 0.0015  # an end is straight if it varies less than this
MOST_STEP = np.radians(25)

OnTick = Callable[[], None] | None


@dataclass(frozen=True)
class Line:
    """Along which line, and with which hand on the case."""

    along: np.ndarray  # from the case to the hook
    near: np.ndarray  # where the near end of the thing meets the side that the tape runs along, on the table
    length: float  # roughly
    case_arm: str

    @property
    def aside(self) -> np.ndarray:
        """From the tape towards the thing. That is the case's own y axis."""
        return np.cross(UP, self.along)

    def case(self, before: float, beside: float) -> np.ndarray:
        """Where the middle of the case goes, this far before the near end and to the side of where it should be."""
        return (self.near - self.along * (before + TAPE_CASE[0] / 2) - self.aside * (OVERLAP + beside)) * (
            1,
            1,
            0,
        )


class Measuring(TwoHands):
    def __init__(self, mover):
        super().__init__(mover.arms)
        self.mover, self.eyes, self.thing = mover, mover.eyes, TOOL
        self._reading: float | None = None
        self._in_the_way: set[str] = set()  # loose things that a hand would have hit

    def measure(self, thing: str, direction: str, on_tick: OnTick = None) -> Result:
        """How long is it in this direction? The answer is in the reason."""
        if thing not in self.eyes.object_names or thing == TOOL:
            return Result(False, f"there is no {thing} on the table that can be measured")
        if TOOL not in self.eyes.object_names:
            return Result(False, "there is no tape measure on the table")
        for arm in L.ARMS:
            if problem := self.mover.needs_free(arm, "measuring"):
                return problem
        if abs(self.eyes.bottom(thing)) > 0.01 or not 0 < self.eyes.middle(thing)[2] < 0.15:
            return Result(False, f"the {thing} has to be on the table to be measured")
        try:
            lines = list(self._lines(thing, direction))
        except NoPath as no_way:
            return Result(False, str(no_way))
        problem, self._in_the_way = None, set()
        for line in lines:
            try:
                self._plan(line)
            except NoPath:
                continue
            brought = self._bring(line, on_tick)
            if self.arms.stopped:
                return brought
            if brought.ok:
                try:
                    return self._do(thing, direction, line, on_tick)
                except NoPath as no_way:
                    brought = Result(False, str(no_way))
            problem = problem or Result(
                False, f"the tape measure can't be used beside the {thing}: {brought.reason}"
            )
        if problem:
            return problem
        if self._in_the_way:
            return Result(
                False,
                f"the hands have no room to measure the {thing} because of the {' and the '.join(sorted(self._in_the_way))}",
            )
        return Result(
            False,
            f"both arms have to reach the {thing} to measure it, and here they can't. In the middle, on table_centre, they can",
        )

    # --- planning -------------------------------------------------------------------------------

    def _lines(self, thing: str, direction: str) -> Iterator[Line]:
        """Lines to measure along, best first. Raises NoPath if it has no straight ends in this direction."""
        wanted = np.array([0.0, 1.0, 0.0]) if direction == SIDEWAYS else np.array([-1.0, 0.0, 0.0])
        rotation, size, middle = self.eyes.rotation(thing), solid_size(thing), self.eyes.middle(thing)
        axes = [rotation[:, k] * np.sign(rotation[:, k] @ wanted or 1.0) for k in range(3)]
        best = max(range(3), key=lambda k: axes[k] @ wanted)
        if axes[best] @ wanted < np.cos(np.radians(ASKEW)):
            raise NoPath(
                f"the {thing} lies too crooked to be measured from {direction}. On table_centre it would lie straight"
            )
        along = axes[best] * (1, 1, 0)
        along, length = along / np.linalg.norm(along), size[best]
        if length > TAPE_LONGEST - PAST - 0.005:
            raise NoPath(f"the {thing} is longer than the tape")
        across = next(size[k] for k in range(3) if k != best and abs(axes[k][2]) < 0.5)
        found = []
        ways = (
            [(along, "left"), (-along, "right")]
            if direction == SIDEWAYS
            else [(along, "right"), (-along, "left"), (along, "left"), (-along, "right")]
        )
        for way, arm in ways:
            aside = np.cross(UP, way)
            near = (middle - way * length / 2 - aside * across / 2) * (1, 1, 0)
            if self._straight(thing, way, aside, near, length):
                found.append(Line(way, near, length, arm))
        if not found:
            raise NoPath(f"the {thing} has no straight ends from {direction}, and the hook needs those")
        yield from found

    def _straight(self, thing: str, along, aside, near, length: float) -> bool:
        """Are both ends flat where the hook and the case will touch them?"""
        rotation, origin = self.eyes.rotation(thing), self.eyes.object_pose(thing)[0]
        starts = [
            near + along * length / 2 + aside * a + UP * z - origin
            for a in (0.003, 0.007, 0.011)
            for z in (0.0045, 0.0055)
        ]
        starts, along = np.array(starts) @ rotation, along @ rotation
        ends = _surface(thing, along, starts), _surface(thing, -along, starts)
        return all(not np.isnan(end).any() and np.ptp(end) < FLAT for end in ends)

    def _bring(self, line: Line, on_tick: OnTick) -> Result:
        """Put the tape measure down beside the thing, pointing along it."""
        x, y, _ = line.case(BEHIND, BESIDE)
        turn = float(np.degrees(np.arctan2(line.along[1], line.along[0])))
        L.PLACES[L.MEASURING] = L.Spot(L.MEASURING, (float(x), float(y), 0.0), L.ARMS, "beside it", turn=turn)
        near = sorted(L.ARMS, key=lambda arm: abs(L.ARM_BASE[arm][1] - self.eyes.middle(TOOL)[1]))
        return self.mover._carry(near, TOOL, L.MEASURING, on_tick)

    def _hand(self, line: Line, holds_case: bool, lean: float) -> np.ndarray:
        """How a hand is turned: its fingers on either side of the case or the tab, leaning away from the other hand."""
        outwards = -line.along if holds_case else line.along
        aside = line.aside
        return turn_about(np.cross(outwards, UP), -np.radians(lean)) @ hand_down(
            float(np.arctan2(aside[1], aside[0]))
        )

    def _stages(self, line: Line, origin: np.ndarray | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
        """Where the case and the hook go, one after another: as they stand now, pulled out, beside the thing, closed in."""
        origin = line.case(BEHIND, BESIDE) if origin is None else origin * (1, 1, 0)
        out, lift = line.length + BEHIND + PAST, UP * OFF_TABLE
        beside = line.case(BEHIND, 0.0)
        case = [origin, origin + lift, origin + lift, beside + lift, line.case(0.0, 0.0) + lift]
        pulled = [0.0, 0.0, out, out, line.length]
        front = TAPE_CASE[0] / 2 + TAPE_SHUT
        return [(at, at + line.along * (front + far)) for at, far in zip(case, pulled, strict=True)]

    def _plan(self, line: Line) -> tuple[tuple[float, float], dict[str, np.ndarray], dict[str, np.ndarray]]:
        """How the hands lean, and for each the way in from above. Raises NoPath if they can't do all of it."""
        stages = self._stages(line)
        middle = line.case(BEHIND, BESIDE)[:2]
        if (np.abs(middle) > np.array(L.TABLE_SIZE[:2]) / 2 - TAPE_CASE[0] / 2 - 0.02).any():
            raise NoPath("the tape measure would stand over the edge of the table")
        arms = (line.case_arm, next(arm for arm in L.ARMS if arm != line.case_arm))
        ahead, aside = line.along, line.aside
        with self.eyes.imagine(TOOL, line.case(BEHIND, BESIDE), np.column_stack([ahead, aside, UP])):
            for arm in arms:
                solver = self._solvers[arm]
                solver.see(self.eyes.data, target=TOOL)
                solver.data.qpos[solver.other_arm[0]] = (
                    HOME  # both go home first; _arms_meet() checks the rest
                )
        found: dict = {}
        for leans in sorted(product(LEANS, LEANS), key=sum):
            for k, (arm, lean) in enumerate(zip(arms, leans, strict=True)):
                if (arm, lean) not in found:
                    found[arm, lean] = self._one(arm, line, k == 0, lean, stages)
            ways = {arm: found[arm, lean] for arm, lean in zip(arms, leans, strict=True)}
            if all(ways.values()) and not any(
                self._arms_meet({arm: way[k] for arm, way in ways.items()}) for k in (0, 1)
            ):
                return (
                    leans,
                    {arm: way[0] for arm, way in ways.items()},
                    {arm: way[1] for arm, way in ways.items()},
                )
        raise NoPath("the two arms can't both get there")

    def _one(
        self, arm: str, line: Line, holds_case: bool, lean: float, stages
    ) -> tuple[np.ndarray, np.ndarray] | None:
        solver, rotation = self._solvers[arm], self._hand(line, holds_case, lean)
        grip = UP * CASE_AT if holds_case else line.along * (0.0016 + TAPE_TAB[0] / 2 + 0.003) + UP * TAB_AT
        places = [stage[0 if holds_case else 1] + grip for stage in stages]
        for start in sorted(solver.solutions(places[0], rotation), key=lambda pose: -pose.margin)[:4]:
            turned = solver.at(start.joints)[1]
            lift = solver.straight_line(start, places[0], (*places[0][:2], ABOVE), turned, steps=18)
            if lift is None:
                continue
            shut = (TAPE_CASE[1] if holds_case else TAPE_TAB[1]) / 2
            path = self._through(arm, start.joints, places, turned, shut)
            if path is not None:
                return np.array([pose.joints for pose in lift[::-1]]), path
        return None

    def _through(
        self, arm: str, joints: np.ndarray, places: list[np.ndarray], rotation: np.ndarray, shut: float
    ) -> np.ndarray | None:
        """The hand along a line through these places, 2 cm at a time, or None if it can't or something is in the way."""
        solver, path = self._solvers[arm], [joints]
        before = solver.ignored.copy()
        solver.ignored |= solver.owner == TOOL  # it goes along
        opened = solver.data.qpos[solver.fingers].copy()
        solver.data.qpos[solver.fingers] = shut  # around the case or the tab by then
        try:
            for a, b in pairwise(places):
                steps = 6
                for part in np.linspace(0, 1, steps + 1)[1:]:
                    pose = solver.solve(path[-1], a + (b - a) * part, rotation)
                    if (
                        pose is None
                        or pose.margin < JOINT_MARGIN
                        or np.abs(pose.joints - path[-1]).max() > MOST_STEP
                    ):
                        return None
                    if hits := {name for pair in solver.touching() for name in pair if "/" not in name}:
                        self._in_the_way |= {name for name in hits if name in OBJECTS}
                        return None
                    path.append(pose.joints)
            return np.array(path)
        finally:
            solver.ignored = before
            solver.data.qpos[solver.fingers] = opened

    # --- doing ----------------------------------------------------------------------------------

    def _do(self, thing: str, direction: str, line: Line, on_tick: OnTick) -> Result:
        if problem := self.mover.both_ready(on_tick):
            return problem
        self.eyes.look(TOOL)
        _, ways, _ = self._plan(line)
        self._beside, self._reading = True, None
        self.arms.reached_for += 1
        for arm, way in ways.items():
            there = self.arms.follow(
                arm,
                "above the tape measure",
                lambda planner, q, to=way[0]: planner.cross(q, to, "the tape measure"),
                on_tick,
            )
            if not there.ok:
                return self._give_up(there.reason, on_tick)
        problem = self._go(ways, "the tape measure", on_tick) or self._use(thing, line, on_tick)
        if (
            self.arms.stopped
        ):  # both hands stay where they are; step_away() is called before anything else begins
            return problem or Result(False, "stopped while measuring")
        self.step_away(on_tick)
        self.mover._wait_until_still(TOOL, on_tick)
        self.eyes.look(thing)
        if problem or self._reading is None:
            return problem or Result(False, f"the hook didn't catch on the {thing}")
        return Result(True, f"the {thing} is {self._reading * 100:.1f} cm from {direction}", self._reading)

    def _use(self, thing: str, line: Line, on_tick: OnTick) -> Result | None:
        """With both hands around the tape measure: pull it out, bring it up to the thing, close in, and read it."""
        case_arm = line.case_arm
        tab_arm = next(arm for arm in L.ARMS if arm != case_arm)
        for arm in (case_arm, tab_arm):
            shut = self.arms.grip(arm, shut=True, on_tick=on_tick)
            if not shut.ok:
                return shut
            if TOOL not in self.arms.pinching(arm):
                return Result(False, f"the {arm} hand closed but didn't catch the tape measure")
        self.eyes.felt(TOOL, line.aside)
        stages = self._stages(line, self.eyes.object_pose(TOOL)[0])
        askew = float(np.arctan2(line.along[1], line.along[0])) - self.eyes.object_turn(TOOL)
        straight = turn_about(UP, float(np.arctan2(np.sin(askew), np.cos(askew))))
        start, rotations = {}, {}
        for arm in (case_arm, tab_arm):
            start[arm], rotations[arm] = self._solvers[arm].at(self.arms.arms[arm].hold)
        origin = stages[0][0]

        def go(case: np.ndarray, out: float, turn: np.ndarray, goal: str, steps: int = 8) -> Result | None:
            """The middle of the case to this place, with the hook this much further out than at the start."""
            paths = {}
            for arm in (case_arm, tab_arm):
                solver, hold = self._solvers[arm], self.arms.arms[arm].hold
                solver.see(self.eyes.data, target=TOOL)
                at, now = solver.at(hold)
                target = case + turn @ (start[arm] - origin) + line.along * (out if arm == tab_arm else 0.0)
                path = [hold]
                for part in np.linspace(0, 1, steps + 1)[1:]:
                    pose = solver.solve(
                        path[-1], at + (target - at) * part, turn @ rotations[arm] if part > 0.5 else now
                    )
                    if pose is None or np.abs(pose.joints - path[-1]).max() > MOST_STEP:
                        return Result(False, f"the {arm} arm can't move the tape measure along the {thing}")
                    path.append(pose.joints)
                paths[arm] = np.array(path)
            return self._go(paths, goal, on_tick)

        lift, out, turn = UP * OFF_TABLE, line.length + BEHIND + PAST, straight
        for case, far in ((origin + lift, 0.0), (origin + lift, out)):
            if problem := go(case, far, turn, f"the {thing}"):
                return problem
        for deeper in DEEPER:
            before, out = BEHIND, line.length + BEHIND + PAST
            if problem := go(line.case(before, -deeper) + lift, out, turn, f"the {thing}"):
                return problem
            for _ in range(MOST_CLOSER):
                caught, against = self.arms.presses_on(TAPE, thing), self.arms.presses_on(TOOL, thing)
                if caught and against:
                    self._reading = self.eyes.tape_reading
                    break
                before -= 0.0 if against else CLOSER
                out -= (0.0 if caught else CLOSER) + (0.0 if against else CLOSER)
                if out - max(before, 0.0) < line.length - MISSED or before < -MISSED:
                    break
                if problem := go(
                    line.case(before, -deeper) + lift, out, turn, f"the ends of the {thing}", steps=1
                ):
                    return problem
            clear = line.length + BEHIND + PAST
            for beside, far in ((-deeper, clear), (BESIDE, clear)):
                if problem := go(line.case(BEHIND, beside) + lift, far, turn, "clear of it"):
                    return problem
            if self._reading is not None:
                break
        return go(line.case(BEHIND, BESIDE), 0.004, turn, "where it stood")

    def step_away(self, on_tick: OnTick) -> Result | None:
        """Let go of the case and the tab, and send both hands home. The spring pulls the tape in."""
        if self._beside:
            for arm in L.ARMS:
                opened = self.arms.grip(arm, shut=False, on_tick=on_tick)
                if not opened.ok:
                    return opened
        return super().step_away(on_tick)
