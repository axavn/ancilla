"""Standing up a book that lies flat, right where it lies, with both arms.

Fingers can't get under it, and it is too wide to hold from above. So each hand makes a fist and comes down on one side of
the book, near the top of the page. The fists press towards each other, just hard enough, and go up along a quarter
circle. The bottom of the page stays on the table and carries half the weight, and the book turns between the fists like a
hatch on its hinges, until it stands upright, as books do on a bookshelf. From then on one hand can take it from above.

It is planned as a whole before anything moves. Mover checks afterwards that the book really stands.
"""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import product

import mujoco
import numpy as np

from . import layout as L
from .arms import Arms, Result
from .both_hands import SIDE, OnTick, TwoHands
from .grips import solid_size
from .paths import NoPath
from .reach import JOINT_MARGIN, THIN, hand_down, turn_about
from .scene import FINGERS_OPEN

INN = 0.022  # how far from the top of the page the fists press. The palm is 3.6 cm above them, and the corner has to pass below it
TOUCHES = 0.0105  # the middle of a fist is this far from the side of the book when it touches
BESIDE = (0.045, 0.03)  # the fists come down this far from the sides, if there is room
CLOSER = 0.002
ABOVE = 0.30
PRESSES = (
    2.0  # times the weight of the book, from each side. With a quarter of that it would only just stay up
)
STEPS = 18  # of 5 degrees
SINK = 0.005  # the fists aim this much too low, or a light book comes off the table and no longer turns
LOOK_AT = (6, 12)  # after these, the hands look how far the book has really turned
MOST_STEP = np.radians(
    15
)  # for the arms per step; more would be a flip, or so fast that one hand trails the other
FOLLOWS = 0.5  # a book that has turned less than this part of what the fists have gone isn't coming with them
SEARCH = 0.02  # a fist that is this far past where the book should end has missed it
# An arm can't reach as far with its hand pointing straight down. Leaning, its fingers point away from its own base.
LEANS = (15.0, 30.0, 50.0, 65.0)
NEAR = 0.11  # half as wide as a hand, which is what decides whether something is in the way
# The hands let go of a standing book by moving this far to the side. Planned with the most, so that there is some to spare.
ASIDE = (0.04, 0.03, 0.02, 0.012)
SPARE = 0.008  # the hand ends up a few mm from where it was planned to be
UPRIGHT = np.radians(1.5)  # leaning less than this, a book stands by itself
STANDS = np.radians(3.5)  # and with more than this it may fall over
FURTHER = np.radians(103)  # the arms must be able to go on to here, in case the fists slide along the book
MOST_CORRECTIONS = 4
FIST = 0.025  # half as wide as a closed fist
FROM_EDGE = 0.02  # an upright book stays this far from the front of the table
OFF_CENTRE = 0.005  # a fist this far above the middle of the side still holds. At 6 mm the notebook slipped
LOWEST = 0.003  # the corner of a leaning fist stays this far above the table


@dataclass(frozen=True)
class Tilt:
    """How a book is stood up: which way its parts point, and how the hands lean."""

    middle: np.ndarray
    lifted: np.ndarray  # level directions: from the middle to the top of the page, which goes up...
    left: np.ndarray  # ...and to the side where the left hand is
    size: tuple[float, float, float]  # from side to side, thickness, and from bottom to top
    leans: tuple[float, float] = (0.0, 0.0)  # degrees, for the left and the right hand

    @property
    def foot(self) -> np.ndarray:
        """The middle of the edge it turns about."""
        return self.middle * (1, 1, 0) - self.lifted * self.size[2] / 2

    def side(self, arm: str) -> np.ndarray:
        """From the middle of the book towards this hand."""
        return self.left if arm == "left" else -self.left

    def hand(self, arm: str) -> np.ndarray:
        """How this hand is turned, all the way: the narrow side of the fist against the book."""
        lean = np.radians(self.leans[arm == "right"])
        return turn_about(np.cross(self.side(arm), UP), -lean) @ hand_down(
            float(np.arctan2(self.lifted[1], self.lifted[0]))
        )

    def fist(self, arm: str, angle: float, gap: float) -> np.ndarray:
        """Where a fist is once the book has been turned this far, `gap` away from its side."""
        across, thick, tall = self.size
        half = max(thick / 2, self.lowest(arm))
        far, c, s = tall - INN, np.cos(angle), np.sin(angle)
        beside = self.foot + self.side(arm) * (across / 2 + gap)
        return beside + self.lifted * (far * c - half * s) + UP * (far * s + half * c)

    def lowest(self, arm: str) -> float:
        """How high the middle of a fist must stay above the table. The more it leans, the higher."""
        lean = np.radians(self.leans[arm == "right"])
        return float(0.0044 * np.cos(lean) + TOUCHES * np.sin(lean) + LOWEST)

    @property
    def slips(self) -> bool:
        """Would a leaning fist only touch the very edge of something thin like this? Then it slides off on the way up."""
        return max(self.lowest(arm) for arm in SIDE) > self.size[1] / 2 + OFF_CENTRE

    def turned(self, angle: float) -> np.ndarray:
        """The rotation that has been given to the book by then."""
        return turn_about(np.cross(self.lifted, UP), angle)


UP = np.array([0.0, 0.0, 1.0])


class TiltUp(TwoHands):
    """Stands books up. The part that both hands do together works as with the laptop."""

    def __init__(self, arms: Arms):
        super().__init__(arms)
        self._tilt: Tilt | None = None
        self._up: dict[str, np.ndarray] = {}

    def tilt_for(self, thing: str) -> Tilt:
        """Where the book lies, as the eyes see it."""
        eyes, (length, thick, width) = self.arms.eyes, solid_size(thing)
        rotation, middle = eyes.rotation(thing), eyes.middle(thing)
        top, side = -rotation[:, 0] * (1, 1, 0), rotation[:, 2] * (1, 1, 0)
        side = side if side[1] < 0 else -side  # the left arm stands at the left
        return Tilt(middle, top / np.linalg.norm(top), side / np.linalg.norm(side), (width, thick, length))

    def plan(self, thing: str) -> tuple[Tilt, dict[str, np.ndarray], dict[str, np.ndarray], float]:
        """How the hands lean, poses from high up to beside the book for each, and how far beside it. Raises NoPath."""
        self.thing, tilt = thing, self.tilt_for(thing)
        for solver in self._solvers.values():
            solver.see(self.arms.eyes.data, target=thing)
            solver.data.qpos[solver.fingers] = (
                THIN / 2
            )  # shut completely, they would seem to bump into each other
        try:
            if hits := sorted(self._sweeps(tilt)):
                raise NoPath(f"it can't be stood up there{_because(hits)}", hits)
            for beside in BESIDE:
                if found := self._both(tilt, beside):
                    self._check_way_out(found[0], found[2])
                    return *found, beside
            near = sorted(self._near_sides(tilt))
            for solver in (
                self._solvers.values() if near else ()
            ):  # would it work if the loose things weren't there?
                solver.ignored |= solver.loose & ~solver.target
            if near and self._both(tilt, BESIDE[-1]):
                raise NoPath(f"the hands have no room beside it{_because(near)}", near)
            raise NoPath("the two arms can't both reach it there")
        finally:
            for solver in self._solvers.values():
                solver.data.qpos[solver.fingers] = FINGERS_OPEN

    def _pose(self, tilt: Tilt, angle: float) -> tuple[np.ndarray, np.ndarray]:
        """Where the book's origin is by then, and how it is turned."""
        eyes, turn = self.arms.eyes, tilt.turned(angle)
        return tilt.foot + turn @ (eyes.object_pose(self.thing)[0] - tilt.foot), turn @ eyes.rotation(
            self.thing
        )

    def standing(self, thing: str) -> tuple[np.ndarray, np.ndarray]:
        """Where it would stand afterwards: its origin and its rotation."""
        self.thing = thing
        return self._pose(self.tilt_for(thing), np.pi / 2)

    def room_in_front(self, thing: str) -> float:
        """How much closer to the user it could still be stood up. Below zero, it would stand over the edge of the table."""
        tilt = self.tilt_for(thing)
        corners = [tilt.foot + side * tilt.left * tilt.size[0] / 2 for side in (-1, 1)]
        front = max(max(corner[0], (corner - tilt.lifted * tilt.size[1])[0]) for corner in corners)
        return L.TABLE_SIZE[0] / 2 - FROM_EDGE - float(front)

    def in_the_way(self, thing: str, moved: np.ndarray) -> set[str]:
        """What has to go before it could be stood up from this far from where it lies. Quick, so it doesn't notice everything."""
        self.thing, solver, tilt = thing, self._solvers["left"], self.tilt_for(thing)
        origin, rotation = self.arms.eyes.object_pose(thing)[0], self.arms.eyes.rotation(thing)
        tilt = replace(tilt, middle=tilt.middle + moved)
        hits = set(solver.bumps_if_at(thing, origin + moved + (0, 0, 0.001), rotation))
        for angle in np.radians((30, 60, 90)):
            at = tilt.foot + tilt.turned(angle) @ (origin + moved - tilt.foot)
            hits.update(solver.bumps_if_at(thing, at + (0, 0, 0.002), tilt.turned(angle) @ rotation))
        for arm in self._solvers:
            fist = tilt.fist(arm, 0.0, BESIDE[-1])
            names = {str(name) for name in solver.owner[solver.loose]} - {thing}
            hits.update(name for name in names if solver.is_near(name, fist, FIST))
        return {
            name for name in hits if "/" not in name
        }  # a hand that holds the thing now will be gone by then

    def _sweeps(self, tilt: Tilt) -> set[str]:
        """What the book itself would hit while it turns."""
        solver, hits = self._solvers["left"], set()
        for angle in np.linspace(0, np.pi / 2, 7)[1:]:
            at, turned = self._pose(tilt, angle)
            hits.update(n for n in solver.bumps_if_at(self.thing, at + (0, 0, 0.002), turned) if "/" not in n)
        return hits

    def _both(
        self, tilt: Tilt, beside: float
    ) -> tuple[Tilt, dict[str, np.ndarray], dict[str, np.ndarray]] | None:
        """The straightest hands that can do it."""
        found: dict[tuple[str, float], tuple[np.ndarray, np.ndarray] | None] = {}
        for leans in sorted(product(LEANS, LEANS), key=lambda pair: (max(pair), sum(pair))):
            leaning = replace(tilt, leans=leans)
            if leaning.slips:
                continue
            for arm, lean in zip(self._solvers, leans, strict=True):
                if (arm, lean) not in found:
                    found[arm, lean] = next(self._one(arm, leaning, beside), None)
            ways = {arm: found[arm, lean] for arm, lean in zip(self._solvers, leans, strict=True)}
            if all(ways.values()) and not self._arms_meet({arm: way[1] for arm, way in ways.items()}):
                return leaning, *({arm: way[part] for arm, way in ways.items()} for part in (0, 1))
        return None

    def _check_way_out(self, tilt: Tilt, arcs: dict[str, np.ndarray]) -> None:
        """Can both hands get home once the book stands? Raises NoPath if one of them can't."""
        with self.arms.eyes.imagine(self.thing, *self._pose(tilt, np.pi / 2)):
            for arm, solver in self._solvers.items():
                solver.see(self.arms.eyes.data, target=self.thing)
                solver.data.qpos[solver.fingers] = THIN / 2
                for far in (ASIDE[0] + 2 * SPARE, ASIDE[0] - 2 * SPARE):  # so that a few mm won't matter
                    self._leave(arm, tilt, arcs[arm][-1], far)

    def _leave(self, arm: str, tilt: Tilt, joints: np.ndarray, far: float = ASIDE[0]) -> list[np.ndarray]:
        """The way home for a hand that has just stood the book up: aside first, and then up."""
        solver, planner = self._solvers[arm], self.arms.arms[arm].planner
        at, rotation = solver.at(joints)
        solver.ignored |= solver.target
        aside = solver.solve(joints, at + far * tilt.side(arm), rotation)
        if aside is None:
            raise NoPath(f"the {arm} hand couldn't get away from it afterwards")
        legs = [np.array([joints, aside.joints]), *planner.back_up(aside.joints)]
        return [*legs, *planner.home(legs[-1][-1])]

    def _one(self, arm: str, tilt: Tilt, beside: float) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        solver, at = self._solvers[arm], tilt.fist(arm, 0.0, beside)
        rotation = tilt.hand(arm)
        for start in sorted(solver.solutions(at, rotation), key=lambda pose: -pose.margin)[:4]:
            rotation = solver.at(start.joints)[1]
            lift = solver.straight_line(start, at, (*at[:2], ABOVE), rotation, steps=18)
            touch = solver.solve(start.joints, tilt.fist(arm, 0.0, TOUCHES), rotation)
            if lift is None or touch is None:
                continue
            path = self._arc(arm, tilt, touch.joints, TOUCHES)
            if path is None or not self._has_to_spare(arm, tilt, path):
                continue
            if not self._arc_bumps(arm, tilt, path):
                yield np.array([pose.joints for pose in lift[::-1]]), path

    def _has_to_spare(self, arm: str, tilt: Tilt, path: np.ndarray) -> bool:
        """Would it still work with the fist a few mm to either side, and could it go a little further than upright?"""
        solver, rotation = self._solvers[arm], tilt.hand(arm)
        for gap in (TOUCHES - SPARE, TOUCHES + SPARE):
            start = solver.solve(path[0], tilt.fist(arm, 0.0, gap), rotation)
            if start is None or self._arc(arm, tilt, start.joints, gap, path) is None:
                return False
        return solver.solve(path[-1], tilt.fist(arm, FURTHER, TOUCHES), rotation) is not None

    def _arc(
        self, arm: str, tilt: Tilt, joints: np.ndarray, gap: float, planned: np.ndarray | None = None
    ) -> np.ndarray | None:
        """The way up for one fist, starting from this pose. None if the arm can't follow it.

        `planned` is the way that was found before anything moved. The fist is only a few mm from there, so the arm keeps to
        the same shapes. Left to itself, a stretched arm may flip its elbow.
        """
        path, solver = [joints], self._solvers[arm]
        rotation = tilt.hand(arm)  # or half a turn further round: the solver takes whichever is nearer
        for step, angle in enumerate(np.linspace(0, np.pi / 2, STEPS + 1)[1:], 1):
            pose = solver.solve(
                path[-1] if planned is None else planned[step], tilt.fist(arm, angle, gap), rotation
            )
            if pose is None or planned is None and pose.margin < JOINT_MARGIN:
                return None
            if np.abs(pose.joints - path[-1]).max() > MOST_STEP:
                return None
            path.append(pose.joints)
        return np.array(path)

    def _arc_bumps(self, arm: str, tilt: Tilt, path: np.ndarray) -> bool:
        """Would the arm hit something on the way up? Only the fingers are meant to touch the book."""
        solver = self._solvers[arm]
        where = self.arms.model.joint(f"{self.thing}_joint").qposadr[0]
        before, quat = solver.data.qpos[where : where + 7].copy(), np.zeros(4)
        try:
            for joints, angle in zip(path, np.linspace(0, np.pi / 2, len(path)), strict=True):
                at, turned = self._pose(tilt, angle)
                mujoco.mju_mat2Quat(quat, turned.ravel())
                solver.data.qpos[where : where + 7] = (*(at + (0, 0, L.TABLE_HEIGHT)), *quat)
                solver.at(joints)
                for pair in solver.touching():
                    if not (self.thing in pair and any("finger" in name for name in pair)):
                        return True
            return False
        finally:
            solver.data.qpos[where : where + 7] = before

    def _near_sides(self, tilt: Tilt) -> set[str]:
        """Loose things where the hands have to be."""
        solver = self._solvers["left"]
        names = {str(name) for name in solver.owner[solver.loose]} - {self.thing}
        places = [tilt.fist(arm, 0.0, BESIDE[-1]) for arm in self._solvers]
        return {name for name in names if any(solver.is_near(name, at, NEAR) for at in places)}

    # --- doing ----------------------------------------------------------------------------------

    def stand_up(self, thing: str, on_tick: OnTick = None) -> Result | None:
        """None if it went as planned. Whether the book stands is for Mover to check."""
        lying = f"the {thing} is lying flat, and "
        try:
            tilt, ways, planned, beside = self.plan(thing)
        except NoPath as no_way:
            return Result(False, lying + str(no_way))
        self._tilt = tilt
        for arm in ways:
            shut = self.arms.grip(arm, shut=True, on_tick=on_tick)
            if not shut.ok:
                return shut
        self._beside = True
        for arm, way in ways.items():
            there = self.arms.follow(
                arm,
                f"above the {thing}",
                lambda planner, q, to=way[0]: planner.cross(q, to, f"the {thing}"),
                on_tick,
            )
            if not there.ok:
                return self._give_up(lying + there.reason, on_tick)
        if problem := self._go(ways, f"either side of the {thing}", on_tick):
            return problem if self.arms.stopped else self._give_up(lying + problem.reason, on_tick)
        gaps = dict.fromkeys(ways, beside)
        while waiting := [arm for arm in ways if thing not in self.arms.bumps(arm)]:
            if min(gaps.values()) < TOUCHES - SEARCH:
                return self._give_up(lying + "the hands couldn't find its sides", on_tick)
            closer = {}
            for arm in waiting:
                gaps[arm] -= CLOSER
                hold = self.arms.arms[arm].hold
                rotation = self._solvers[arm].at(hold)[1]
                pose = self._solvers[arm].solve(planned[arm][0], tilt.fist(arm, 0.0, gaps[arm]), rotation)
                if pose is None:
                    return self._give_up(lying + "the hands can't reach its sides", on_tick)
                closer[arm] = np.array([hold, pose.joints])
            if problem := self._go(closer, f"the sides of the {thing}", on_tick):
                return problem if self.arms.stopped else self._give_up(lying + problem.reason, on_tick)
        arcs = {arm: self._arc(arm, tilt, self.arms.arms[arm].hold, gaps[arm], planned[arm]) for arm in ways}
        if any(arc is None for arc in arcs.values()):
            return self._give_up(lying + "the arms can't swing it up from there", on_tick)
        self.carrying, self._up = True, arcs
        for part in np.linspace(0, 1, 15):
            self._press(float(part))
            if problem := self._tick(on_tick):
                return problem
        low = {arm: float(self.arms.hand(arm)[2]) for arm in arcs}
        begun = {arm: arc[: LOOK_AT[0] + 1] for arm, arc in arcs.items()}
        for turned, until in zip(LOOK_AT, (*LOOK_AT[1:], STEPS), strict=True):
            if problem := self._go(begun, f"standing the {thing} up", on_tick):
                return problem if self.arms.stopped else self._give_up(lying + problem.reason, on_tick)
            follows = np.pi / 2 - self._lean() > np.pi / 2 * turned / STEPS * FOLLOWS
            begun = self._on_from_here(low, until) if follows else {}
            if not begun:
                why = "the arms can't swing it up any further" if follows else "the hands slid up its sides"
                return self.lay_back(on_tick) or Result(False, lying + why)
            for arm, more in begun.items():
                self._up[arm] = np.vstack([self._up[arm][: LOOK_AT[0] + 1], more])
        if problem := self._go(begun, f"standing the {thing} up", on_tick):
            return problem if self.arms.stopped else self._give_up(lying + problem.reason, on_tick)
        if problem := self._straighten(on_tick):
            return problem
        if abs(self._lean()) < STANDS:
            return self._let_go(on_tick)
        return self.lay_back(on_tick) or Result(
            False, lying + "it couldn't be stood up straight, so it was laid down again"
        )

    def _on_from_here(self, low: dict[str, float], until: int) -> dict[str, np.ndarray]:
        """The next part of the way up, around where the hinge turns out to be.

        The book was seen a few mm from where it is, and going around the wrong point would lift it off the table. How high
        the fists are by now and how far the book has turned tell how far from the hinge they really hold it. Empty if an
        arm can't go on.
        """
        angle, ways = np.pi / 2 - self._lean(), {}
        for arm, solver in self._solvers.items():
            hold, height = self.arms.arms[arm].hold, float(self.arms.hand(arm)[2])
            at, rotation = solver.at(hold)
            far = (height - low[arm] * np.cos(angle)) / np.sin(angle)
            along = far * np.cos(angle) - low[arm] * np.sin(angle)
            path = [hold]
            for part, further in zip(
                np.linspace(0, 1, 7), np.linspace(angle, np.pi / 2 * until / STEPS, 7), strict=True
            ):
                if not part:
                    continue
                c, s = np.cos(further), np.sin(further)
                move = self._tilt.lifted * (far * c - low[arm] * s - along)
                move = move + UP * (far * s + low[arm] * c - height - SINK * part)
                pose = solver.solve(path[-1], at + move, rotation)
                if pose is None:
                    break
                path.append(pose.joints)
            if len(path) == 1:
                return {}
            ways[arm] = np.array(path)
        return ways

    def _straighten(self, on_tick: OnTick) -> Result | None:
        """The fists may have slid along the book a little, and then it isn't quite upright yet. So look, and go on."""
        for _ in range(MOST_CORRECTIONS):
            lean = self._lean()
            if abs(lean) < UPRIGHT:
                break
            turn, further = turn_about(np.cross(self._tilt.lifted, UP), lean), {}
            foot = self._foot(lean)
            for arm, solver in self._solvers.items():
                hold = self.arms.arms[arm].hold
                at, rotation = solver.at(hold)
                pose = solver.solve(hold, foot + turn @ (at - foot), turn @ rotation)
                if pose is None or np.abs(pose.joints - hold).max() > 2 * MOST_STEP:
                    return None  # it may still stand. Mover looks whether it does
                further[arm] = np.array([hold, pose.joints])
            if problem := self._go(further, f"standing the {self.thing} up straight", on_tick):
                return problem
        return None

    def _lean(self) -> float:
        """How far the book still has to turn until it is upright, in radians."""
        top = -self.arms.eyes.rotation(self.thing)[:, 0]
        return float(np.pi / 2 - np.arctan2(top[2], top @ self._tilt.lifted))

    def _foot(self, lean: float) -> np.ndarray:
        """The edge the book rests on now: the one further from the user while it still leans back."""
        rotation, (_, thick, tall) = self.arms.eyes.rotation(self.thing), self._tilt.size
        bottom = self.arms.eyes.middle(self.thing) + rotation[:, 0] * tall / 2
        up = rotation[:, 1] * np.sign(rotation[:, 1] @ self._tilt.lifted)
        return bottom + up * thick / 2 * np.sign(lean)

    def _press(self, part: float, lift: float = 1.0) -> None:
        weight = -self.arms.model.opt.gravity[2] * self.arms.model.body(self.thing).mass[0]
        for arm in self._solvers:
            side = self._tilt.side(arm)
            self.arms.arms[arm].pushing = -side * PRESSES * weight * part + (
                0.0,
                0.0,
                lift * part * weight / 4,
            )

    def lay_back(self, on_tick: OnTick) -> Result | None:
        """After a stop halfway: lay the book down again the way it came up. None once the hands are empty."""
        paths = {}
        for arm, up in self._up.items():
            now = self.arms.data.qpos[self.arms.arms[arm].qpos].copy()
            nearest = int(np.abs(up - now).max(axis=1).argmin())
            paths[arm] = nearest, now
        nearest = min(near for near, _ in paths.values())  # both have to pass the same places
        back = {
            arm: np.array([now, *self._up[arm][max(nearest - 1, 0) :: -1]]) for arm, (_, now) in paths.items()
        }
        return self._go(back, f"laying the {self.thing} down again", on_tick) or self._let_go(on_tick)

    def _let_go(self, on_tick: OnTick) -> Result | None:
        for part in np.linspace(1, 0, 10):
            self._press(float(part))
            if problem := self._tick(on_tick):
                return problem
        self._release()
        away = {arm: way for arm in self._solvers if (way := self._aside(arm)) is not None}
        if away and (problem := self._go(away, f"either side of the {self.thing}", on_tick)):
            return problem
        return self.step_away(on_tick)

    def _aside(self, arm: str) -> np.ndarray | None:
        """The step aside from where the hand really is now, as wide as leaves it a way home."""
        solver, hold, steps = self._solvers[arm], self.arms.arms[arm].hold, []
        for far in ASIDE:
            try:
                for further in (SPARE, 0.0):
                    solver.see(self.arms.eyes.data, target=self.thing)
                    way = self._leave(arm, self._tilt, hold, far + further)
                return way[0]
            except NoPath:
                at, rotation = solver.at(hold)
                if pose := solver.solve(hold, at + far * self._tilt.side(arm), rotation):
                    steps.append(np.array([hold, pose.joints]))
        return steps[0] if steps else None


def _because(names: list[str]) -> str:
    return f" because of the {' and the '.join(names)}" if names else ""
