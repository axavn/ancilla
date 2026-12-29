"""Carrying the open laptop with both arms, held by its base.

Fingers can't get under it and it is far too wide for one hand. So the hands come down on either side of it, close in
until the open fingertips touch the edges of its base, and press towards each other. Pressed hard enough, friction
holds it, and the four fingertips keep it level. Both arms then follow one plan in step: up, across and down.

It is planned as a whole before anything moves, and afterwards the laptop's real place is checked.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from . import layout as L
from .arms import Arms, Result
from .paths import NoPath
from .reach import CLEARANCE, JOINT_MARGIN, ArmSolver, hand_down

LAPTOP = "laptop"
SIDE = {"left": -1, "right": 1}  # which side of the laptop each hand presses on
LOW = 0.0085  # the height to press at: the base is 11 mm thick, and the fingertips end 4.4 mm lower
TOUCHES = 0.008  # the middle of the hand is about this far from the edge when the fingertips touch it
BESIDE = 0.05  # the hands come down this far from the edges
CLOSER = 0.002  # and then close in by this much at a time
ABOVE = 0.30
PRESS = 40.0  # newtons from each side. With 30 it was dropped as soon as the fingers were a bit less rough
# An arm can't fold up enough to press on an edge close to its own base, unless its hand leans over the laptop a bit.
LEANS = tuple(
    {"left": np.radians(a), "right": np.radians(b)} for a, b in ((0, 0), (0, 14), (14, 0), (14, 14))
)
HEIGHTS = (0.10, 0.16, 0.22, 0.28)  # how high to carry it: the lowest that clears everything
LAND = 0.001
SLIPPING = 0.03  # lower than it should be by this much, it is falling
MOST_STEP = np.radians(25)  # no joint may turn further between two poses of the plan
PLACED, STRAIGHT = 0.02, 10.0  # it is where it should be within 2 cm and 10 degrees

OnTick = Callable[[], None] | None


@dataclass(frozen=True)
class Place:
    """Where the laptop is: the middle of its base, and how far it is turned (radians)."""

    x: float
    y: float
    z: float = 0.0
    turn: float = 0.0

    def rotation(self) -> np.ndarray:
        c, s = np.cos(self.turn), np.sin(self.turn)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def usual_place() -> Place:
    x, y, turn = L.LAPTOP
    return Place(x, y, 0.0, turn)


def place_on(spot: str) -> Place | None:
    """Where the laptop goes for a spot, or None if it can't go there. It faces the user."""
    if spot == L.USUAL_PLACE:
        return usual_place()
    if spot not in ("table_centre", "table_right"):  # the right arm can't reach far enough for the left one
        return None
    x, y, _ = L.SPOTS[spot].position
    return Place(x, y)


def hand_at(arm: str, place: Place, lean: float, gap: float) -> tuple[np.ndarray, np.ndarray]:
    """Where a hand has to be, `gap` away from its side of the laptop, leaning over it by `lean`."""
    forwards, side = place.rotation()[:, 0], place.rotation()[:, 1] * SIDE[arm]
    at = np.array([place.x, place.y, place.z + LOW]) + side * (L.LAPTOP_SIZE[1] / 2 + gap)
    angle, (x, y, z) = lean * SIDE[arm], forwards
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return at, (np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross) @ hand_down(
        place.turn
    )


def trip(begin: Place, end: Place, height: float) -> list[list[Place]]:
    """The places it goes through: straight up, across while turning, and straight down."""
    turn = (end.turn - begin.turn + np.pi) % (2 * np.pi) - np.pi
    top, steps = max(height, begin.z), max(int(np.hypot(end.x - begin.x, end.y - begin.y) / 0.02), 4)

    def between(a: Place, b: Place, count: int) -> list[Place]:
        a, b = (np.array([p.x, p.y, p.z, p.turn]) for p in (a, b))
        return [Place(*map(float, a + (b - a) * u)) for u in np.linspace(0, 1, count + 1)]

    over, there = Place(begin.x, begin.y, top, begin.turn), Place(end.x, end.y, top, begin.turn + turn)
    down = Place(end.x, end.y, LAND, begin.turn + turn)
    return [between(begin, over, 9), between(over, there, steps), between(there, down, 9)]


class TwoHands:
    """What carrying something between both hands always takes: moving in step, stopping, and letting go."""

    def __init__(self, arms: Arms):
        self.arms = arms
        self.thing = LAPTOP
        self.carrying = False  # still true after a stop halfway: the hands keep pressing
        self._beside = False  # are the hands down beside it, or on their way there?

    @property
    def _solvers(self) -> dict[str, ArmSolver]:
        return {arm: self.arms.arms[arm].solver for arm in SIDE}

    def _arms_meet(self, trips: dict[str, np.ndarray]) -> bool:
        """Would the arms touch each other on the way?"""
        left, right = self._solvers["left"], self._solvers["right"]
        before = left.data.qpos[right.qpos].copy()
        try:
            for ours, theirs in zip(trips["left"], trips["right"], strict=True):
                left.data.qpos[right.qpos] = theirs
                left.at(ours)
                if any("right/" in name for pair in left.touching(CLEARANCE / 2) for name in pair):
                    return True
            return False
        finally:
            left.data.qpos[right.qpos] = before

    def _press(self, part: float, lift: float = 1.0) -> None:
        """Push the hands together with this part of the full force."""
        raise NotImplementedError

    def _falling(self) -> bool:
        return False

    def _tick(self, on_tick: OnTick) -> Result | None:
        self.arms.tick()
        if on_tick:
            on_tick()
        if self.arms.stopped:
            return Result(False, f"stopped while moving the {self.thing}{self._still()}")
        return None

    def _still(self) -> str:
        return f"; both hands are still holding the {self.thing}" if self.carrying else ""

    def _go(self, paths: dict[str, np.ndarray], goal: str, on_tick: OnTick, places=None) -> Result | None:
        """Both arms along their paths, in step. None if they got there."""
        if self.arms.stopped:
            return Result(False, "stopped: the arms are frozen until someone resumes them")
        arms = [self.arms.arms[name] for name in paths]
        self.arms.start_together(paths)
        while any(arm.legs for arm in arms):
            if self.carrying:
                self._press(1.0)
            if problem := self._tick(on_tick):
                return problem
            trouble = next((arm.trouble for arm in arms if arm.trouble), None)
            if trouble or places and self._falling():
                self.arms.freeze()  # the other arm would go on along its half of the plan
                return Result(
                    False, f"{trouble or f'the {self.thing} slipped'} on the way to {goal}{self._still()}"
                )
        return None

    def step_away(self, on_tick: OnTick) -> Result | None:
        """Get empty hands out from beside it and home. None if they are, or never were there."""
        if self.carrying or not self._beside:
            return None
        for arm in SIDE:
            self.arms.follow(
                arm,
                f"above the {self.thing}",
                lambda planner, q: planner.back_up(q),
                on_tick,
                target=self.thing,
            )
            rested = self.arms.go_home(arm, on_tick)
            if not rested.ok:
                return rested
        self._beside = False
        return None

    def _release(self) -> None:
        self.carrying = False
        for arm in SIDE:
            self.arms.arms[arm].pushing = np.zeros(3)

    def _give_up(self, reason: str, on_tick: OnTick) -> Result:
        """Let go, get out of the way, and say why."""
        self.arms.freeze()
        self._release()
        self.step_away(on_tick)
        return Result(False, reason)


class BothHands(TwoHands):
    """Moves the laptop. Mover asks it to, once both hands are empty."""

    def __init__(self, arms: Arms):
        super().__init__(arms)
        self._leans, self._gaps = LEANS[0], dict.fromkeys(SIDE, TOUCHES)

    # --- looking --------------------------------------------------------------------------------

    def place(self) -> Place:
        """Where the laptop is, as far as the eyes can tell."""
        body = self.arms.eyes.data.body(LAPTOP)
        turned = body.xmat.reshape(3, 3)
        x, y, z = body.xpos - (0, 0, L.TABLE_HEIGHT)
        return Place(float(x), float(y), float(z), float(np.arctan2(turned[1, 0], turned[0, 0])))

    def spot(self) -> str | None:
        """The spot it is properly on, if any."""
        spots = (L.USUAL_PLACE, *L.SPOTS)
        return next((s for s in spots if place_on(s) and self._misses(place_on(s)) is None), None)

    def _misses(self, wanted: Place) -> str | None:
        """What is wrong with where it is, or None if it is fine."""
        here, up = self.place(), self.arms.eyes.data.body(LAPTOP).xmat[8]
        off = float(np.hypot(here.x - wanted.x, here.y - wanted.y))
        turned = abs(np.degrees((here.turn - wanted.turn + np.pi) % (2 * np.pi) - np.pi))
        if here.z < -0.05:
            return "fell off the table"
        if here.z > 0.01 or up < np.cos(np.radians(3)):
            return "isn't standing flat on the table"
        if off > PLACED:
            return f"ended up {off * 100:.1f} cm away"
        return f"is turned {turned:.0f} degrees the wrong way" if turned > STRAIGHT else None

    # --- planning -------------------------------------------------------------------------------

    def _plan(self, end: Place) -> tuple[list[list[Place]], dict[str, np.ndarray]]:
        """How high to carry it, how to lean the hands, and joint poses beside the laptop. Raises NoPath with why.

        With the laptop already in the hands, there is no way in to plan, only whether they can go on with it.
        """
        begin = self.place()
        for solver in self._solvers.values():
            solver.see(self.arms.eyes.data, target=LAPTOP)
        if in_the_way := self._hits(end.x, end.y, LAND, end):
            raise NoPath(
                f"there is no room for the laptop there because of the {_names(in_the_way)}", in_the_way
            )
        for height in HEIGHTS:
            legs = trip(begin, end, height)
            places = [place for leg in legs for place in leg[1:]]
            blocked = {
                name for place in places[2:-2] for name in self._hits(place.x, place.y, place.z, place)
            }
            if not blocked:
                break
        else:
            raise NoPath(f"the laptop can't get past the {_names(sorted(blocked))}", sorted(blocked))
        if self.carrying:
            holds = {arm: self.arms.arms[arm].hold for arm in SIDE}
            trips = {
                arm: self._along(arm, q, places, self._leans[arm], self._gaps[arm])
                for arm, q in holds.items()
            }
            if any(
                path is None or self._bumps(self._solvers[arm], path, places) for arm, path in trips.items()
            ) or self._arms_meet(trips):
                raise NoPath("the two arms can't carry the laptop there from where it is now")
            return legs, {}
        for leans in LEANS:
            if ways := self._ways(begin, places, leans):
                self._leans = leans
                return legs, ways
        for solver in self._solvers.values():  # would it work if the loose things weren't there?
            solver.ignored |= solver.loose & ~solver.target
        if any(self._ways(begin, places, leans) for leans in LEANS):
            near = sorted({*self._near(begin), *self._near(end)})
            why = f" because of the {_names(near)}" if near else ""
            raise NoPath(f"the hands have no room beside the laptop{why}", near)
        raise NoPath("the two arms can't both reach the laptop all the way there")

    def _hits(self, x: float, y: float, z: float, place: Place) -> list[str]:
        """What the laptop would bump into here. The arms move along with it, and are checked apart."""
        return [
            name
            for name in self._solvers["left"].bumps_if_at(LAPTOP, (x, y, z), place.rotation())
            if "/" not in name
        ]

    def _ways(self, begin: Place, places: list[Place], leans) -> dict[str, np.ndarray] | None:
        """Joint poses for each hand from high up to beside the laptop, if both can then also do the whole trip."""
        ways, trips = {}, {}
        for arm, solver in self._solvers.items():
            found = next(self._way(arm, solver, begin, places, leans[arm]), None)
            if found is None:
                return None
            ways[arm], trips[arm] = found
        return None if self._arms_meet(trips) else ways

    def _way(
        self, arm: str, solver: ArmSolver, begin: Place, places: list[Place], lean: float
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        at, rotation = hand_at(arm, begin, lean, BESIDE)
        for start in sorted(solver.solutions(at, rotation), key=lambda pose: -pose.margin):
            rotation = solver.at(start.joints)[1]
            lift = solver.straight_line(start, at, (*at[:2], ABOVE), rotation, steps=18)
            touch = solver.solve(start.joints, *hand_at(arm, begin, lean, TOUCHES))
            if lift is None or touch is None:
                continue
            path = self._along(arm, touch.joints, places, lean, TOUCHES)
            if path is not None and not self._bumps(solver, path, places):
                yield np.array([pose.joints for pose in lift[::-1]]), path

    def _along(
        self, arm: str, joints: np.ndarray, places: list[Place], lean: float, gap: float
    ) -> np.ndarray | None:
        """One arm's joint poses that keep its hand on its side of the laptop, or None if it can't keep up."""
        path, solver = [joints], self.arms.arms[arm].solver
        for place in places:
            pose = solver.solve(path[-1], *hand_at(arm, place, lean, gap))
            if pose is None or pose.margin < JOINT_MARGIN or np.abs(pose.joints - path[-1]).max() > MOST_STEP:
                return None
            path.append(pose.joints)
        return np.array(path)

    def _bumps(self, solver: ArmSolver, path: np.ndarray, places: list[Place]) -> bool:
        """Would the arm hit something on the way? The fingertips are meant to touch the laptop, nothing else is."""
        where = self.arms.model.joint(f"{LAPTOP}_joint").qposadr[0]
        before = solver.data.qpos[where : where + 7].copy()
        try:
            for joints, place in zip(path[1:], places, strict=True):
                turned = (np.cos(place.turn / 2), 0, 0, np.sin(place.turn / 2))
                solver.data.qpos[where : where + 7] = (place.x, place.y, place.z + L.TABLE_HEIGHT, *turned)
                solver.at(joints)
                for pair in solver.touching():
                    if not (LAPTOP in pair and any("finger" in name for name in pair)):
                        return True
            return False
        finally:
            solver.data.qpos[where : where + 7] = before

    def _near(self, place: Place) -> list[str]:
        """Loose things close to either side of the laptop when it is here, where the hands have to be."""
        solver, near = self._solvers["left"], []
        for name in sorted({str(n) for n in solver.owner[solver.loose]} - {LAPTOP}):
            spots = (hand_at(arm, place, 0.0, gap)[0] for arm in SIDE for gap in (0.03, 0.08))
            if any(solver.is_near(name, at, 0.08) for at in spots):
                near.append(name)
        return near

    # --- doing ----------------------------------------------------------------------------------

    def move(self, spot: str, on_tick: OnTick = None) -> Result:
        """Pick the laptop up with both hands, carry it to a spot, put it down and check that it is there.

        Once it is in the hands, they only let go when it stands on the table or has slipped. After a stop, or when
        something is in the way, they keep hold of it, and this can be asked again.
        """
        end = place_on(spot)
        if end is None:
            return Result(False, "the laptop only fits on table_centre, table_right or usual_place")
        if not self.carrying and self._misses(end) is None:
            return Result(True, f"the laptop is already {_on(spot)}")
        try:
            legs, ways = self._plan(end)
        except NoPath as no_way:
            return Result(False, f"{no_way}{self._still()}")
        if not self.carrying and (problem := self._take_hold(ways, on_tick)):
            return problem
        for number, places in enumerate(legs):
            paths = {}
            for arm in SIDE:
                now = self.arms.arms[arm].hold
                paths[arm] = self._along(arm, now, places[1:], self._leans[arm], self._gaps[arm])
            if any(path is None for path in paths.values()):
                return Result(False, f"the arms can't carry the laptop on from there{self._still()}")
            problem = self._go(paths, "the spot with the laptop", on_tick, places)
            if not self.arms.stopped and (
                self._falling() or number == 0 and self.place().z < places[-1].z - SLIPPING
            ):
                return self._give_up("the laptop slipped out of the hands", on_tick)
            if problem:
                return problem
        if problem := self._let_go(on_tick):
            return problem
        wrong = self._misses(end)
        return Result(False, f"the laptop {wrong}") if wrong else Result(True, f"the laptop is {_on(spot)}")

    def _take_hold(self, ways: dict[str, np.ndarray], on_tick: OnTick) -> Result | None:
        """Down on either side, closer until the fingertips touch it, and then press."""
        self._beside = True
        for arm, way in ways.items():
            there = self.arms.follow(
                arm,
                "above the laptop",
                lambda planner, q, to=way[0]: planner.cross(q, to, "the laptop"),
                on_tick,
            )
            if not there.ok:
                return self._give_up(there.reason, on_tick)
        if problem := self._go(ways, "either side of the laptop", on_tick):
            return problem if self.arms.stopped else self._give_up(problem.reason, on_tick)
        self._gaps = dict.fromkeys(SIDE, BESIDE)
        here = self.place()
        while waiting := [arm for arm in SIDE if LAPTOP not in self.arms.bumps(arm)]:
            if min(self._gaps.values()) < TOUCHES - 0.02:
                return self._give_up("the hands couldn't find the edges of the laptop", on_tick)
            for arm in waiting:
                self._gaps[arm] -= CLOSER
            closer = {
                arm: self._along(arm, self.arms.arms[arm].hold, [here], self._leans[arm], self._gaps[arm])
                for arm in waiting
            }
            if any(path is None for path in closer.values()):
                return self._give_up("the hands can't reach the edges of the laptop", on_tick)
            if problem := self._go(closer, "the edges of the laptop", on_tick):
                return problem if self.arms.stopped else self._give_up(problem.reason, on_tick)
        self.carrying = True
        for part in np.linspace(0, 1, 25):
            self._press(float(part), lift=0.0)
            if problem := self._tick(on_tick):
                return problem
        self._press(1.0)
        return None

    def _press(self, part: float, lift: float = 1.0) -> None:
        """Push the hands together, and have each carry half the weight."""
        across, model = self.place().rotation()[:, 1], self.arms.model
        weight = -model.opt.gravity[2] * model.body(LAPTOP).mass[0]
        for arm, side in SIDE.items():
            force = -side * across * PRESS * part + (0.0, 0.0, lift * weight / 2)
            self.arms.arms[arm].pushing = force

    def _falling(self) -> bool:
        hands = np.mean([self.arms.hand(arm)[2] for arm in SIDE])
        return self.place().z < hands - LOW - SLIPPING

    def _let_go(self, on_tick: OnTick) -> Result | None:
        """Stop pressing, back away sideways, and go home. None if all went well."""
        for part in np.linspace(1, 0, 10):
            self._press(float(part), lift=float(part))
            if problem := self._tick(on_tick):
                return problem
        self._release()
        here = self.place()
        away = {}
        for arm in SIDE:
            path = self._along(arm, self.arms.arms[arm].hold, [here], self._leans[arm], BESIDE)
            if path is not None:
                away[arm] = path
        if away and (problem := self._go(away, "either side of the laptop", on_tick)):
            return problem
        return self.step_away(on_tick)


def _on(spot: str) -> str:
    return "in its usual place" if spot == L.USUAL_PLACE else f"on {spot}"


def _names(things: list[str]) -> str:
    return " and the ".join(things)
