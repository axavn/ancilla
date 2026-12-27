"""Moves one object to one spot with one arm, checking after each stage that it really worked.

Where it matters, an object also ends up facing the right way, which `Rest` in objects.py describes. How it is
gripped decides how it can be put down, so both are worked out together before anything moves.

The checks look at the simulated world, never at the plan: did both fingers end up on the object, is it
still in the hand, is it on the spot the right way up and the right way round afterwards? Every failure comes back as a plain sentence,
which is what the language model will read to decide what to do next.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from . import layout as L
from .arms import Arms, Result
from .flat import AT_LEAST, PUSH, RISE, SQUARE, Lying, pinch, push
from .grips import Grip, grips, solid_size
from .objects import OBJECTS, Rest, rest_at
from .paths import TRAVEL_HEIGHT, Closing, NoPath
from .reach import Tip, hand_down
from .scene import HOME, TableScene

ON_SPOT = 0.02  # an object counts as placed if its middle is within 2 cm of the spot...
UPRIGHT = 10.0  # ...and it leans less than this many degrees
SLIPPED = 0.02  # an object that shifts this far in the hand is no longer held properly
SET_DOWN_GAP = 0.002  # let go this far above the surface
INTO_CONTAINER = 0.05  # lower the object this far below the rim before letting go
OVER_RIM = 0.012  # but keep the hand this far above the rim: the fingertips reach 4 mm lower
CARRY_GAP = 0.24  # while crossing, the bottom of a carried object is this high, above the 20 cm bin
SETTLE_TIME = 2.0
THINNEST = 0.012  # anything thinner doesn't stay up on its edge: the iPad

OnTick = Callable[[], None] | None
Point = tuple[float, float, float]


@dataclass(frozen=True)
class Goal:
    """Exactly how something will be let go."""

    point: Point = (0.0, 0.0, 0.0)  # the place on the table, or the rim, that the hand comes down on
    height: float = 0.0  # how far above that it stops
    closing: Closing = None  # which way the hand is turned then. None means any way will do
    tip: Tip | None = None  # for something to be laid down: how to tip it over from there


class Mover:
    def __init__(self, env: TableScene):
        self.env, self.arms = env, Arms(env)
        self.holding: dict[str, str | None] = dict.fromkeys(L.ARMS)
        self._grip: Grip | None = None  # the grip chosen for the object about to be picked up
        self._exact = False  # must the hand be turned just so, or is half a turn further as good?
        self._closing: Closing = None  # which way the hand is turned for it...
        self._goal = Goal()  # ...and how exactly it will be let go

    def move(self, arm: str, thing: str, spot: str, on_tick: OnTick = None) -> Result:
        """Pick an object up, put it on a spot, and check that it is there."""
        began = self.arms.data.time
        result = (
            self._stand_up([arm], thing, spot, on_tick)
            or self._refused(arm, thing, spot, on_tick)
            or self._pick(arm, thing, on_tick)
            or self._place(arm, thing, spot, on_tick)
        )
        return Result(result.ok, result.reason, result.error, self.arms.data.time - began)

    def put(self, thing: str, spot: str, on_tick: OnTick = None) -> Result:
        """Get an object to a spot with whichever arm can do it. This is the command for the agent.

        The nearer arm is tried first. If neither can do it alone, one sets the object down in the middle
        and the other takes it from there.
        """
        began = self.arms.data.time
        result = self._put(thing, spot, on_tick)
        return Result(result.ok, result.reason, result.error, self.arms.data.time - began)

    def _put(self, thing: str, spot: str, on_tick: OnTick) -> Result:
        if thing not in self.env.object_names or spot not in L.SPOTS:
            return self._refusal(L.ARMS[0], thing, spot) or Result(False, f"there is no spot called {spot}")
        self._notice_losses()
        y = self.env.object_pose(thing)[0][1]
        arms = sorted(L.ARMS, key=lambda arm: abs(L.ARM_BASE[arm][1] - y))
        arms = [arm for arm in arms if self.holding[arm] == thing] or arms
        if problem := self._stand_up(arms, thing, spot, on_tick):
            return problem
        for arm in arms:
            refused = self._refused(arm, thing, spot, on_tick)
            if refused is None:
                return self.move(arm, thing, spot, on_tick)
            if refused.ok or self.arms.stopped:
                return refused
            problem = problem or refused
        if not self._grips(thing, spot):  # neither arm can hold it, so passing it across is no help
            return problem
        for giver in arms:
            taker = next(arm for arm in L.ARMS if arm != giver)
            if self.holding[taker]:
                continue
            no_way_in = [self._no_way_in(taker, thing, spot, grip) for grip in self._grips(thing, spot)]
            if all(no_way_in):
                if (
                    taker in L.SPOTS[spot].arms
                ):  # the arm meant for this spot knows best what is wrong with it
                    problem = Result(False, no_way_in[-1])
                continue
            for middle in L.PASSING:
                if self._refused(giver, thing, middle, on_tick) is None:
                    passed = self.move(giver, thing, middle, on_tick)
                    return self.move(taker, thing, spot, on_tick) if passed.ok else passed
            problem = Result(False, f"{problem.reason}, and there is no free place to pass it across")
        return problem

    def _refused(self, arm: str, thing: str, spot: str, on_tick: OnTick) -> Result | None:
        return (
            self._refusal(arm, thing, spot)
            or self._make_room(arm, on_tick)
            or self._choose_grip(arm, thing, spot)
        )

    # --- before starting ------------------------------------------------------------------------

    def _refusal(self, arm: str, thing: str, spot: str) -> Result | None:
        """Everything that is wrong with the request itself, found before anything moves."""
        if arm not in L.ARMS:
            return Result(False, f"there is no {arm} arm")
        if spot not in L.PLACES:
            return Result(False, f"there is no spot called {spot}")
        if thing in L.FIXED:
            return Result(False, f"the {thing} has a fixed place and can't be moved")
        if thing not in self.env.object_names:
            return Result(False, f"there is no {thing} on the table")
        if not grips(thing):
            return Result(False, f"I don't know how to pick up the {thing} yet")
        if L.PLACES[spot].is_container and OBJECTS[thing].radius > L.opening(spot):
            return Result(False, f"the {thing} is too big for the {spot}")
        if self.arms.stopped:
            return Result(False, "stopped: the arms are frozen until someone resumes them")
        self._notice_losses()
        held = self.holding[arm]
        if held and held != thing:
            return Result(False, f"the {arm} hand is still holding the {held}")
        for other, their_thing in self.holding.items():
            if other != arm and their_thing == thing:
                return Result(False, f"the {other} hand is holding the {thing}")
        if not held and self._check(thing, spot).ok:
            return Result(True, f"the {thing} is already {self._at(spot)}", self._check(thing, spot).error)
        if not held and not self._standing(thing) and not self._lying(thing):
            return Result(False, f"the {thing} has fallen over, and I can only pick it up standing")
        taken = self._already_on(spot, thing)
        if taken:
            return Result(False, f"{spot} is already taken by the {' and the '.join(taken)}")
        return None

    def _standing(self, thing: str) -> bool:
        """Upright, or for a book, also on its other long edge."""
        return OBJECTS[thing].stands.misses(self.env.rotation(thing))[0] < UPRIGHT

    def _lying(self, thing: str) -> bool:
        """Flat on one of its covers. Only for things that belong like that when they are in use."""
        rotation, lies = self.env.rotation(thing), OBJECTS[thing].lies
        return lies is not None and abs((rotation @ lies.up)[2]) > np.cos(np.radians(UPRIGHT))

    def _base(self, thing: str) -> np.ndarray:
        """The middle of whichever end an upright object is standing on."""
        origin, rotation = self.env.object_pose(thing)[0], self.env.rotation(thing)
        return origin if rotation[2, 2] > 0 else origin + rotation @ (0, 0, OBJECTS[thing].height)

    def _make_room(self, arm: str, on_tick: OnTick) -> Result | None:
        """For now the arms take turns, so the other one goes back to rest if it isn't there already."""
        for other in L.ARMS:
            joints = self.arms.data.qpos[self.arms.arms[other].qpos]
            if other != arm and np.abs(joints - HOME).max() > 0.05:
                back = self.arms.go_home(other, on_tick)
                if not back.ok:
                    return Result(False, f"the {other} arm couldn't move out of the way: {back.reason}")
        return None

    def _choose_grip(self, arm: str, thing: str, spot: str) -> Result | None:
        """Find a grip that works at both ends, before anything moves.

        How an object is gripped decides how it can be put down, so each grip is tried out in the planner:
        can the hand get to the object that way, and, holding it like that, could it get to the spot?
        """
        solver, planner = self.arms.arms[arm].solver, self.arms.arms[arm].planner
        exact = self._way_round_matters(thing, spot)
        if self.holding[arm]:
            solver.see(self.arms.data)
            try:
                self._goal = self._find_room(arm, thing, spot)
            except NoPath as no_way:
                return Result(False, f"{no_way}; the {arm} hand is still holding the {thing}")
            return None
        problem = None
        for grip in self._grips(thing, spot):
            place, closing = self._where_to_grip(thing, grip)
            solver.see(self.arms.data, target=thing)
            try:
                way = planner.way_down(
                    place, f"the {thing}", grip.height, closing=closing, exact=exact, explain=not problem
                )
            except NoPath as no_way:
                problem = problem or str(no_way)
                continue
            no_way_in = self._no_way_in(arm, thing, spot, grip, way[-1].joints)
            if no_way_in is None:
                self._grip, self._closing, self._exact = grip, closing, exact
                return None
            problem = no_way_in  # more use to know than which grips were impossible
        return Result(False, problem)

    def _where_to_grip(self, thing: str, grip: Grip) -> tuple[np.ndarray, Closing]:
        """The place on the table under the hand, and which way the hand is turned, to grip it as it stands now."""
        turn = self.env.object_turn(thing)
        (x, y), c, s = grip.offset, np.cos(turn), np.sin(turn)
        place = self._base(thing) + (c * x - s * y, s * x + c * y, 0)
        return place, None if grip.across is None else (float(grip.across + turn),)

    def _way_round_matters(self, thing: str, spot: str) -> bool:
        rest = rest_at(thing, spot)
        return rest is not None and rest.away is not None

    def _grips(self, thing: str, spot: str) -> list[Grip]:
        """The grips to try, best first.

        A grip feels the same after half a turn of the hand. But the wrist only turns so far, so which of the
        two it was can decide whether the object can still be put down facing the right way.
        """
        if not self._way_round_matters(thing, spot):
            return list(grips(thing))
        return [
            replace(grip, across=(grip.across or 0.0) + half)
            for grip in grips(thing)
            for half in (0.0, np.pi)
        ]

    def _no_way_in(
        self, arm: str, thing: str, spot: str, grip: Grip, start: np.ndarray | None = None
    ) -> str | None:
        """Why an empty hand couldn't put the object on the spot if it held it like this, or None if it could.

        With `start`, the joint angles where it would pick the object up, the way across is planned too. Otherwise
        the arm could get stuck with the object in its hand.
        """
        solver = self.arms.arms[arm].solver
        solver.see(self.arms.data, target=thing)
        point, hand = np.array([*grip.offset, grip.height]), hand_down(grip.across or 0.0)
        if self.env.rotation(thing)[2, 2] < 0:  # it stands on its other edge
            over = np.diag([1.0, -1.0, -1.0])
            point, hand = over @ point + (0, 0, OBJECTS[thing].height), over @ hand
        solver.imagine_carrying(thing, point, hand, grip.width)
        try:
            self._goal = self._find_room(arm, thing, spot)
            if start is not None:
                self._way_across(self.arms.arms[arm].planner, start, spot)
        except NoPath as no_way:
            return str(no_way)
        finally:
            solver.let_go()
        return None

    def _find_room(self, arm: str, thing: str, spot: str) -> Goal:
        """How exactly to let go, for a hand that holds the object or is imagined to. Emptiest place first."""
        inside = [
            position
            for position in (self.env.object_pose(o)[0] for o in self.env.object_names if o != thing)
            if L.PLACES[spot].is_container and L.is_inside(spot, position)
        ]

        def crowding(point: Point) -> float:
            return -min((np.hypot(*(position - point)[:2]) for position in inside), default=0.0)

        problem = None
        rest = rest_at(thing, spot)
        lying = rest is not None and rest is OBJECTS[thing].lies
        for point in sorted(L.release_points(spot, OBJECTS[thing].radius, lying), key=crowding):
            if lying:
                goals, in_the_way = self._laid_down(arm, thing, point)
                if in_the_way:
                    reason = f"there is no room to lay the {thing} flat on {spot} because of the "
                    problem = problem or NoPath(reason + " and the ".join(in_the_way), in_the_way)
            else:
                goals = self._set_down(arm, thing, rest, point)
            for goal in goals:
                try:
                    self.arms.arms[arm].planner.way_down(
                        goal.point,
                        spot,
                        goal.height,
                        self._travel_height(goal),
                        goal.closing,
                        goal.closing is not None,
                        goal.tip,
                        explain=problem is None,
                    )
                    return goal
                except NoPath as no_way:
                    problem = problem or no_way
        if inside and problem.blockers:
            raise NoPath(f"there is no room left in the {spot} for the {thing}", problem.blockers)
        raise problem

    def _upside_down(self, arm: str) -> bool:
        """Is the book in the hand held by the edge it used to stand on?"""
        return self.arms.arms[arm].solver.held_turn[2, 2] > 0  # the hand's own z axis points down

    def _hand_for(self, arm: str, origin: np.ndarray, rotation: np.ndarray, surface: float) -> Goal:
        """Where the hand has to be, pointing straight down, for what it holds to end up in this pose."""
        solver = self.arms.arms[arm].solver
        hand = rotation @ solver.held_turn.T
        yaw = float(np.arctan2(hand[1, 0], hand[0, 0]))
        x, y, z = origin - hand_down(yaw) @ solver.held_offset
        return Goal((float(x), float(y), surface), float(z) - surface, (yaw,))

    def _set_down(self, arm: str, thing: str, rest: Rest | None, point: Point) -> list[Goal]:
        """Ways to stand what the hand holds here, facing the right way if there is one."""
        solver, kind, surface = self.arms.arms[arm].solver, OBJECTS[thing], point[2]
        above = -INTO_CONTAINER if rest is None else SET_DOWN_GAP
        flipped = self._upside_down(arm)
        origin = np.array(point) + (0, 0, above + (kind.height if flipped else 0.0))
        if (
            rest is None
        ):  # flat things are held so low that the hand would hit the rim: drop them from above it
            held_at = (kind.height if flipped else 0.0) + solver.held_offset[2]
            origin[2] += max(OVER_RIM - (above + held_at), 0.0)
        if rest is None or rest.away is None:
            x, y, z = solver.held_offset
            if np.hypot(x, y) < ON_SPOT / 2:  # held so near its middle that any turn of the hand will do
                return [Goal(point, float(origin[2] + z - surface))]
            rest = replace(kind.stands, away=(0, 1, 0), within=180.0)
        if flipped:
            rest = rest.other_edge
        goals = [self._hand_for(arm, origin, rest.rotation(turn), surface) for turn in rest.headings]
        if (
            len({(goal.point, goal.height) for goal in goals}) > 1
            and max(np.hypot(goal.point[0] - point[0], goal.point[1] - point[1]) for goal in goals)
            > ON_SPOT / 4
        ):
            return goals
        # Held by its middle, so the hand is in the same place whichever way it is turned: solve several at once.
        # Straight ones first, though, or it would settle for a skewed one that is a little easier to reach.
        skews = sorted({abs(skew) for skew in rest.skews})
        return [
            Goal(
                point,
                goals[0].height,
                tuple(
                    goal.closing[0]
                    for goal, skew in zip(goals, rest.skews * (len(goals) // len(rest.skews)), strict=True)
                    if abs(skew) == wanted
                ),
            )
            for wanted in skews
        ]

    def _laid_down(self, arm: str, thing: str, point: Point) -> tuple[list[Goal], list[str]]:
        """Ways to lay something with its middle here: stand it on one edge first, then tip it over that edge.

        Also names what rules out the other ways, because it would be lying on top of it or against it.
        """
        kind, rest, goals, in_the_way = OBJECTS[thing], OBJECTS[thing].lies, [], set()
        thick, middle = solid_size(thing)[1], np.array(point)
        top = np.array(
            [0.0, 0.0, -1.0 if self._upside_down(arm) else 1.0]
        )  # the side that is up while it stands
        for turn in rest.headings:
            flat = rest.rotation(turn)
            falls = flat @ top  # the way its top goes
            axis = np.cross((0, 0, 1), falls)
            foot = middle - falls * kind.height / 2
            lying = middle - flat @ (0, 0, kind.height / 2) + (0, 0, thick / 2 + 0.001)
            bumps = self.arms.arms[arm].solver.bumps_if_at(thing, lying, flat)
            if bumps:
                in_the_way.update(bumps)
                continue
            standing = foot - falls * thick / 2 + (0, 0, SET_DOWN_GAP + (kind.height if top[2] < 0 else 0.0))
            goal = self._hand_for(arm, standing, self._quarter_back(axis) @ flat, 0.0)
            edge = tuple(map(float, foot + (0, 0, SET_DOWN_GAP)))
            goals.append(replace(goal, tip=Tip(edge, tuple(map(float, axis)))))
        return goals, sorted(in_the_way)

    @staticmethod
    def _quarter_back(axis: np.ndarray) -> np.ndarray:
        """A quarter turn clockwise about a level axis: from lying down to standing up."""
        return np.column_stack([axis * axis[i] - np.cross(axis, e) for i, e in enumerate(np.eye(3))])

    def _already_on(self, spot: str, thing: str) -> list[str]:
        """Objects standing right where this one should go, or nothing if any part of the spot is still free.

        Near misses are left to _choose_grip, which knows the exact shapes and which way round they'd be.
        """
        if L.PLACES[spot].is_container:
            return []
        solver = self.arms.arms[L.ARMS[0]].solver
        solver.see(self.arms.data)
        solver.at(self.arms.data.qpos[solver.qpos])
        kind, others = OBJECTS[thing], [o for o in self.env.object_names if o != thing]
        taken = [
            [o for o in others if solver.is_near(o, point, kind.core)]
            for point in L.release_points(spot, kind.radius, rest_at(thing, spot) is kind.lies)
        ]
        return sorted({o for there in taken for o in there}) if all(taken) else []

    # --- standing up something that lies flat ----------------------------------------------------

    def _lie_of(self, thing: str) -> Lying:
        """Where a book lies, and how far it is turned from straight."""
        length, thick, width = solid_size(thing)
        along = self.env.rotation(thing)[:, 0]
        turn = (np.arctan2(along[1], along[0]) + np.pi / 2) % np.pi - np.pi / 2
        x, y, _ = self.env.middle(thing)
        return Lying(float(x), float(y), float(turn), length, width, thick)

    def _stand_up(self, arms: list[str], thing: str, spot: str, on_tick: OnTick) -> Result | None:
        """If the object lies flat, stand it on edge with whichever of these arms can. None if there is no more to do."""
        if thing not in self.env.object_names or arms[0] not in L.ARMS or not self._lying(thing):
            return None
        if self.holding[arms[0]] == thing:
            return None
        if refused := self._refusal(arms[0], thing, spot):
            return refused
        book, problem = self._lie_of(thing), None
        if abs(np.degrees(book.turn)) > SQUARE:
            turned = f"turned {abs(np.degrees(book.turn)):.0f} degrees"
            return Result(False, f"the {thing} is lying flat and {turned}, too far to push it to the edge")
        if book.thick < THINNEST:
            return Result(False, f"the {thing} is lying flat, and is too thin to stand up by itself")
        if in_the_way := self._in_front_of(thing, book):
            names = " and the ".join(in_the_way)
            return Result(False, f"the {thing} can't be slid to the edge of the table because of the {names}")
        for arm in arms:
            result = self._stand_up_with(arm, thing, on_tick)
            if result is None or self.arms.stopped or not self._lying(thing):
                return result
            problem = problem or result  # it is still flat, so the other arm may as well try
        return problem

    def _in_front_of(self, thing: str, book: Lying) -> list[str]:
        """What a book would bump into on its way to the front edge."""
        solver = self.arms.arms[L.ARMS[0]].solver
        solver.see(self.arms.data)
        origin, rotation = self.env.object_pose(thing)[0], self.env.rotation(thing)
        bumps = set()
        for far in np.arange(0.0, max(book.to_go, 0.0) + 0.02, 0.02):
            bumps.update(solver.bumps_if_at(thing, origin + (far, 0, 0.001), rotation))
        return sorted(bumps)

    def _stand_up_with(self, arm: str, thing: str, on_tick: OnTick) -> Result | None:
        """Returns what went wrong, or None if the book is standing now."""
        no_room = self._make_room(arm, on_tick) or self._opened(arm, on_tick)
        if no_room:
            return no_room
        lying = f"the {thing} is lying flat, and "

        def go(goal: str, plan) -> Result:
            return self.arms.follow(arm, goal, plan, on_tick, target=thing)

        for rise, lean in zip(RISE, PUSH, strict=True):
            if self._lie_of(thing).sticks_out >= AT_LEAST:
                break

            def lean_once_touching(lean=lean) -> None:
                if thing in self.arms.bumps(arm):
                    self.arms.lean_on(arm, thing, lean)
                if on_tick:
                    on_tick()

            pushed = self.arms.follow(
                arm,
                f"the edge with the {thing}",
                lambda planner, q, rise=rise: push(planner, q, self._lie_of(thing), rise),
                lean_once_touching,
                target=thing,
            )
            self.arms.lean_on(arm, None)
            if self.arms.stopped:
                return pushed
            go("above the table", lambda planner, q: planner.back_up(q))
        if self._lie_of(thing).sticks_out < AT_LEAST:
            why = "couldn't be pushed far enough over the edge" if pushed.ok else pushed.reason
            return Result(False, lying + why)

        swing = []

        def way_in(planner, q):
            legs, up = pinch(planner, q, self._lie_of(thing))
            swing.append(up)
            return legs

        there = go(f"the side of the {thing}", way_in)
        if not there.ok:
            return Result(False, lying + there.reason)
        shut = self.arms.grip(arm, shut=True, on_tick=on_tick)
        if not shut.ok:
            return shut
        if thing not in self.arms.pinching(arm):
            self._opened(arm, on_tick)
            return Result(False, lying + f"slipped out of the {arm} hand")
        swung = go(f"standing the {thing} up", lambda planner, q: [swing[0]])
        if self.arms.stopped:
            return swung
        self._opened(arm, on_tick)
        go("above it", lambda planner, q: planner.back_up(q))
        if not self._wait_until_still(thing, on_tick) or not self._standing(thing):
            return Result(False, f"the {thing} was lying flat and fell over again while being stood up")
        # The arm is twisted sideways now, and finds its way to the book again more easily from its resting pose.
        rested = self.arms.go_home(arm, on_tick)
        return None if rested.ok else rested

    def _opened(self, arm: str, on_tick: OnTick) -> Result | None:
        opened = self.arms.grip(arm, shut=False, on_tick=on_tick)
        return None if opened.ok else opened

    # --- picking up -----------------------------------------------------------------------------

    def _pick(self, arm: str, thing: str, on_tick: OnTick) -> Result | None:
        """Returns None if the object is now in the hand, or a Result saying why it isn't."""
        if self.holding[arm] == thing:
            return None
        opened = self.arms.grip(arm, shut=False, on_tick=on_tick)
        if not opened.ok:
            return opened
        where, grip = self.env.object_pose(thing)[0].copy(), self._grip
        place, _ = self._where_to_grip(thing, grip)

        def knocked() -> str | None:
            if np.linalg.norm(self.env.object_pose(thing)[0] - where) > SLIPPED:
                return f"the {thing} was knocked away"
            return None

        reached = self.arms.follow(
            arm,
            f"the {thing}",
            lambda planner, q: planner.to_place(
                q,
                place,
                f"the {thing}",
                grip.height,
                closing=self._closing,
                exact=self._exact,
            ),
            on_tick,
            target=thing,
            watch=knocked,
        )
        if not reached.ok:
            return reached
        closed = self.arms.grip(arm, shut=True, on_tick=on_tick)
        caught = thing in self.arms.pinching(arm)
        if caught:
            self.holding[arm] = thing
            self.arms.arms[arm].solver.carry(thing, self.arms.data)
            self.arms.hold_up(arm, thing)
        if not closed.ok:
            return closed
        return None if caught else Result(False, f"the {arm} hand closed but didn't catch the {thing}")

    def _in_hand(self, arm: str, thing: str) -> bool:
        """Is the object still where it was in the hand when the fingers closed on it?"""
        solver, data = self.arms.arms[arm].solver, self.arms.data
        hand = data.site_xmat[solver.site].reshape(3, 3)
        offset = hand.T @ (data.body(thing).xpos - data.site_xpos[solver.site])
        return bool(np.linalg.norm(offset - solver.held_offset) < SLIPPED)

    def _notice_losses(self) -> None:
        for arm, thing in self.holding.items():
            if thing and not self._in_hand(arm, thing):
                self._forget(arm)

    def _forget(self, arm: str) -> None:
        self.holding[arm] = self.arms.arms[arm].load = None
        self.arms.arms[arm].solver.let_go()

    # --- putting down ---------------------------------------------------------------------------

    def _travel_height(self, goal: Goal) -> float:
        """How high the hand crosses the table while carrying the object."""
        held_at = goal.height - (SET_DOWN_GAP if goal.point[2] == 0 else -INTO_CONTAINER)
        return max(TRAVEL_HEIGHT, CARRY_GAP + held_at)

    def _way_across(self, planner, joints: np.ndarray, spot: str):
        """From picking something up to letting it go."""
        goal, travel = self._goal, self._travel_height(self._goal)
        return planner.to_place(
            joints, goal.point, spot, goal.height, travel, goal.closing, goal.closing is not None, goal.tip
        )

    def _place(self, arm: str, thing: str, spot: str, on_tick: OnTick) -> Result:
        def dropped() -> str | None:
            return None if self._in_hand(arm, thing) else f"the {thing} slipped out of the {arm} hand"

        goal = self._goal
        carried = self.arms.follow(
            arm,
            spot,
            lambda planner, q: self._way_across(planner, q, spot),
            on_tick,
            watch=dropped,
        )
        if not carried.ok:
            if dropped():
                self._forget(arm)
                return carried
            return Result(
                False, f"{carried.reason}; the {arm} hand is still holding the {thing}", carried.error
            )
        opened = self.arms.grip(arm, shut=False, on_tick=on_tick)
        self._forget(arm)
        if not opened.ok:
            return opened
        clear = self.arms.follow(
            arm,
            f"above {spot}",
            lambda planner, q: planner.back_off(q) if goal.tip else planner.up(q),
            on_tick,
            target=thing,
        )
        if not clear.ok:
            return Result(False, f"the {thing} was let go at {spot}, but {clear.reason}")
        if not self._wait_until_still(thing, on_tick):
            return Result(False, f"the {thing} was let go at {spot}, but it is still moving")
        return self._check(thing, spot)

    def _wait_until_still(self, thing: str, on_tick: OnTick) -> bool:
        data, end = self.arms.data, self.arms.data.time + SETTLE_TIME
        dof = self.arms.model.body(thing).dofadr[0]
        while data.time < end:
            if np.abs(data.qvel[dof : dof + 6]).max() < 0.02:
                return True
            self.arms.tick()
            if on_tick:
                on_tick()
        return False

    def spot_of(self, thing: str) -> str | None:
        """The named spot that an object is properly on, if it is on one."""
        self._notice_losses()
        if thing in self.holding.values():
            return None
        return next((spot for spot in L.SPOTS if self._check(thing, spot).ok), None)

    def posture(self, thing: str) -> str | None:
        """How an object rests, if that is worth telling: upright is normal, except for things that can lie flat."""
        if self._lying(thing):
            return "lying flat"
        if not self._standing(thing):
            return "fallen over"
        return "standing on its edge" if OBJECTS[thing].lies else None

    def _at(self, spot: str) -> str:
        return f"in the {spot}" if L.PLACES[spot].is_container else f"on {spot}"

    def _check(self, thing: str, spot: str) -> Result:
        """Look at where the object really is and compare that with where it should be."""
        position, middle, rest = self.env.object_pose(thing)[0], self.env.middle(thing), rest_at(thing, spot)
        lying = rest is not None and rest is OBJECTS[thing].lies
        error = L.off_by(spot, middle, OBJECTS[thing].radius, lying)
        if L.PLACES[spot].is_container:
            if L.is_inside(spot, position):
                return Result(True, f"the {thing} is {self._at(spot)}")  # anywhere inside will do
            return Result(False, f"the {thing} missed the {spot}", error)
        if position[2] < -0.05:
            return Result(False, f"the {thing} fell off the table", error)
        lean, turned = rest.misses(self.env.rotation(thing))
        if lean > UPRIGHT:
            what = "isn't lying flat with the right side up" if lying else "fell over"
            return Result(False, f"the {thing} {what} near {spot}", error)
        if error > ON_SPOT or abs(self.env.bottom(thing)) > 0.01:
            return Result(False, f"the {thing} ended up {error * 100:.1f} cm away from {spot}", error)
        if turned > rest.within:
            return Result(
                False, f"the {thing} is on {spot} but turned {turned:.0f} degrees the wrong way", error
            )
        return Result(True, f"the {thing} is {self._at(spot)}", error)
