"""Moves one object to one spot with one arm, checking after each stage that it really worked.

The checks look at the simulated world, never at the plan: did both fingers end up on the object, is it
still in the hand, is it standing on the spot afterwards? Every failure comes back as a plain sentence,
which is what the language model will read to decide what to do next.
"""

from collections.abc import Callable

import numpy as np

from . import layout as L
from .arms import Arms, Result
from .objects import OBJECTS
from .paths import TRAVEL_HEIGHT, Closing, NoPath
from .scene import HOME, TableScene

ON_SPOT = 0.02  # an object counts as placed if its middle is within 2 cm of the spot...
UPRIGHT = 10.0  # ...and it leans less than this many degrees
SLIPPED = 0.02  # an object that shifts this far in the hand is no longer held properly
SET_DOWN_GAP = 0.002  # let go this far above the surface
INTO_CONTAINER = 0.05  # lower the object this far below the rim before letting go
CARRY_GAP = 0.24  # while crossing, the bottom of a carried object is this high, above the 20 cm bin
SETTLE_TIME = 2.0

OnTick = Callable[[], None] | None
Point = tuple[float, float, float]


class Mover:
    def __init__(self, env: TableScene):
        self.env, self.arms = env, Arms(env)
        self.holding: dict[str, str | None] = dict.fromkeys(L.ARMS)
        self._closing: Closing = None  # the grip chosen for the object about to be picked up...
        self._goal: Point = (0.0, 0.0, 0.0)  # ...and where exactly it will be let go

    def move(self, arm: str, thing: str, spot: str, on_tick: OnTick = None) -> Result:
        """Pick an object up, put it on a spot, and check that it is there."""
        began = self.arms.data.time
        result = (
            self._refused(arm, thing, spot, on_tick)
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
        problem = None
        for arm in arms:
            refused = self._refused(arm, thing, spot, on_tick)
            if refused is None:
                return self.move(arm, thing, spot, on_tick)
            if refused.ok or self.arms.stopped:
                return refused
            problem = problem or refused
        for giver in arms:
            taker = next(arm for arm in L.ARMS if arm != giver)
            if self.holding[taker]:
                continue
            no_way_in = [self._no_way_in(taker, thing, spot, c) for c in OBJECTS[thing].grasp.choices]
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
        if thing not in self.env.object_names:
            return Result(False, f"there is no {thing} on the table")
        if OBJECTS[thing].grasp is None:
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
        if not held and self.env.object_pose(thing)[1] > UPRIGHT:
            return Result(False, f"the {thing} has fallen over, and I can only pick it up standing")
        taken = self._already_on(spot, thing)
        if taken:
            return Result(False, f"{spot} is already taken by the {' and the '.join(taken)}")
        return None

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
        grasp, turn = OBJECTS[thing].grasp, self.env.object_turn(thing)
        if self.holding[arm]:
            solver.see(self.arms.data)
            try:
                self._goal = self._find_room(arm, thing, spot)
            except NoPath as no_way:
                return Result(False, f"{no_way}; the {arm} hand is still holding the {thing}")
            return None
        problem = None
        for across in grasp.choices:
            closing = None if across is None else (float(across + turn),)
            solver.see(self.arms.data, target=thing)
            try:
                planner.way_down(
                    self.env.object_pose(thing)[0], f"the {thing}", grasp.height, closing=closing
                )
            except NoPath as no_way:
                problem = problem or str(no_way)
                continue
            no_way_in = self._no_way_in(arm, thing, spot, across)
            if no_way_in is None:
                self._closing = closing
                return None
            problem = no_way_in  # more use to know than which grips were impossible
        return Result(False, problem)

    def _no_way_in(self, arm: str, thing: str, spot: str, across: float | None) -> str | None:
        """Why an empty hand couldn't put the object on the spot if it held it like this, or None if it could."""
        solver = self.arms.arms[arm].solver
        solver.see(self.arms.data, target=thing)
        grasp = OBJECTS[thing].grasp
        solver.imagine_carrying(thing, grasp.height, grasp.width, across or 0.0)
        try:
            self._goal = self._find_room(arm, thing, spot)
        except NoPath as no_way:
            return str(no_way)
        finally:
            solver.let_go()
        return None

    def _find_room(self, arm: str, thing: str, spot: str) -> Point:
        """Where exactly to let go, for a hand that holds the object or is imagined to. Emptiest place first."""
        inside = [
            position
            for position in (self.env.object_pose(o)[0] for o in self.env.object_names if o != thing)
            if L.PLACES[spot].is_container and L.is_inside(spot, position)
        ]

        def crowding(point: Point) -> float:
            return -min((np.hypot(*(position - point)[:2]) for position in inside), default=0.0)

        problem = None
        for point in sorted(L.release_points(spot), key=crowding):
            try:
                self.arms.arms[arm].planner.way_down(
                    point, spot, self._release_height(thing, spot), self._travel_height(thing)
                )
                return point
            except NoPath as no_way:
                problem = problem or no_way
        if inside and problem.blockers:
            raise NoPath(f"there is no room left in the {spot} for the {thing}", problem.blockers)
        raise problem

    def _already_on(self, spot: str, thing: str) -> list[str]:
        """Objects standing right where this one should go. The tub and the bin have room for several.

        Near misses are left to _choose_grip, which knows the exact shapes and which way round they'd be.
        """
        if L.PLACES[spot].is_container:
            return []
        solver = self.arms.arms[L.ARMS[0]].solver
        solver.see(self.arms.data)
        solver.at(self.arms.data.qpos[solver.qpos])
        radius, goal = OBJECTS[thing].core, L.PLACES[spot].position
        return [o for o in self.env.object_names if o != thing and solver.is_near(o, goal, radius)]

    # --- picking up -----------------------------------------------------------------------------

    def _pick(self, arm: str, thing: str, on_tick: OnTick) -> Result | None:
        """Returns None if the object is now in the hand, or a Result saying why it isn't."""
        if self.holding[arm] == thing:
            return None
        opened = self.arms.grip(arm, shut=False, on_tick=on_tick)
        if not opened.ok:
            return opened
        where = self.env.object_pose(thing)[0].copy()

        def knocked() -> str | None:
            if np.linalg.norm(self.env.object_pose(thing)[0] - where) > SLIPPED:
                return f"the {thing} was knocked away"
            return None

        reached = self.arms.follow(
            arm,
            f"the {thing}",
            lambda planner, q: planner.to_place(
                q, where, f"the {thing}", OBJECTS[thing].grasp.height, closing=self._closing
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

    def _release_height(self, thing: str, spot: str) -> float:
        """How far above the spot the hand is when it lets go."""
        return OBJECTS[thing].grasp.height + (
            -INTO_CONTAINER if L.PLACES[spot].is_container else SET_DOWN_GAP
        )

    def _travel_height(self, thing: str) -> float:
        """How high the hand crosses the table while carrying the object."""
        return max(TRAVEL_HEIGHT, CARRY_GAP + OBJECTS[thing].grasp.height)

    def _place(self, arm: str, thing: str, spot: str, on_tick: OnTick) -> Result:
        def dropped() -> str | None:
            return None if self._in_hand(arm, thing) else f"the {thing} slipped out of the {arm} hand"

        height = self._release_height(thing, spot)
        travel = self._travel_height(thing)
        carried = self.arms.follow(
            arm,
            spot,
            lambda planner, q: planner.to_place(q, self._goal, spot, height, travel),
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
            arm, f"above {spot}", lambda planner, q: planner.up(q), on_tick, target=thing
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

    def _at(self, spot: str) -> str:
        return f"in the {spot}" if L.PLACES[spot].is_container else f"on {spot}"

    def _check(self, thing: str, spot: str) -> Result:
        """Look at where the object really is and compare that with where it should be."""
        position, lean = self.env.object_pose(thing)
        goal = np.array(L.PLACES[spot].position)
        error = float(np.linalg.norm((position - goal)[:2]))
        if L.PLACES[spot].is_container:
            if L.is_inside(spot, position):
                return Result(True, f"the {thing} is {self._at(spot)}")  # anywhere inside will do
            return Result(False, f"the {thing} missed the {spot}", error)
        if position[2] < -0.05:
            return Result(False, f"the {thing} fell off the table", error)
        if lean > UPRIGHT:
            return Result(False, f"the {thing} fell over near {spot}", error)
        if error > ON_SPOT or abs(position[2]) > 0.01:
            return Result(False, f"the {thing} ended up {error * 100:.1f} cm away from {spot}", error)
        return Result(True, f"the {thing} is {self._at(spot)}", error)
