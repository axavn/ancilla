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
from .paths import TRAVEL_HEIGHT, NoPath
from .scene import HOME, TableScene

ON_SPOT = 0.02  # an object counts as placed if its middle is within 2 cm of the spot...
UPRIGHT = 10.0  # ...and it leans less than this many degrees
SLIPPED = 0.02  # an object that shifts this far in the hand is no longer held properly
SET_DOWN_GAP = 0.002  # let go this far above the surface
INTO_CONTAINER = 0.05  # lower the object this far below the rim before letting go
CARRY_GAP = 0.24  # while crossing, the bottom of a carried object is this high, above the 20 cm bin
SETTLE_TIME = 2.0

OnTick = Callable[[], None] | None


class Mover:
    def __init__(self, env: TableScene):
        self.env, self.arms = env, Arms(env)
        self.holding: dict[str, str | None] = dict.fromkeys(L.ARMS)

    def move(self, arm: str, thing: str, spot: str, on_tick: OnTick = None) -> Result:
        """Pick an object up, put it on a spot, and check that it is there."""
        began = self.arms.data.time
        result = (
            self._refusal(arm, thing, spot)
            or self._make_room(arm, on_tick)
            or self._out_of_reach(arm, thing, spot)
            or self._pick(arm, thing, on_tick)
            or self._place(arm, thing, spot, on_tick)
        )
        return Result(result.ok, result.reason, result.error, self.arms.data.time - began)

    # --- before starting ------------------------------------------------------------------------

    def _refusal(self, arm: str, thing: str, spot: str) -> Result | None:
        """Everything that is wrong with the request itself, found before anything moves."""
        if arm not in L.ARMS:
            return Result(False, f"there is no {arm} arm")
        if spot not in L.SPOTS:
            return Result(False, f"there is no spot called {spot}")
        if thing not in self.env.object_names:
            return Result(False, f"there is no {thing} on the table")
        if OBJECTS[thing].grasp is None:
            return Result(False, f"I don't know how to pick up the {thing} yet")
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

    def _out_of_reach(self, arm: str, thing: str, spot: str) -> Result | None:
        """Make sure the arm can get to the spot before it picks anything up."""
        if self.holding[arm]:
            return None
        solver, planner = self.arms.arms[arm].solver, self.arms.arms[arm].planner
        solver.see(self.arms.data, target=thing)
        solver.ignored |= solver.target  # it won't be in its old place by then
        try:
            planner.way_down(L.SPOTS[spot].position, spot, self._release_height(thing, spot))
        except NoPath as problem:
            return Result(False, str(problem))
        return None

    def _already_on(self, spot: str, thing: str) -> list[str]:
        """Objects standing where this one should go. The tub and the bin have room for several."""
        if L.SPOTS[spot].is_container:
            return []
        solver = self.arms.arms[L.ARMS[0]].solver
        solver.see(self.arms.data)
        solver.at(self.arms.data.qpos[solver.qpos])
        radius, goal = OBJECTS[thing].radius, L.SPOTS[spot].position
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
            lambda planner, q: planner.to_place(q, where, f"the {thing}", OBJECTS[thing].grasp),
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
        self.holding[arm] = None
        self.arms.arms[arm].solver.let_go()

    # --- putting down ---------------------------------------------------------------------------

    def _release_height(self, thing: str, spot: str) -> float:
        """How far above the spot the hand is when it lets go."""
        return OBJECTS[thing].grasp + (-INTO_CONTAINER if L.SPOTS[spot].is_container else SET_DOWN_GAP)

    def _place(self, arm: str, thing: str, spot: str, on_tick: OnTick) -> Result:
        def dropped() -> str | None:
            return None if self._in_hand(arm, thing) else f"the {thing} slipped out of the {arm} hand"

        height = self._release_height(thing, spot)
        travel = max(TRAVEL_HEIGHT, CARRY_GAP + OBJECTS[thing].grasp)
        carried = self.arms.follow(
            arm,
            spot,
            lambda planner, q: planner.to_place(q, L.SPOTS[spot].position, spot, height, travel),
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
        return f"in the {spot}" if L.SPOTS[spot].is_container else f"on {spot}"

    def _check(self, thing: str, spot: str) -> Result:
        """Look at where the object really is and compare that with where it should be."""
        position, lean = self.env.object_pose(thing)
        goal = np.array(L.SPOTS[spot].position)
        error = float(np.linalg.norm((position - goal)[:2]))
        if L.SPOTS[spot].is_container:
            if L.is_inside(spot, position):
                return Result(True, f"the {thing} is {self._at(spot)}", error)
            return Result(False, f"the {thing} missed the {spot}", error)
        if position[2] < -0.05:
            return Result(False, f"the {thing} fell off the table", error)
        if lean > UPRIGHT:
            return Result(False, f"the {thing} fell over near {spot}", error)
        if error > ON_SPOT or abs(position[2]) > 0.01:
            return Result(False, f"the {thing} ended up {error * 100:.1f} cm away from {spot}", error)
        return Result(True, f"the {thing} is {self._at(spot)}", error)
