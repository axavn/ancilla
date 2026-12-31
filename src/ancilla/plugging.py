"""Plugging the charger into the power strip, and pulling it out again.

The pins have 1.5 mm to spare, and the arms see things about 4 mm wrong, so looking isn't enough. But the fingers close on
both sides of the plug, and then the arm knows from its own joints where the pins are from left to right, and how they are
turned. How far the pins still are from the socket doesn't matter: the hand pushes until the strip glows or it can't go on.
"""

from collections.abc import Callable
from contextlib import contextmanager

import numpy as np

from . import layout as L
from .arms import Result
from .paths import Legs, NoPath, Planner

ARM = L.PLACES[L.AT_SOCKET].arms[0]
BEFORE = 0.012  # line the pins up this far in front of the socket. How far that is, is only seen, so it may be 1 cm off
STEP = 0.004  # and then push them in this much at a time
MOST_STEPS = 11
STUCK = 0.0012  # if the hand moves less than this in a step, something is holding it back
OUT = 0.012  # after pulling it out, the pins are this far from the socket
# If the pins hit the edge of a hole, try again this much to the side, and higher (metres).
FEEL_AROUND = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
APART = 0.0012

OnTick = Callable[[], None] | None


class Plugging:
    """Mover asks this whenever the charger has to go somewhere, or something has to go to the power strip."""

    def __init__(self, mover):
        self.mover, self.arms, self.eyes = mover, mover.arms, mover.eyes

    def move(self, thing: str, spot: str, on_tick: OnTick = None) -> Result | None:
        """Plug it in, or pull it out if it is plugged in. None if the rest is an ordinary move."""
        if spot != L.POWER:
            in_socket = thing == L.CHARGER and self._how_far() < L.PINS + BEFORE / 2
            return self._unplug(spot, on_tick) if in_socket else None
        if thing != L.CHARGER:
            return Result(False, f"the {thing} has no plug, so it can't go in the power strip")
        if thing not in self.eyes.object_names:
            return Result(False, f"there is no {thing} on the table")
        if self.eyes.plugged_in and self.mover.holding[ARM] is None:
            return Result(True, f"the {thing} is plugged in")
        return self._bring_it(on_tick) or self._take(on_tick) or self._plug_in(on_tick)

    def _how_far(self) -> float:
        """How far the plug is from the strip, or a lot if it isn't in front of the socket at all."""
        if L.CHARGER not in self.eyes.object_names:
            return 1.0
        x, y, z = self.eyes.object_pose(L.CHARGER)[0]
        return x - L.STRIP_FACE - L.PLUG if abs(y - L.SOCKET[0]) < 0.01 and z < 0.02 else 1.0

    # --- before and after -----------------------------------------------------------------------

    def _bring_it(self, on_tick: OnTick) -> Result | None:
        """Get it in front of the socket with the pins ahead, unless it is already. None once it is there, or in the hand."""
        mover, thing = self.mover, L.CHARGER
        if mover.holding[ARM] == thing and self._how_far() < 0.08:
            return None  # stopped on the way in
        if mover._check(thing, L.AT_SOCKET).ok and thing not in mover.holding.values():
            return mover.needs_free(ARM, "that") or mover.make_room(ARM, on_tick)
        near = sorted(L.ARMS, key=lambda arm: arm != ARM and mover.holding[arm] != thing)
        brought = mover._carry(near, thing, L.AT_SOCKET, on_tick)
        return None if brought.ok else brought

    def _take(self, on_tick: OnTick) -> Result | None:
        """Take hold of it by its sides, seen from the socket. None once it is in the hand."""
        mover, thing = self.mover, L.CHARGER
        if mover.holding[ARM] == thing:
            return None
        self.eyes.look(thing)
        solver, planner = self.arms.arms[ARM].solver, self.arms.arms[ARM].planner
        problem = None
        for grip in mover._grips(thing, L.AT_SOCKET):
            place, closing = mover._where_to_grip(thing, grip)
            if closing is None or abs(np.sin(closing[0])) < 0.8:  # only from the sides
                continue
            solver.see(self.eyes.data, target=thing)
            try:
                planner.way_down(place, f"the {thing}", grip.height, closing=closing, exact=False)
            except NoPath as no_way:
                problem = Result(False, str(no_way))
                continue
            mover._grip, mover._closing, mover._exact = grip, closing, False
            return mover._pick(ARM, thing, on_tick)
        return problem or Result(False, f"the {thing} can't be held by its sides there")

    # --- pushing and pulling --------------------------------------------------------------------

    @contextmanager
    def _touching_the_strip(self, planner: Planner):
        """The pins are meant to go into the strip, so for now that isn't something to stay clear of."""
        solver = planner.solver
        solver.ignored |= np.isin(solver.owner, (L.POWER, L.CHARGER))
        yield solver

    def _to(self, *places: tuple[float, float, float]) -> Callable[[Planner, np.ndarray], Legs]:
        """A plan that moves the charger in the hand through these places in a straight line, pins straight ahead."""

        def plan(planner: Planner, q: np.ndarray) -> Legs:
            with self._touching_the_strip(planner) as solver:
                at, rotation = solver.at(q)
                (x, y, z), turn = self.eyes.object_pose(L.CHARGER)[0], self.eyes.object_turn(L.CHARGER)
                askew = np.pi - turn
                c, s = np.cos(askew), np.sin(askew)
                straight, path = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), [q]
                for place in places:
                    target = np.array(place) + straight @ (at - (x, y, z))
                    pose = solver.solve(path[-1], target, straight @ rotation)
                    if pose is None or np.abs(pose.joints - path[-1]).max() > np.radians(25):
                        raise NoPath(f"the {ARM} arm can't move the {L.CHARGER} straight into the socket")
                    if hits := {name for pair in solver.touching() for name in pair} - {L.CHARGER}:
                        others = sorted(name for name in hits if "/" not in name)
                        raise NoPath(
                            f"the hand has no room there because of the {' and the '.join(others)}", others
                        )
                    path.append(pose.joints)
            return [np.array(path)]

        return plan

    def _plug_in(self, on_tick: OnTick) -> Result:
        thing, lift = L.CHARGER, L.SOCKET[1] - self._pin_height()
        in_front = L.STRIP_FACE + L.PLUG + L.PINS + BEFORE
        for aside, higher in FEEL_AROUND:
            y, z = L.SOCKET[0] + aside * APART, lift + higher * APART
            x = max(float(self.eyes.object_pose(thing)[0][0]), in_front)
            lined_up = self.arms.follow(
                ARM, "the socket", self._to((x, y, z), (in_front, y, z)), on_tick, target=thing
            )
            if not lined_up.ok:
                return self._failed(lined_up.reason, on_tick)
            for _ in range(MOST_STEPS):
                before = self.arms.hand(ARM)[0]
                pushed = self.arms.follow(
                    ARM, "the socket", self._further(-STEP, y, z), on_tick, target=thing
                )
                if self.arms.stopped:
                    return pushed
                if self.mover.holding[ARM] != thing or thing not in self.arms.pinching(ARM):
                    self.mover._notice_losses()
                    return Result(False, f"the {thing} slipped out of the hand at the socket")
                if self.eyes.plugged_in or not pushed.ok or before - self.arms.hand(ARM)[0] < STUCK:
                    break
            if self.eyes.plugged_in:  # and then all the way
                self.arms.follow(ARM, "the socket", self._further(-STEP, y, z), on_tick, target=thing)
                return pushed if self.arms.stopped else self._let_go(on_tick)
            back = self.arms.follow(ARM, "the socket", self._further(3 * STEP, y, z), on_tick, target=thing)
            if self.arms.stopped:
                return back
        return self._failed("the pins didn't go into the socket", on_tick)

    def _further(self, far: float, y: float, z: float) -> Callable[[Planner, np.ndarray], Legs]:
        """This far on from wherever it is now, along the line of the socket."""
        return lambda planner, q: self._to((float(self.eyes.object_pose(L.CHARGER)[0][0]) + far, y, z))(
            planner, q
        )

    @staticmethod
    def _pin_height() -> float:
        return 0.014  # the middle of the pins, above the underside of the charger

    def _let_go(self, on_tick: OnTick) -> Result:
        thing = L.CHARGER
        opened = self.arms.grip(ARM, shut=False, on_tick=on_tick)
        if not opened.ok:
            return opened
        self.mover._forget(ARM)
        self.eyes.look(thing)
        self.arms.follow(
            ARM, "above the socket", lambda planner, q: planner.back_up(q), on_tick, target=thing
        )
        home = self.arms.go_home(ARM, on_tick)
        if self.arms.stopped:
            return home
        if self.eyes.plugged_in:
            return Result(True, f"the {thing} is plugged in")
        return Result(False, f"the {thing} came out of the socket again")

    def _failed(self, why: str, on_tick: OnTick) -> Result:
        """Set it down where it is, clear of the socket, and say why."""
        if self.arms.stopped:
            return Result(False, f"{why}; the {ARM} hand is still holding the {L.CHARGER}")
        self._pull(on_tick)
        self._let_go(on_tick)
        return Result(False, f"the {L.CHARGER} isn't plugged in: {why}")

    def _pull(self, on_tick: OnTick) -> Result:
        """Straight back out of the socket, and down onto the table."""
        x, y, z = self.eyes.object_pose(L.CHARGER)[0]
        out = max(L.STRIP_FACE + L.PLUG + L.PINS + OUT, float(x))
        return self.arms.follow(
            ARM,
            "the place in front of the socket",
            self._to(
                *((float(x + (out - x) * part), float(y), float(z)) for part in np.linspace(0, 1, 9)[1:])
            ),
            on_tick,
            target=L.CHARGER,
        )

    def _unplug(self, spot: str, on_tick: OnTick) -> Result | None:
        """Pull it out. None once that is done, and it is in the hand on its way to somewhere else."""
        mover, thing = self.mover, L.CHARGER
        if mover.holding[ARM] != thing:
            refused = mover._refusal(ARM, thing, spot) or mover.make_room(ARM, on_tick)
            if refused := refused or self._take(on_tick):
                return refused
        pulled = self._pull(on_tick)
        if not pulled.ok:
            return Result(False, f"{pulled.reason}; the {ARM} hand is still holding the {thing}")
        mover._now_holding(ARM, thing)
        return None
