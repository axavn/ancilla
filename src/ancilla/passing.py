"""Handing something long and thin from one hand to the other, in mid-air over the middle of the table.

The giving hand holds a fork, knife or pen out level, with the free end towards the other arm. That hand comes down on the
free end and closes. Only when it feels the thing between its fingers does the first one let go and draw back.
"""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import product

import numpy as np

from .arms import Result
from .grips import grips, solid_size
from .objects import OBJECTS, is_book
from .paths import NoPath, Planner
from .reach import JOINT_MARGIN, turn_about

UP = np.array([0.0, 0.0, 1.0])
WHERE = tuple(product((0.16, 0.08, 0.24), (0.0, -0.08, 0.08), (0.30, 0.36)))  # where the thing is handed over
ANGLES = (60, -60, 40, -40, 20, -20, 0)  # degrees off straight across. At an angle the wrist has more room
HIGHER = (
    0.003  # held this far above its middle, or the fingertips would touch the table before the thing does
)
APART = 0.045  # the two hands hold it at least this far from each other
FROM_END = (0.030, 0.045, 0.060)  # how far from the free end the other hand takes hold
ABOVE = 0.10  # it starts this far above
TURN_STEP = np.radians(6)
MOST_STEP = np.radians(20)  # for one joint in one such step
TRIES = 3  # arm shapes to try for each way of holding it

OnTick = Callable[[], None] | None


@dataclass(frozen=True)
class Offer:
    """How the thing is held out, and how the other hand takes it."""

    way: list  # how the giver gets there
    point: np.ndarray  # where the other hand takes hold of it, seen from the thing
    hold: np.ndarray  # and how that hand is turned


class Passing:
    """Mover asks this when the arm that has something can't get it where it should go."""

    def __init__(self, mover):
        self.mover, self.arms, self.eyes = mover, mover.arms, mover.eyes
        self._reaching: str | None = (
            None  # the hand that is on its way to the thing, or has just closed on it
        )
        self._thing = ""
        self._held_out: tuple[str, np.ndarray] | None = None  # the giving hand, and how it turned level

    @staticmethod
    def suits(thing: str) -> bool:
        return OBJECTS[thing].flat and not is_book(thing) and bool(grips(thing))

    def pass_on(self, giver: str, taker: str, thing: str, spot: str, on_tick: OnTick) -> Result | None:
        """From one hand to the other, which then has to take it to that spot. None if the other hand has it now."""
        if problem := self.mover.make_room(giver, on_tick):  # the taker goes home
            return problem
        opened = self.arms.grip(taker, shut=False, on_tick=on_tick)
        if not opened.ok:
            return opened
        offer = self._offer(giver, taker, thing, spot)
        if offer is None:
            return Result(False, f"the {thing} can't be handed over in the air from here")
        self._thing, self._held_out = thing, (giver, offer.way[-1])
        held_out = self.arms.follow(giver, "the other hand", lambda planner, q: offer.way, on_tick)
        if not held_out.ok:
            if not self.arms.stopped:
                self.step_away(on_tick)
            return held_out
        self._reaching = taker
        reached = self.arms.follow(
            taker,
            f"the {thing}",
            lambda planner, q: self._way_in(planner, q, thing, offer),
            on_tick,
            target=thing,
        )
        if reached.ok:
            reached = self.arms.grip(taker, shut=True, on_tick=on_tick)
        if self.arms.stopped:
            return reached
        if not reached.ok or thing not in self.arms.pinching(taker):
            self.step_away(on_tick)
            why = (
                reached.reason if not reached.ok else f"the {taker} hand closed but didn't catch the {thing}"
            )
            return Result(False, why)
        opened = self.arms.grip(giver, shut=False, on_tick=on_tick)
        self._reaching = self._held_out = None
        self.mover._forget(giver)
        self.mover._now_holding(taker, thing)
        if not opened.ok:
            return opened
        away = self.arms.follow(
            giver, "clear of it", lambda planner, q: planner.back_off(q), on_tick, target=thing
        )
        if self.arms.stopped:
            return away
        rested = self.arms.go_home(giver, on_tick)
        if not rested.ok:
            return rested
        if thing not in self.arms.pinching(taker):
            self.mover._forget(taker)
            return Result(False, f"the {thing} fell when it was handed over")
        return None

    def step_away(self, on_tick: OnTick) -> Result | None:
        """After a miss or a stop: the hand that reached for it goes home, and the other one turns down again with it."""
        if taker := self._reaching:
            opened = self.arms.grip(taker, shut=False, on_tick=on_tick)
            if not opened.ok:
                return opened
            self.arms.follow(
                taker, "clear of it", lambda planner, q: planner.back_up(q), on_tick, target=self._thing
            )
            rested = self.arms.go_home(taker, on_tick)
            if not rested.ok:
                return rested
            self._reaching = None
        if self._held_out:
            giver, path = self._held_out

            def back(planner: Planner, q: np.ndarray) -> list:
                off = np.abs(path - q).max(axis=1)
                nearest = int(off.argmin())
                if off[nearest] > MOST_STEP:  # it was still on its way there, upright
                    return []
                return [np.array([q, *path[max(nearest - 1, 0) :: -1]])]

            turned = self.arms.follow(giver, "upright again", back, on_tick, target=self._thing)
            if not turned.ok:
                return turned
            self._held_out = None
        return None

    # --- planning -------------------------------------------------------------------------------

    def _offer(self, giver: str, taker: str, thing: str, spot: str) -> Offer | None:
        """The first way of holding it out that both arms can get to, and that lets the taker put it down where it should go."""
        ours, theirs, kind = self.arms.arms[giver], self.arms.arms[taker], OBJECTS[thing]
        solver = ours.solver
        solver.see(self.eyes.data)
        turn, offset = solver.held_turn.copy(), solver.held_offset.copy()
        held_at = float((-turn.T @ offset)[2])  # how far along the thing the giver holds it
        end, along = (kind.height, UP) if held_at < kind.height / 2 else (0.0, -UP)
        ways = list(self._ways_to_take(taker, thing, spot, held_at, end, along))
        begin = self.arms.data.qpos[ours.qpos].copy()
        straight = 1.0 if taker == "right" else -1.0
        for angle, place in product(np.radians(ANGLES), WHERE):
            outwards = np.array([np.sin(angle), straight * np.cos(angle), 0.0])
            for side, point, hold in ways:
                level = np.column_stack([outwards, UP, np.cross(outwards, UP)])
                body = level @ np.column_stack([along, side, np.cross(along, side)]).T
                hand = body @ turn.T
                origin = np.array(place) - body @ (0, 0, kind.height / 2)
                poses = solver.solutions(origin - hand @ offset, hand, exact=True)
                for pose in sorted(poses, key=lambda pose: -pose.margin)[:TRIES]:
                    turned_out = self._turned_out(
                        solver, pose.joints, body, turn, offset, np.array(place), thing
                    )
                    if turned_out is None or not self._reaches(
                        theirs, pose.joints, thing, origin, body, point, hold
                    ):
                        continue
                    solver.see(self.eyes.data)
                    try:
                        across = ours.planner.cross(begin, turned_out[0], "the other hand")
                    except NoPath:
                        continue
                    return Offer([*across, turned_out], point, hold)
        return None

    def _ways_to_take(self, taker: str, thing: str, spot: str, held_at: float, end: float, along):
        """Which side is up, where the other hand takes hold, and how that hand is turned, seen from the thing.

        Only those from which it can be put down at the spot. Half a turn further round, the wrist may not get there.
        """
        kind, solver = OBJECTS[thing], self.arms.arms[taker].solver
        solver.see(self.eyes.data, target=thing)
        up = np.array(kind.lies.up, float)
        for side in (
            (up, -up) if kind.lies.either_edge else (up,)
        ):  # the wrong way up, it would land face down
            for far, half in product(FROM_END, (1.0, -1.0)):
                height = end - along[2] * far
                if abs(height - held_at) < APART:
                    continue
                closing = half * np.cross(side, along)
                hold = np.column_stack([closing, np.cross(-side, closing), -side])
                with solver.imagine_carrying(thing, UP * height + side * HIGHER, hold, solid_size(thing)[0]):
                    try:
                        self.mover._find_room(taker, thing, spot)
                    except NoPath:
                        continue
                yield side, UP * height + side * HIGHER, hold

    def _turned_out(self, solver, joints, body, turn, offset, place, thing: str) -> np.ndarray | None:
        """From hanging down to held out level, turning about the middle of the thing. A hand crosses the table upright."""
        points = (body @ turn.T)[:, 2]
        whole, axis = np.arccos(np.clip(-points[2], -1, 1)), np.cross(points, -UP)
        if whole < TURN_STEP:
            return np.array([joints, joints])
        axis, path = axis / np.linalg.norm(axis), [joints]
        for angle in np.linspace(0, whole, int(np.ceil(whole / TURN_STEP)) + 1)[1:]:
            now = turn_about(axis, angle) @ body
            hand = now @ turn.T
            origin = place - now @ (0, 0, OBJECTS[thing].height / 2)
            pose = solver.solve(path[-1], origin - hand @ offset, hand, exact=True)
            if (
                pose is None
                or pose.margin < JOINT_MARGIN
                or np.abs(pose.joints - path[-1]).max() > MOST_STEP
                or solver.touching()
            ):
                return None
            path.append(pose.joints)
        return np.array(path[::-1])

    def _reaches(self, theirs, giving, thing, origin, body, point, hold) -> bool:
        with self.eyes.imagine(thing, origin, body):
            theirs.solver.see(self.eyes.data, target=thing)
        theirs.solver.data.qpos[theirs.solver.other_arm[0]] = giving
        return self._down(theirs.solver, origin + body @ point, body @ hold) is not None

    @staticmethod
    def _down(solver, point: np.ndarray, hand: np.ndarray) -> np.ndarray | None:
        """From above onto this point, with the fingers on either side of the thing."""
        poses = solver.solutions(point, hand, exact=True)
        for pose in sorted(poses, key=lambda pose: -pose.margin)[:TRIES]:
            turned = solver.at(pose.joints)[1]
            path = solver.straight_line(pose, point, point + UP * ABOVE, turned, steps=8)
            if path is not None:
                return np.array([step.joints for step in path[::-1]])
        return None

    def _way_in(self, planner, joints: np.ndarray, thing: str, offer: Offer) -> list:
        """Over to above the free end, and down onto it, from where the thing really is now."""
        origin, body = self.eyes.object_pose(thing)[0], self.eyes.rotation(thing)
        down = self._down(planner.solver, origin + body @ offer.point, body @ offer.hold)
        if down is None:
            raise NoPath(f"the {planner.arm} arm can't get to the {thing} in the other hand")
        return [*planner.cross(joints, down[0], f"the {thing}"), down]
