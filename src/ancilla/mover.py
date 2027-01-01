"""Moves one object to one spot with one arm, checking after each stage that it really worked.

Where it matters, an object also ends up facing the right way, which `Rest` in objects.py describes. How it is
gripped decides how it can be put down, so both are worked out together before anything moves.

The checks look at the simulated world, never at the plan: did both fingers end up on the object, is it
still in the hand, is it on the spot the right way up and the right way round afterwards? Every failure comes back as a plain sentence,
which is what the language model will read to decide what to do next.
"""

import copy
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from . import layout as L
from .arms import Arms, Result
from .both_hands import LAPTOP, BothHands
from .eyes import Eyes
from .flat import (
    PUSH,
    RISE,
    Lying,
    Shove,
    push,
)
from .grips import Grip, grips, level_grip, lowest, solid_size
from .measuring import Measuring
from .objects import OBJECTS, ON_TOP, STICKS_OUT, Rest, is_book, lies_there, rest_at
from .passing import Passing
from .paths import TRAVEL_HEIGHT, Closing, Legs, NoPath
from .plugging import Plugging
from .reach import Tip, hand_down, stands_in
from .scene import HOME, TableScene
from .stacking import Stacking
from .tilting import TiltUp
from .traffic import Sweep
from .upright import HOLDS, OnEdge, Swing, reach_for, swings

ON_SPOT = 0.02  # an object counts as placed if its middle is within 2 cm of the spot...
UPRIGHT = 10.0  # ...and it leans less than this many degrees
LEANING = 45.0  # something that leans less than this hasn't fallen over
TOO_FAR_APART = 0.003  # the fingers, if there is another fork between them. One is 6 mm thick
UPRIGHT_IN_CUP = 25.0  # cutlery and pens lean on the rim, and the last one in a cup up to 23 degrees
ON_TABLE = 0.005  # something this low hasn't been lifted yet
TILTED = np.radians(0.5)  # turned this much in the hand, likewise
CREPT = 0.003  # moved this far in the hand, it is worth working out again where to put it down
SLIPPED = 0.02  # an object that shifts this far in the hand is no longer held properly
SET_DOWN_GAP = 0.002  # let go this far above the surface
INTO_CONTAINER = 0.05  # lower the object this far below the rim before letting go
OVER_RIM = 0.012  # but keep the hand this far above the rim: the fingertips reach 4 mm lower
CARRY_GAP = 0.24  # while crossing, the bottom of a carried object is this high, above the 20 cm bin
SETTLE_TIME = 2.0
THINNEST = 0.012  # anything thinner doesn't stay up on its edge: the iPad
HAND_ROOM = 0.10  # the level hand needs about this much beyond the end of a book
CLEARINGS_TRIED = 8  # after so many patches that don't work out, the others won't either
BLOCKED = "because of the"  # how a reason that names what is in the way goes on
ENDS_UP_OFF = 0.005  # a book that is stood up ends this far from where it was planned, along x and along y
MOST_NUDGES = 5
LEAST_NUDGE = 0.02  # a push shorter than this isn't worth it
# Places to stand a book up from: this far apart, and between these limits.
APART, BACK, ASIDE_MOST = 0.05, 0.12, 0.27
PUSH_COSTS = 0.15  # one push more is worth this much extra way
PLACES_TRIED = 15  # planning takes about a second for each
NEARLY = 0.1  # radians: an arm this close to a pose of its plan is still on it
LET_HANG = 0.03  # lift something this far to see how it hangs
OFF_THE_RIM = 0.0005  # the fingertips stay this far above the rim of a cup
PAST_THE_CUP = 0.02  # pull cutlery out until it is this far above the cup and everything in it
# Something light is let go of by opening each finger only this much further, and sliding them out from around it. If they
# opened all the way, it would drop, and a spoon held by one side of its head would roll over.
# The steeper it still is then, the more room it needs to settle down flat between them, or it jams and is dragged along.
A_CRACK = 0.006
PADS = 0.022  # how long the fingertips are
TIPS = 0.0044  # the fingertips are this far below the grip point

OnTick = Callable[[], None] | None
Point = tuple[float, float, float]


@dataclass(frozen=True)
class Goal:
    """Exactly how something will be let go."""

    point: Point = (0.0, 0.0, 0.0)  # the place on the table, or the rim, that the hand comes down on
    height: float = 0.0  # how far above that it stops
    closing: Closing = None  # which way the hand is turned then. None means any way will do
    tip: Tip | None = None  # for something to be laid down: how to tip it over from there
    hangs: bool = False  # a book hanging upright: the way starts where the arm is, not at its resting pose


@dataclass(frozen=True)
class Halfway:
    """A book that is being tipped over. Stopped in the middle of that, the arm first has to go back to the start."""

    arm: str
    thing: str
    path: np.ndarray  # joint poses. The first is where the book rests, or hangs, as it should
    leave: Legs | None = (
        None  # how the hand leaves from there after letting go. None: it keeps hold of the book
    )


def _more_use(problem: NoPath | None, another: NoPath) -> NoPath:
    """The reason that is more use to know: the first one, or the first that names something that can be moved."""
    return another if problem is None or another.blockers and not problem.blockers else problem


class Mover:
    def __init__(self, env: TableScene, eyes: Eyes | None = None, tries: int = 1):
        """`tries` is how often to go for something before giving up. Each time begins with a new look."""
        self.env, self.arms, self.tries = env, Arms(env, eyes), tries
        self.eyes = self.arms.eyes  # everything here is judged by what these see. Only tests look at `env`
        self.both = BothHands(self.arms)
        self.tilter = TiltUp(self.arms)
        self.stacking = Stacking(self)
        self.plugging = Plugging(self)
        self.measuring = Measuring(self)
        self.passing = Passing(self)
        self.holding: dict[str, str | None] = dict.fromkeys(L.ARMS)
        self._grip: Grip | None = None  # the grip chosen for the object about to be picked up
        self._exact = False  # must the hand be turned just so, or is half a turn further as good?
        self._closing: Closing = None  # which way the hand is turned for it...
        self._goal = Goal()  # ...and how exactly it will be let go
        self._planned_hold = np.zeros(3), np.eye(3)  # how the object sits in the hand, in that plan
        self._halfway: dict[
            str, Halfway
        ] = {}  # what a stop has interrupted, for each arm that has to undo something
        self.lane: str | None = (
            None  # the only arm this one may use, while the other is at work on something else
        )

    def move(self, arm: str, thing: str, spot: str, on_tick: OnTick = None) -> Result:
        """Pick an object up, put it on a spot, and check that it is there."""
        began = self.arms.data.time
        if self.in_both or thing == LAPTOP:
            return Result(False, self._both_busy() if self.in_both else "the laptop takes both arms")

        def once() -> Result:
            return (
                self._undo_halfway(on_tick)
                or self._book_move([arm], thing, spot, on_tick)
                or self._stand_up([arm], thing, spot, on_tick)
                or self._refused(arm, thing, spot, on_tick)
                or self._pick(arm, thing, on_tick)
                or self._place(arm, thing, spot, on_tick)
            )

        with self.arms.command():
            result = self._keep_trying(once)
        reason = re.sub(r"\bclearing_\d+\b", "the clear patch in front", result.reason)  # a name of our own
        return Result(result.ok, reason, result.error, self.arms.data.time - began)

    def put(self, thing: str, spot: str, on_tick: OnTick = None) -> Result:
        """Get an object to a spot with whichever arm can do it. This is the command for the agent.

        The nearer arm is tried first. If neither can do it alone, one sets the object down in the middle
        and the other takes it from there.
        """
        began = self.arms.data.time

        def once() -> Result:
            put = self._put_laptop(spot, on_tick) if thing == LAPTOP else None
            return put or self._put(thing, spot, on_tick)

        with self.arms.command():
            result = self._undo_halfway(on_tick) or self._keep_trying(once)
        reason = re.sub(r"\bclearing_\d+\b", "the clear patch in front", result.reason)  # a name of our own
        reason = reason.replace(L.AT_SOCKET, "the place in front of the socket")
        return Result(result.ok, reason, result.error, self.arms.data.time - began)

    def extra(self, once: Callable[[], Result], on_tick: OnTick = None) -> Result:
        """Carry out something that isn't a move, such as pressing a button, with the same rules for trying again."""
        began = self.arms.data.time
        with self.arms.command():
            result = self._undo_halfway(on_tick) or self._keep_trying(once)
        return Result(result.ok, result.reason, result.error, self.arms.data.time - began)

    def needs_free(self, arm: str, what: str) -> Result | None:
        """Is this hand free for something else? None if it is."""
        if self.arms.stopped:
            return Result(False, "stopped: the arms are frozen until someone resumes them")
        if self.in_both:
            return Result(False, self._both_busy())
        self._notice_losses()
        if held := self.holding[arm]:
            return Result(False, f"the {arm} hand is still holding the {held}, and is needed for {what}")
        return None

    def make_room(self, arm: str, on_tick: OnTick = None) -> Result | None:
        """Send the other arm back to rest. None once it is there."""
        return self._make_room(arm, on_tick)

    def _keep_trying(self, once: Callable[[], Result]) -> Result:
        """Look, try, and if that goes wrong, look again and try again.

        Only if a hand went for the object. A plan that couldn't be made won't get better by making it again.
        """
        before = self.arms.reached_for
        for _ in range(self.tries):
            self.look()
            result = once()
            if result.ok or self.arms.stopped or self.arms.reached_for == before:
                break
        return result

    def one_arm(self, arm: str) -> "Mover":
        """A mover that shares everything with this one, but uses only one arm and leaves the other to its own work."""
        half = copy.copy(self)
        half.lane = arm
        return half

    def can_move(self, thing: str, spot: str) -> Result | None:
        """Could the one arm do this by itself, from where it is now? None if so. Nothing moves yet."""
        return self._refused(self.lane, thing, spot, None)

    def trip(self, thing: str, spot: str) -> tuple[list[Sweep], list[Sweep], list[Sweep]]:
        """The space needed for the move that `can_move` has just worked out: to the thing, over to the spot, and back to rest."""
        arm = self.arms.arms[self.lane]
        solver, planner, outline = arm.solver, arm.planner, self.arms.traffic.outlines[self.lane]
        joints = self.arms.data.qpos[arm.qpos].copy()

        def across(start: np.ndarray) -> tuple[Legs, list]:
            legs = self._way_across(planner, start, spot)
            return legs, [outline.sweep([start[None], *legs])]

        if self.holding[self.lane] == thing:
            solver.see(self.eyes.data)
            way_in, (legs, over) = [], across(joints)
        else:
            solver.see(self.eyes.data, target=thing)
            place, _ = self._where_to_grip(thing, self._grip)
            way_in = planner.to_place(
                joints, place, f"the {thing}", self._grip.height, closing=self._closing, exact=self._exact
            )
            start, (point, hand) = way_in[-1][-1], self._hold_of(thing, self._grip)
            with solver.imagine_carrying(thing, point, hand, self._grip.width):
                if self.in_cup(thing):
                    start = planner.pull_out(start, OBJECTS[thing].height + PAST_THE_CUP)[-1][-1]
                elif self._grip.droop:
                    start = planner.lift_by(start, LET_HANG)[-1][-1]
                solver.see(self.eyes.data, target=thing)
                legs, over = across(start)
        down = legs[-2] if self._goal.tip else legs[-1]
        solver.see(self.eyes.data, target=thing)
        rest = [down[::-1], *planner.home(down[0])]
        return [outline.sweep(way_in)] if way_in else [], over, [outline.sweep(rest)]

    def look(self) -> None:
        """Look at everything again, except what is in a hand: that is felt, not seen."""
        self._notice_losses()
        self.eyes.look(but=(*self.holding.values(), self.in_both))

    def _undo_halfway(self, on_tick: OnTick) -> Result | None:
        """After a stop in the middle of tipping a book: tip it back first. None if all is normal again.

        No other plan can begin with a tilted hand, and letting go there would drop the book. The way it came is known to
        be clear, so the arm goes back along that.
        """
        if self.arms.stopped or self.in_both:
            return None  # whoever is next says so
        if self.tilter.carrying:
            if problem := self.tilter.lay_back(on_tick):
                return problem
            self._wait_until_still(self.tilter.thing, on_tick)
        for hands in (self.both, self.stacking.hands, self.tilter, self.measuring, self.passing):
            if problem := hands.step_away(on_tick):
                return problem
        for half in list(self._halfway.values()):
            if problem := self._tip_back(half, on_tick):
                return problem
        return None

    def _tip_back(self, half: Halfway, on_tick: OnTick) -> Result | None:
        arm = self.arms.arms[half.arm]

        def back(planner, q):
            nearest = int(np.abs(half.path - q).max(axis=1).argmin())
            return [np.array([q, *half.path[max(nearest - 1, 0) :: -1]])]

        arm.load = None  # the table carries most of the weight
        undone = self.arms.follow(
            half.arm, f"tipping the {half.thing} back", back, on_tick, target=half.thing
        )
        if not undone.ok:
            return undone
        del self._halfway[half.arm]
        if half.leave is None:  # upright in the hand, where it can be carried on from
            self._now_holding(half.arm, half.thing)
            return None
        return self._let_go_of(half.arm, half.thing, half.leave, on_tick)

    def _let_go_of(self, arm: str, thing: str, leave: Legs, on_tick: OnTick) -> Result | None:
        """Open the fingers around a book that rests on the table, and leave the way the hand came in."""
        if problem := self._opened(arm, on_tick):
            return problem
        self._forget(arm)
        away = self.arms.follow(arm, "beside it", lambda planner, q: leave, on_tick, target=thing)
        rested = self.arms.go_home(arm, on_tick)
        self._wait_until_still(thing, on_tick)
        return None if rested.ok else rested if away.ok else away

    def _put_laptop(self, spot: str, on_tick: OnTick) -> Result:
        self._notice_losses()
        for arm, held in self.holding.items():
            if held:
                return Result(False, f"the {arm} hand is still holding the {held}, and the laptop takes both")
        if self.arms.stopped:
            return Result(False, "stopped: the arms are frozen until someone resumes them")
        if self.stacking.hands.carrying:
            return Result(False, self._both_busy())
        problem = None if self.both.carrying else self.both_ready(on_tick)
        return problem or self.both.move(spot, on_tick)

    def measure(self, thing: str, direction: str, on_tick: OnTick = None) -> Result:
        """How long something is, read off the tape measure. The answer is in the reason."""
        result = self.extra(lambda: self.measuring.measure(thing, direction, on_tick), on_tick)
        return replace(result, reason=result.reason.replace(L.MEASURING, "the place beside it"))

    def both_ready(self, on_tick: OnTick) -> Result | None:
        """Open both hands and send them home, or the arms would count as obstacles for each other. None once they are."""
        for arm in L.ARMS:
            if problem := self._opened(arm, on_tick):
                return problem
            if not (rested := self.arms.go_home(arm, on_tick)).ok:
                return rested
        return None

    @property
    def in_both(self) -> str | None:
        """What both hands are holding between them, after a stop on the way."""
        return next((hands.thing for hands in (self.both, self.stacking.hands) if hands.carrying), None)

    def _both_busy(self) -> str:
        return f"both hands are still holding the {self.in_both}. Put that somewhere first"

    def _put(self, thing: str, spot: str, on_tick: OnTick) -> Result:
        if self.in_both not in (None, thing):
            return Result(False, self._both_busy())
        self._notice_losses()
        if done := self.stacking.move(thing, spot, on_tick) or self.plugging.move(thing, spot, on_tick):
            return done
        if thing not in self.eyes.object_names or spot not in L.SPOTS:
            return self._refusal(L.ARMS[0], thing, spot) or Result(False, f"there is no spot called {spot}")
        self._notice_losses()
        y = self.eyes.object_pose(thing)[0][1]
        arms = sorted(L.ARMS, key=lambda arm: abs(L.ARM_BASE[arm][1] - y))
        arms = [arm for arm in arms if self.holding[arm] == thing] or arms
        if done := self._book_move(arms, thing, spot, on_tick):
            return done
        return self._stand_up(arms, thing, spot, on_tick) or self._carry(arms, thing, spot, on_tick)

    def _carry(self, arms: list[str], thing: str, spot: str, on_tick: OnTick) -> Result:
        """Take something to a place, with the first of these arms that can, or else passed across the middle."""
        problem = None
        for arm in arms:
            refused = self._refused(arm, thing, spot, on_tick)
            if refused is None:
                return self._pick(arm, thing, on_tick) or self._place(arm, thing, spot, on_tick)
            if refused.ok or self.arms.stopped:
                return refused
            # Something in the way can be moved, so that is more use to know than which arm can't reach.
            if problem is None or BLOCKED in refused.reason and BLOCKED not in problem.reason:
                problem = refused
        held = thing in self.holding.values()
        fallen = not held and not (self._standing(thing) or self._lying(thing) or self._upright(thing))
        if fallen or not self._grips(thing, spot):  # passing it across is no help
            return problem
        for giver in arms:
            taker = next(arm for arm in L.ARMS if arm != giver)
            if self.holding[taker]:
                continue
            no_way_in = []
            for grip in self._grips(thing, spot, passed_on=True):
                no_way_in.append(self._no_way_in(taker, thing, spot, grip))
                if no_way_in[-1] is None:  # one is enough
                    break
            if no_way_in[-1]:
                named = [reason for reason in no_way_in if BLOCKED in reason]
                # The arm meant for this spot knows best what is wrong with it, unless something that can be moved is to blame.
                if taker in L.PLACES[spot].arms and (named or BLOCKED not in problem.reason):
                    problem = Result(False, (named or no_way_in)[-1])
                continue
            for middle in L.PASSING:
                if self._refused(giver, thing, middle, on_tick) is None:
                    if picked := self._pick(giver, thing, on_tick):
                        return picked
                    if self.passing.suits(thing):
                        goal = self._goal
                        passed = self.passing.pass_on(giver, taker, thing, spot, on_tick)
                        if passed is None:
                            return self._place(taker, thing, spot, on_tick)
                        if self.arms.stopped or self.holding[giver] != thing:
                            return passed
                        self._goal = goal
                    passed = self._place(giver, thing, middle, on_tick)
                    if not passed.ok:
                        return passed
                    return (
                        self._refused(taker, thing, spot, on_tick)
                        or self._pick(taker, thing, on_tick)
                        or self._place(taker, thing, spot, on_tick)
                    )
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
        if spot == L.USUAL_PLACE:
            return Result(False, "only the laptop can be put back in its usual place")
        if spot not in L.PLACES:
            return Result(False, f"there is no spot called {spot}")
        if thing in L.FIXED:
            return Result(False, f"the {thing} has a fixed place and can't be moved")
        if thing not in self.eyes.object_names:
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
        if not held and not (self._standing(thing) or self._lying(thing) or self._upright(thing)):
            lean = OBJECTS[thing].stands.misses(self.eyes.rotation(thing))[0]
            how = "leaning against something, and I can only pick it up " + (
                "lying flat" if OBJECTS[thing].flat else "standing"
            )
            if not OBJECTS[thing].flat and lean > LEANING:
                how = ""
            return Result(
                False,
                f"the {thing} {'is ' + how if how else 'has fallen over, and I can only pick it up standing'}",
            )
        taken = self._already_on(spot, thing)
        if taken:
            return Result(False, f"{spot} is already taken by the {' and the '.join(taken)}")
        return None

    def _standing(self, thing: str) -> bool:
        """Upright, or for a book, also on its other long edge. Cutlery in its cup only has to be roughly upright."""
        most = UPRIGHT_IN_CUP if OBJECTS[thing].kept_in and self.in_cup(thing) else UPRIGHT
        return OBJECTS[thing].stands.misses(self.eyes.rotation(thing))[0] < most

    def _lying(self, thing: str) -> bool:
        """Flat on one of its covers. Only for things that belong like that when they are in use."""
        rotation, lies = self.eyes.rotation(thing), OBJECTS[thing].lies
        return lies is not None and abs((rotation @ lies.up)[2]) > np.cos(np.radians(UPRIGHT))

    def _upright(self, thing: str) -> bool:
        """Standing the way books do on a bookshelf, whichever way its spine faces."""
        rest = OBJECTS[thing].upright
        return rest is not None and rest.misses(self.eyes.rotation(thing))[0] < UPRIGHT

    def _how(self, thing: str, spot: str) -> dict[str, bool]:
        """How it will rest there, in the words of layout.py."""
        kind, rest = OBJECTS[thing], rest_at(thing, spot)
        return {
            "lying": lies_there(thing, spot),
            "upright": is_book(thing) and rest is kind.upright,
        }

    def _base(self, thing: str) -> np.ndarray:
        """The middle of whichever end an upright object is standing on."""
        origin, rotation = self.eyes.object_pose(thing)[0], self.eyes.rotation(thing)
        return origin if rotation[2, 2] > 0 else origin + rotation @ (0, 0, OBJECTS[thing].height)

    def _make_room(self, arm: str, on_tick: OnTick) -> Result | None:
        """The arms take turns, so the other one goes back to rest if it isn't there already.

        Unless both are at work: then traffic.py keeps them apart.
        """
        if self.lane:
            return None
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
            solver.see(self.eyes.data)
            try:
                self._goal = self._find_room(arm, thing, spot)
            except NoPath as no_way:
                return Result(False, f"{no_way}; the {arm} hand is still holding the {thing}")
            return None
        problem = None
        for grip in self._grips(thing, spot):
            place, closing = self._where_to_grip(thing, grip)
            solver.see(self.eyes.data, target=thing)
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
        turn = self.eyes.object_turn(thing)
        if OBJECTS[thing].flat:  # it leans in its cup, or lies on its side
            (point, hand), rotation = self._hold_of(thing, grip), self.eyes.rotation(thing)
            across = (rotation @ hand)[:, 0]
            place = self.eyes.object_pose(thing)[0] + rotation @ point - (0, 0, grip.height)
            return place, (float(np.arctan2(across[1], across[0])),)
        (x, y), c, s = grip.offset, np.cos(turn), np.sin(turn)
        place = self._base(thing) + (c * x - s * y, s * x + c * y, 0)
        return place, None if grip.across is None else (float(grip.across + turn),)

    def _way_round_matters(self, thing: str, spot: str) -> bool:
        """Would it go wrong if the hand held it half a turn further round than planned?"""
        rest = rest_at(thing, spot)
        off_middle = any(np.hypot(*grip.offset) > ON_SPOT / 2 for grip in grips(thing))
        return off_middle or rest is not None and rest.away is not None

    def _hold_of(self, thing: str, grip: Grip) -> tuple[np.ndarray, np.ndarray]:
        """Where the hand would hold it, and how it would be turned, both seen from the object as it rests now."""
        rotation, kind = self.eyes.rotation(thing), OBJECTS[thing]
        point, hand = np.array([*grip.offset, grip.height]), grip.hand
        if grip.level:
            over = (
                np.diag([1.0, -1.0, -1.0]) if self._lying(thing) and rotation[2, 1] > 0 else np.eye(3)
            )  # face down
            up = over @ (0, solid_size(thing)[1] / 2 - grip.height, 0)
            return up + (0, 0, kind.height / 2), over @ hand
        if kind.flat:  # leaning in its cup, and the hand comes straight down all the same
            return point, rotation.T @ hand_down((grip.across or 0.0) + self.eyes.object_turn(thing))
        if rotation[2, 2] < 0:  # it stands on its other edge
            over = np.diag([1.0, -1.0, -1.0])
            return over @ point + (0, 0, kind.height), over @ hand
        return point, hand

    def in_cup(self, thing: str) -> bool:
        """Does it stand in a cup, with other things or alone?"""
        cup = OBJECTS[thing].kept_in
        return cup in self.eyes.object_names and stands_in(self.eyes.data, thing, cup)

    def _grips(self, thing: str, spot: str, passed_on: bool = False) -> list[Grip]:
        """The grips to try, best first. With `passed_on`, for when the other arm has laid it down in between.

        A grip feels the same after half a turn of the hand. But the wrist only turns so far, so which of the
        two it was can decide whether the object can still be put down facing the right way.
        """
        level = OBJECTS[thing].kept_in and (passed_on or self._lying(thing))
        ways = (level_grip(thing),) if level else grips(thing)
        if not level and self.in_cup(thing):
            ways = [replace(grip, height=self._above_rim(thing, grip.height)) for grip in ways]
        if not self._way_round_matters(thing, spot):
            return list(ways)
        return [replace(grip, across=(grip.across or 0.0) + half) for grip in ways for half in (0.0, np.pi)]

    def _above_rim(self, thing: str, height: float) -> float:
        """How far up to grip what stands in a cup. The more it leans, the lower it sits, and the hand would hit the rim."""
        cup, origin = OBJECTS[thing].kept_in, self.eyes.object_pose(thing)[0]
        rim = self.eyes.object_pose(cup)[0][2] + OBJECTS[cup].height - STICKS_OUT + TIPS + OFF_THE_RIM
        needed = (rim - origin[2]) / self.eyes.rotation(thing)[2, 2]
        return float(np.clip(needed, height, OBJECTS[thing].height - TIPS))

    def _no_way_in(
        self, arm: str, thing: str, spot: str, grip: Grip, start: np.ndarray | None = None
    ) -> str | None:
        """Why an empty hand couldn't put the object on the spot if it held it like this, or None if it could.

        With `start`, the joint angles where it would pick the object up, the way across is planned too. Otherwise
        the arm could get stuck with the object in its hand.
        """
        solver = self.arms.arms[arm].solver
        solver.see(self.eyes.data, target=thing)
        point, hand = self._hold_of(thing, grip)
        with solver.imagine_carrying(thing, point, hand, grip.width):
            try:
                planner = self.arms.arms[arm].planner
                if start is not None and OBJECTS[thing].flat:
                    if self.in_cup(thing):
                        start = planner.pull_out(start, OBJECTS[thing].height + PAST_THE_CUP)[-1][-1]
                        solver.see(self.eyes.data, target=thing)
                    self._goal = self._find_room(arm, thing, spot, start)
                    return None
                self._goal = self._find_room(arm, thing, spot)
                if start is not None:
                    if grip.droop:  # it only hangs like this once it is off the table
                        start = planner.lift_by(start, LET_HANG)[-1][-1]
                        solver.see(self.eyes.data, target=thing)
                    self._way_across(planner, start, spot)
            except NoPath as no_way:
                return str(no_way)
        return None

    def _find_room(self, arm: str, thing: str, spot: str, joints: np.ndarray | None = None) -> Goal:
        """How exactly to let go, for a hand that holds the object or is imagined to. Emptiest place first.

        With `joints`, the pose the arm is in, only ways that it can get to from there.
        """
        solver = self.arms.arms[arm].solver
        self._planned_hold = solver.held_offset.copy(), solver.held_turn.copy()
        inside = [
            position
            for position in (self.eyes.object_pose(o)[0] for o in self.eyes.object_names if o != thing)
            if L.PLACES[spot].is_container and L.is_inside(spot, position)
        ]

        def crowding(point: Point) -> tuple[float, float]:
            aside = (
                abs(point[1] - L.ARM_BASE[arm][1]) if lying else 0.0
            )  # the centre has a place for each arm
            return -min((np.hypot(*(position - point)[:2]) for position in inside), default=0.0), aside

        problem, explained = None, set()
        rest = rest_at(thing, spot)
        lying = lies_there(thing, spot)
        for point in sorted(L.places_on(spot, OBJECTS[thing].radius, lying), key=crowding):
            if lying:
                goals, in_the_way = self._laid_down(arm, thing, rest, point)
                if in_the_way:
                    reason = f"there is no room to lay the {thing} flat on {spot} because of the "
                    problem = _more_use(problem, NoPath(reason + " and the ".join(in_the_way), in_the_way))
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
                        # Once for each place: something that can be moved may be in the way at only one of them.
                        explain=not (problem and problem.blockers) and point not in explained,
                    )
                    if joints is not None:
                        self._carry_to(self.arms.arms[arm].planner, joints, spot, goal)
                    return goal
                except NoPath as no_way:
                    problem = _more_use(problem, no_way)
                    explained.add(point)
        if inside and problem and problem.blockers:
            raise NoPath(f"there is no room left in the {spot} for the {thing}", problem.blockers)
        raise problem or NoPath(f"the {thing} lies face down, and I can't turn it over")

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
        if rest is None and self._held_level(arm):
            return [Goal(point, OVER_RIM)]
        above = -INTO_CONTAINER if rest is None else SET_DOWN_GAP
        flipped = self._upside_down(arm)
        origin = np.array(point) + (0, 0, above + (kind.height if flipped else 0.0))
        origin[2] += self._hangs_lower(arm, thing)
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

    def _hangs_lower(self, arm: str, thing: str) -> float:
        """Held at a slant, one side hangs this much lower than its base would. That has to stay clear of the table too."""
        turned = hand_down(0.0) @ self.arms.arms[arm].solver.held_turn
        return max(0.0, -lowest(thing, turned) - OBJECTS[thing].height * self._upside_down(arm))

    def _sags(self, arm: str, thing: str, goal: Goal) -> float:
        """How far the lowest end of something held level would be in the table there. Held near one end, the other one sags."""
        solver, hand = self.arms.arms[arm].solver, hand_down(goal.closing[0])
        middle = goal.point[2] + goal.height + (hand @ solver.held_offset)[2]
        return max(0.0, SET_DOWN_GAP - float(middle + lowest(thing, hand @ solver.held_turn)))

    def _held_level(self, arm: str) -> bool:
        """Is it cutlery that was picked up lying, and so hangs level under the hand?"""
        return (
            OBJECTS[self.arms.arms[arm].solver.holds[0]].flat
            and abs(self.arms.arms[arm].solver.held_turn[2, 2]) < 0.5
        )

    def _laid_down(self, arm: str, thing: str, rest: Rest, point: Point) -> tuple[list[Goal], list[str]]:
        """Ways to lay something with its middle here: stand it on one edge first, then tip it over that edge.

        Something that hangs level already is simply set down.

        Also names what rules out the other ways, because it would be lying on top of it or against it.
        """
        kind, goals, in_the_way = OBJECTS[thing], [], set()
        level = self._held_level(arm)
        gap = SET_DOWN_GAP + (0.0 if level else self._hangs_lower(arm, thing))
        thick, middle = solid_size(thing)[1], np.array(point)
        top = np.array(
            [0.0, 0.0, -1.0 if self._upside_down(arm) else 1.0]
        )  # the side that is up while it stands
        # Held level, it can't be turned over any more. So if either side will do, it is whichever is up now.
        sides = (rest, rest.other_edge) if level and rest.either_edge else (rest,)
        for flat in [side.rotation(turn) for side in sides for turn in side.headings]:
            falls = flat @ top  # the way its top goes
            axis = np.cross((0, 0, 1), falls)
            foot = middle - falls * kind.height / 2
            lying = middle - flat @ (0, 0, kind.height / 2) + (0, 0, thick / 2 + 0.001)
            bumps = self.arms.arms[arm].solver.bumps_if_at(thing, lying, flat)
            if bumps:
                in_the_way.update(bumps)
                continue
            if level:
                if (flat @ self.arms.arms[arm].solver.held_turn.T)[
                    2, 2
                ] < 0:  # the hand would still point down
                    goal = self._hand_for(arm, lying + (0, 0, gap), flat, 0.0)
                    goals.append(replace(goal, height=goal.height + self._sags(arm, thing, goal)))
                continue
            if kind.kept_in and (lean := self._leans_aside(arm, axis, flat)):
                # It leaned in its cup, and so it leans in the hand. Tipped over straight ahead, it would end up askew.
                c, s = np.cos(lean), np.sin(lean)
                back = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
                falls, axis, flat = back @ falls, back @ axis, back @ flat
            standing = foot - falls * thick / 2 + (0, 0, gap + (kind.height if top[2] < 0 else 0.0))
            goal = self._hand_for(arm, standing, self._quarter_back(axis) @ flat, 0.0)
            edge = tuple(map(float, foot + (0, 0, gap)))
            goals.append(replace(goal, tip=Tip(edge, tuple(map(float, axis)))))
        return goals, sorted(in_the_way)

    def _leans_aside(self, arm: str, axis: np.ndarray, flat: np.ndarray) -> float:
        """How far what hangs from the hand leans along the edge it is about to be tipped over, in radians."""
        hand = hand_down(self._hand_for(arm, np.zeros(3), self._quarter_back(axis) @ flat, 0.0).closing[0])
        up = hand @ self.arms.arms[arm].solver.held_turn[:, 2]
        return float(np.arctan2(up @ axis, up[2]))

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
        solver.see(self.eyes.data)
        solver.at(self.arms.data.qpos[solver.qpos])
        kind, others = OBJECTS[thing], [o for o in self.eyes.object_names if o != thing]
        others = [o for o in others if o not in self.holding.values()]
        taken = [
            [o for o in others if solver.is_near(o, point, kind.core)]
            for point in L.release_points(spot, kind.radius, **self._how(thing, spot))
        ]
        return sorted({o for there in taken for o in there}) if all(taken) else []

    # --- books: upright in a row when they are put away, and back out again -------------------------

    def _book_move(self, arms: list[str], thing: str, spot: str, on_tick: OnTick) -> Result | None:
        """Everything a book needs that other things don't. None if the rest is an ordinary move.

        Putting one in the row is done here altogether. One that comes out of the row is only laid on its long edge.
        """
        if thing not in self.eyes.object_names or not is_book(thing) or spot not in L.PLACES:
            return None
        if self.arms.stopped or any(arm not in L.ARMS for arm in arms):
            return None  # whoever is next says so
        self._notice_losses()
        if rest_at(thing, spot) is OBJECTS[thing].upright:
            return self._into_row(arms, thing, spot, on_tick)
        hanging = any(held == thing and self._hangs(arm) for arm, held in self.holding.items())
        if hanging or not any(self.holding[arm] == thing for arm in L.ARMS) and self._upright(thing):
            return (
                self._refusal(arms[0], thing, spot)
                or self._no_room_to_lie(thing, spot)
                or self._out_of_row(thing, on_tick)
            )
        return None

    def _no_room_to_lie(self, thing: str, spot: str) -> Result | None:
        """Known before a book is moved at all: something is where it would lie. None if there is room."""
        kind, solver = OBJECTS[thing], self.arms.arms[L.ARMS[0]].solver
        if rest_at(thing, spot) is not kind.lies:
            return None
        solver.see(self.eyes.data)
        in_the_way: set[str] = set()
        for point in L.release_points(spot, kind.radius, lying=True):
            for turn in kind.lies.headings:
                flat = kind.lies.rotation(turn)
                middle = np.array(point) + (0, 0, solid_size(thing)[1] / 2 + 0.001)
                bumps = solver.bumps_if_at(thing, middle - flat @ (0, 0, kind.height / 2), flat)
                if not bumps:
                    return None
                in_the_way.update(bumps)
        names = " and the ".join(sorted(in_the_way))
        return Result(False, f"there is no room to lay the {thing} flat on {spot} because of the {names}")

    def _hangs(self, arm: str) -> bool:
        """Is the book in this hand held by its top end, with its bottom end pointing the way the fingers do?"""
        return self.holding[arm] is not None and self.arms.arms[arm].solver.held_turn[2, 0] > np.cos(
            np.radians(30)
        )

    def _into_row(self, arms: list[str], thing: str, spot: str, on_tick: OnTick) -> Result:
        if not L.PLACES[spot].row:
            rows = " or ".join(name for name, place in L.SPOTS.items() if place.row)
            return Result(
                False, f"books are put away standing side by side, and only {rows} has room for that"
            )
        arm = L.PLACES[spot].arms[0]
        holder = next((a for a, held in self.holding.items() if held == thing), None)
        if refused := self._refusal(holder or arm, thing, spot) or self._make_room(arm, on_tick):
            return refused
        if holder != arm or not self._hangs(arm):
            if problem := self._stand_up(arms, thing, spot, on_tick):
                return problem
            if holder is not None or not self._upright(thing):
                problem = self._turn_upright(arm, thing, spot, on_tick)
                if problem and (self.arms.stopped or not self._upright(thing) or self.holding[arm]):
                    return problem
            # It may be upright by now but not in the hand: standing somewhere else, or not quite right.
            taken = self.holding[arm] == thing
            if problem := None if taken else self._take_upright(arm, thing, spot, on_tick):
                return problem
        if problem := self._make_room(arm, on_tick):
            return Result(False, f"{problem.reason}; the {arm} hand is still holding the {thing}")
        return self._hang_in_row(arm, thing, spot, on_tick)

    def _on_edge(self, thing: str, place: L.Spot | None = None) -> OnEdge:
        """The book as it rests now, or as it would on a place for turning it upright."""
        length, _, _ = solid_size(thing)
        if place is None:
            (x, y, _), along = self.eyes.middle(thing), self.eyes.rotation(thing)[:, 0]
            turn = np.arctan2(along[1], along[0])
        else:
            (x, y, _), turn = place.position, np.radians(place.turn)
        return OnEdge(
            np.array([x, y, 0.0]), np.array([np.cos(turn), np.sin(turn), 0.0]), length, OBJECTS[thing].height
        )

    def _turn_upright(self, arm: str, thing: str, spot: str, on_tick: OnTick) -> Result | None:
        """Swing a book on its long edge upright, moving it to a clear patch first if need be. None once it hangs."""
        solver, planner = self.arms.arms[arm].solver, self.arms.arms[arm].planner
        held, stuck = any(held == thing for held in self.holding.values()), None
        if not held:
            solver.see(self.eyes.data, target=thing)
            try:
                _, swing = reach_for(
                    planner, self.arms.data.qpos[self.arms.arms[arm].qpos].copy(), self._on_edge(thing)
                )
                stuck = self._no_way_into_row(arm, thing, spot, self._on_edge(thing), swing)
                if not stuck:
                    result = self._swing_up(arm, thing, on_tick)
                    if result is None or self.arms.stopped or not self._standing(thing):
                        return result
            except NoPath:
                pass
        problem, (free, blockers) = None, self._clearings(thing)
        for place in free:
            solver.see(self.eyes.data, target=thing)
            book = self._on_edge(thing, place)
            swing = next(swings(planner, book), None)
            if swing is None:
                continue
            if no_way := self._no_way_into_row(arm, thing, spot, book, swing):
                stuck = stuck or no_way  # from another patch it may well work
                continue
            moved = self._to_clearing(thing, place, on_tick)
            if not moved.ok:
                problem = problem or moved
                if self.arms.stopped or not (
                    self._standing(thing) or any(h == thing for h in self.holding.values())
                ):
                    return moved
                continue
            result = self._swing_up(arm, thing, on_tick)
            if result is None or self.arms.stopped or not self._standing(thing):
                return result
            problem = result
        if problem:
            return Result(False, f"the {thing} couldn't be turned upright: {problem.reason}")
        if stuck:
            return Result(False, stuck)
        return Result(False, self._no_patch(thing, blockers))

    @staticmethod
    def _no_patch(thing: str, blockers: list[str]) -> str:
        why = f" because of the {' and the '.join(blockers)}" if blockers else ""
        return f"there is no clear patch in front of the user to turn the {thing} upright{why}"

    def _clearings(self, thing: str) -> tuple[list[L.Spot], list[str]]:
        """Clear patches to turn a book upright in: the nearest with room for the hand first, then the tighter ones.

        Also names what is in the way of the one that is easiest to clear.
        """
        solver, length = self.arms.arms[L.ARMS[0]].solver, solid_size(thing)[0]
        solver.see(self.eyes.data)
        others = [(self.eyes.middle(o)[:2], OBJECTS[o].radius) for o in self.eyes.object_names if o != thing]
        free, blockers = [], []
        for place in L.CLEARINGS:
            at, rotation = np.array(place.position), rest_at(thing, place.name).rotation()
            in_the_way = solver.bumps_if_at(thing, at + (0, 0, 0.001), rotation)
            if in_the_way:
                blockers = min(blockers or in_the_way, in_the_way, key=len)
                continue
            hand = (at - rotation[:, 0] * (length / 2 + HAND_ROOM))[:2]
            room = min((np.linalg.norm(other - hand) - radius for other, radius in others), default=1.0)
            away = float(np.linalg.norm(at[:2] - self.eyes.middle(thing)[:2]))
            free.append((-min(room, HAND_ROOM), away, len(free), place))
        return [place for *_, place in sorted(free)][:CLEARINGS_TRIED], blockers

    def _to_clearing(self, thing: str, place: L.Spot, on_tick: OnTick) -> Result:
        """An ordinary move. The arm that will turn it upright doesn't have to be the one that brings it."""
        y = self.eyes.object_pose(thing)[0][1]
        arms = [arm for arm, held in self.holding.items() if held == thing]
        arms = arms or sorted(L.ARMS, key=lambda arm: abs(L.ARM_BASE[arm][1] - y))
        return self._carry(arms, thing, place.name, on_tick)

    def _swing_up(self, arm: str, thing: str, on_tick: OnTick) -> Result | None:
        """Pinch the end of a book on its long edge and swing it upright. None if it hangs from the hand now."""
        if problem := self._make_room(arm, on_tick) or self._opened(arm, on_tick):
            return problem
        found: list[Swing] = []

        def way_in(planner, q):
            legs, swing = reach_for(planner, q, self._on_edge(thing))
            found[:] = [swing]
            return legs

        there = self.arms.follow(arm, f"the end of the {thing}", way_in, on_tick, target=thing)
        if not there.ok:
            return there
        shut = self.arms.grip(arm, shut=True, on_tick=on_tick)
        if thing not in self.arms.pinching(arm):
            self._opened(arm, on_tick)
            self.arms.go_home(arm, on_tick)
            return (
                shut if not shut.ok else Result(False, f"the {arm} hand closed but didn't catch the {thing}")
            )
        self._now_holding(arm, thing)
        self.arms.arms[arm].load = None  # the table carries most of the weight until it is up
        self._halfway[arm] = Halfway(arm, thing, found[0].up, found[0].way_out)
        swung = self.arms.follow(
            arm, f"turning the {thing} upright", lambda planner, q: [found[0].up], on_tick, target=thing
        )
        if self.arms.stopped:
            return Result(False, f"{swung.reason}; the {arm} hand is still holding the {thing}", swung.error)
        self._halfway.pop(arm, None)
        # Clear of the table it hangs straight, and only then is it known how exactly the hand holds it.
        self._now_holding(arm, thing)
        lifted = self.arms.follow(
            arm, "just above the table", lambda planner, q: planner.lift_by(q, LET_HANG), on_tick
        )
        if self.arms.stopped:
            return Result(False, f"stopped; the {arm} hand is still holding the {thing}")
        self._now_holding(arm, thing)
        if lifted.ok and self._hangs(arm) and self._upright(thing) and thing in self.arms.pinching(arm):
            return None
        if lifted.ok:
            self.arms.follow(
                arm, "the table again", lambda planner, q: planner.lift_by(q, -LET_HANG), on_tick
            )
        return self._put_back(arm, thing, on_tick) or Result(
            False, f"the {thing} slipped while it was being turned upright"
        )

    def _put_back(self, arm: str, thing: str, on_tick: OnTick) -> Result | None:
        """Let go of something right here, and get out of its way. None unless it was stopped."""
        if stopped := self._opened(arm, on_tick):
            return stopped
        self._forget(arm)
        self.arms.follow(arm, "above it", lambda planner, q: planner.back_up(q), on_tick, target=thing)
        rested = self.arms.go_home(arm, on_tick)
        self._wait_until_still(thing, on_tick)
        return rested if self.arms.stopped else None

    def _take_upright(self, arm: str, thing: str, spot: str, on_tick: OnTick) -> Result | None:
        """Take a book that already stands upright somewhere by its top end. None if it hangs from the hand now."""
        try:
            goal = self._way_to_take(arm, thing, spot)
        except NoPath as no_way:
            return Result(False, str(no_way))
        return self._take_hanging(arm, thing, goal, on_tick)

    def _way_to_take(self, arm: str, thing: str, spot: str) -> Goal:
        """How to take hold of a book that stands upright, so that it can then go into the row."""
        solver, planner = self.arms.arms[arm].solver, self.arms.arms[arm].planner
        (length, thick, _), height, problem = solid_size(thing), OBJECTS[thing].height, None
        rotation, origin = self.eyes.rotation(thing), self.eyes.object_pose(thing)[0]
        for inn, high in HOLDS:
            for side in (1.0, -1.0):
                in_book = np.column_stack([(0, side, 0), (0, 0, side), (1, 0, 0)]).astype(float)
                point, hand = np.array([inn - length / 2, 0.0, high * height]), rotation @ in_book
                x, y, z = (float(v) for v in origin + rotation @ point)
                goal = Goal((x, y, 0.0), z, (float(np.arctan2(hand[1, 0], hand[0, 0])),))
                solver.see(self.eyes.data, target=thing)
                try:
                    way = planner.way_down(goal.point, f"the {thing}", z, closing=goal.closing, exact=True)
                    with solver.imagine_carrying(thing, point, in_book, thick):
                        goal_in_row = self._room_in_row(arm, thing, spot, way[-1].joints)
                        self._carry_to(planner, way[-1].joints, spot, goal_in_row)
                except NoPath as no_way:
                    problem = problem or no_way
                    continue
                return goal
        raise problem

    def _now_holding(self, arm: str, thing: str) -> None:
        self.holding[arm] = thing
        hand = self.arms.data.site_xmat[self.arms.arms[arm].solver.site].reshape(3, 3)
        self.eyes.felt(thing, hand[:, 0])  # the direction the fingers close along
        self.arms.arms[arm].solver.carry(thing, self.eyes.data)
        self.arms.hold_up(arm, thing)

    def _hang_goals(self, arm: str, thing: str, spot: str, point: Point) -> list[Goal]:
        """Ways to set down the book that hangs from the hand, so that its middle ends up over this point.

        It never hangs quite straight. Let go of, it tips upright about the lowest edge of its bottom end, and that
        moves its middle by a centimetre or two. So that is worked out here, and the hand goes that much to one side.
        """
        solver, rest, goals = self.arms.arms[arm].solver, rest_at(thing, spot), []
        length, height = solid_size(thing)[0], OBJECTS[thing].height
        for turn in rest.headings[:3]:
            rotation = rest.rotation(turn)
            middle = np.array(point) + (0, 0, length / 2 + SET_DOWN_GAP)
            goal = self._hand_for(arm, middle - rotation @ (0, 0, height / 2), rotation, 0.0)
            hand = hand_down(goal.closing[0])
            origin = np.array([*goal.point[:2], goal.height]) + hand @ solver.held_offset
            ends = [origin + hand @ solver.held_turn @ (length / 2, 0, z) for z in (0.0, height)]
            low, other = sorted(ends, key=lambda end: end[2])
            towards = (other - low)[:2] / np.linalg.norm((other - low)[:2])
            x, y = np.array(goal.point[:2]) + point[:2] - (low[:2] + towards * height / 2)
            goals.append(
                replace(
                    goal,
                    point=(float(x), float(y), 0.0),
                    height=goal.height + SET_DOWN_GAP - float(low[2]),
                    hangs=True,
                )
            )
        return goals

    def _room_in_row(self, arm: str, thing: str, spot: str, joints: np.ndarray) -> Goal:
        """Where in the row the book can go that hangs, or is imagined to hang, from the arm in this pose."""
        planner, problem = self.arms.arms[arm].planner, None
        books = [name for name in self.eyes.object_names if is_book(name) and not self.eyes.in_rack(name)]
        for point in L.row_places(spot, len(books)):
            for goal in self._hang_goals(arm, thing, spot, point):
                try:
                    travel = self._travel_height(goal)
                    planner.way_down(
                        goal.point,
                        spot,
                        goal.height,
                        travel,
                        goal.closing,
                        True,
                        explain=not problem,
                        begin=joints,
                    )
                    return goal
                except NoPath as no_way:
                    problem = problem or no_way
        raise problem

    def _no_way_into_row(
        self, arm: str, thing: str, spot: str, book: OnEdge, swing: Swing, flipped: bool | None = None
    ) -> str | None:
        """Why the arm couldn't put the book in the row after this swing, or None if it could.

        `flipped` says which long edge it rests on. Leave it out if it already stands on one.
        """
        solver, (inn, high) = self.arms.arms[arm].solver, swing.hold
        solver.see(self.eyes.data, target=thing)
        if flipped is None:
            flipped = self.eyes.rotation(thing)[2, 2] < 0
        z = np.array([0.0, 0.0, -1.0 if flipped else 1.0])
        lying = np.column_stack([book.bottom_end, np.cross(z, book.bottom_end), z])
        hand = solver.at(swing.way_in[-1][-1])[1]
        height = OBJECTS[thing].height
        point = np.array([inn - book.length / 2, 0.0, height - high * height if flipped else high * height])
        with solver.imagine_carrying(thing, point, lying.T @ hand, solid_size(thing)[1]):
            try:
                goal = self._room_in_row(arm, thing, spot, swing.up[-1])
                self._carry_to(self.arms.arms[arm].planner, swing.up[-1], spot, goal)
            except NoPath as no_way:
                return str(no_way)
        return None

    def _hang_in_row(self, arm: str, thing: str, spot: str, on_tick: OnTick) -> Result:
        """Carry the book that hangs from the hand to the row and let go of it there.

        It may swing a little in the fingers on the way, so above the row the hand looks again how it hangs.
        """
        still = f"; the {arm} hand is still holding the {thing}"
        for last in (False, True):
            self._now_holding(arm, thing)
            self.arms.arms[arm].solver.see(self.eyes.data)
            try:
                now = self.arms.data.qpos[self.arms.arms[arm].qpos].copy()
                goal = self._goal = self._room_in_row(arm, thing, spot, now)
            except NoPath as no_way:
                return Result(False, f"{no_way}{still}")
            if last:
                return self._place(arm, thing, spot, on_tick)
            above = self.arms.follow(
                arm,
                f"above {spot}",
                lambda planner, q, goal=goal: self._carry_to(planner, q, spot, goal)[:-1],
                on_tick,
            )
            if not above.ok:
                return Result(False, above.reason + still, above.error)
            if thing not in self.arms.pinching(arm):
                self._forget(arm)
                return Result(False, f"the {thing} slipped out of the {arm} hand on the way to {spot}")

    def _out_of_row(self, thing: str, on_tick: OnTick) -> Result | None:
        """Take a book that stands upright and lay it on its long edge in a clear patch. None once it lies there."""
        arm = next((a for a, held in self.holding.items() if held == thing), L.ROW_ARM)
        if problem := self._make_room(arm, on_tick):
            return problem
        try:
            swing, grip = self._way_out_of_row(arm, thing)
        except NoPath as no_way:
            return Result(False, str(no_way))
        taken = self._take_hanging(arm, thing, grip, on_tick) if grip else None
        return taken or self._lay_on_edge(arm, thing, swing, on_tick)

    def _way_out_of_row(self, arm: str, thing: str) -> tuple[Swing, Goal | None]:
        """The swing that lays an upright book on its edge, and how to take hold of it for that, unless it is in the hand."""
        solver, planner = self.arms.arms[arm].solver, self.arms.arms[arm].planner
        held, problem, (free, blockers) = self.holding[arm] == thing, None, self._clearings(thing)
        if not held:  # known at once, while going through all the patches takes 20 seconds
            (inn, high), half = HOLDS[0], solid_size(thing)[0] / 2
            hold = self.eyes.rotation(thing) @ (inn - half, 0.0, high * OBJECTS[thing].height)
            if solver.too_far(self.eyes.object_pose(thing)[0] + hold):
                raise NoPath(f"the {arm} arm can't reach the {thing}")
        for place in free:
            book, rotation = self._on_edge(thing, place), rest_at(thing, place.name).rotation()
            solver.see(self.eyes.data, target=thing)
            for swing in swings(planner, book, *(self._how_it_hangs(arm, thing) if held else ())):
                try:
                    return swing, None if held else self._from_above(arm, thing, swing, rotation)
                except NoPath as no_way:
                    problem = problem or no_way
        why = f" because of the {' and the '.join(blockers)}" if blockers else ""
        raise problem or NoPath(
            f"there is no clear patch in front of the user to lay the {thing} down in{why}", blockers
        )

    def _how_it_hangs(self, arm: str, thing: str) -> tuple[tuple[tuple[float, float]], int]:
        """Where the hand holds the book, as `swings` wants to know it."""
        solver = self.arms.arms[arm].solver
        x, _, z = -solver.held_turn.T @ solver.held_offset
        hold = (float(solid_size(thing)[0] / 2 + x), float(z / OBJECTS[thing].height))
        return (hold,), int(solver.held_turn[0, 1] < 0)

    def _from_above(self, arm: str, thing: str, swing: Swing, on_edge: np.ndarray) -> Goal:
        """How to take hold of a book that stands upright, so that this swing backwards lays it on its edge."""
        solver, planner = self.arms.arms[arm].solver, self.arms.arms[arm].planner
        inn, high = swing.hold
        solver.see(self.eyes.data, target=thing)
        hand_in_book = on_edge.T @ solver.at(swing.way_in[-1][-1])[1]
        point = np.array([inn - solid_size(thing)[0] / 2, 0.0, high * OBJECTS[thing].height])
        rotation = self.eyes.rotation(thing)
        (x, y, z), hand = self.eyes.object_pose(thing)[0] + rotation @ point, rotation @ hand_in_book
        goal = Goal((float(x), float(y), 0.0), float(z), (float(np.arctan2(hand[1, 0], hand[0, 0])),))
        way = planner.way_down(goal.point, f"the {thing}", goal.height, closing=goal.closing, exact=True)
        with solver.imagine_carrying(thing, point, hand_in_book, solid_size(thing)[1]):
            self._down_to(planner, way[-1].joints, swing)
        return goal

    @staticmethod
    def _down_to(planner, joints: np.ndarray, swing: Swing):
        """From holding the book somewhere to where the swing ends, with the book standing on the table again."""
        end = swing.up[-1]
        return planner.onto(joints, end, "the clear patch in front", CARRY_GAP + planner.solver.at(end)[0][2])

    def _take_hanging(self, arm: str, thing: str, goal: Goal, on_tick: OnTick) -> Result | None:
        """Take a book that stands upright by its top end. None if it hangs from the hand now."""
        if problem := self._opened(arm, on_tick):
            return problem
        reached = self.arms.follow(
            arm,
            f"the {thing}",
            lambda planner, q: planner.to_place(
                q, goal.point, f"the {thing}", goal.height, closing=goal.closing, exact=True
            ),
            on_tick,
            target=thing,
        )
        if not reached.ok:
            return reached
        shut = self.arms.grip(arm, shut=True, on_tick=on_tick)
        if thing in self.arms.pinching(arm):
            self._now_holding(arm, thing)
            return None if shut.ok else shut
        return shut if not shut.ok else Result(False, f"the {arm} hand closed but didn't catch the {thing}")

    def _lay_on_edge(self, arm: str, thing: str, swing: Swing, on_tick: OnTick) -> Result | None:
        """Carry the book that hangs from the hand to a clear patch, and swing it down. None once it lies there."""
        still = f"; the {arm} hand is still holding the {thing}"
        carried = self.arms.follow(
            arm, "the clear patch in front", lambda planner, q: self._down_to(planner, q, swing), on_tick
        )
        if not carried.ok:
            return Result(False, carried.reason + still, carried.error)
        self.arms.arms[arm].load = None  # the table carries most of the weight again
        self._halfway[arm] = Halfway(arm, thing, swing.up, swing.way_out)
        swung = self.arms.follow(
            arm, f"laying the {thing} down", lambda planner, q: [swing.up[::-1]], on_tick, target=thing
        )
        if self.arms.stopped:
            return Result(False, swung.reason + still, swung.error)
        self._halfway.pop(arm, None)
        problem = self._let_go_of(arm, thing, swing.way_out, on_tick)
        if self.arms.stopped:
            return problem
        if not self._wait_until_still(thing, on_tick) or not self._standing(thing):
            return Result(False, f"the {thing} fell over while it was being taken out of the row")
        return problem

    # --- standing up something that lies flat ----------------------------------------------------

    def _lie_of(self, thing: str) -> Lying:
        """Where a book lies, and how far it is turned from straight."""
        length, thick, width = solid_size(thing)
        along = self.eyes.rotation(thing)[:, 0]
        turn = (np.arctan2(along[1], along[0]) + np.pi / 2) % np.pi - np.pi / 2
        x, y, _ = self.eyes.middle(thing)
        return Lying(float(x), float(y), float(turn), length, width, thick)

    def _stand_up(self, arms: list[str], thing: str, spot: str, on_tick: OnTick) -> Result | None:
        """If a book lies flat, stand it up with both hands. None if there is no more to do.

        It ends up upright, as in the row. For anywhere else it is then laid on its long edge, where one hand can take it.
        """
        if thing not in self.eyes.object_names or arms[0] not in L.ARMS or not self._lying(thing):
            return None
        if OBJECTS[thing].flat or thing in self.holding.values():  # cutlery and pens can't stand
            return None
        if refused := self._refusal(arms[0], thing, spot) or self._no_room_to_lie(thing, spot):
            return refused
        if solid_size(thing)[1] < THINNEST:
            return Result(False, f"the {thing} is lying flat, and is too thin to stand up by itself")
        for arm, held in self.holding.items():
            if held:
                return Result(
                    False, f"the {arm} hand is still holding the {held}, and standing a book up takes both"
                )
        for arm in L.ARMS:  # or the arms would count as obstacles for each other
            if not (rested := self.arms.go_home(arm, on_tick)).ok:
                return rested
        lying, nudged = f"the {thing} is lying flat, and ", []
        while True:
            try:
                nudge = self._nudge_before_standing(thing, spot)
            except NoPath as no_way:
                return Result(False, lying + str(no_way))
            if nudge is None:
                break
            if len(nudged) == MOST_NUDGES:
                return Result(False, lying + "couldn't be pushed to where both arms can stand it up")
            again = sum(old.towards == nudge.towards for old in nudged)  # it may have jammed the first time
            if problem := self._push(thing, nudge, again, on_tick):
                return problem if self.arms.stopped else replace(problem, reason=lying + problem.reason)
            nudged.append(nudge)
        if problem := self.tilter.stand_up(thing, on_tick):
            return problem
        if not self._wait_until_still(thing, on_tick) or not self._upright(thing):
            return Result(False, f"the {thing} was lying flat and fell over again while being stood up")
        return None if L.PLACES[spot].row else self._out_of_row(thing, on_tick)

    def _nudge_before_standing(self, thing: str, spot: str) -> Shove | None:
        """The push a flat book needs before both hands can stand it up. None if it can be done right where it lies.

        Both arms reach only the middle part of the table, and there has to be room for a hand on either side and for the
        book in front. So the nearest place is looked for where all of it works, up to where the book goes next. Only the
        first push is returned: afterwards it is looked for again. Raises NoPath if there is no such place.
        """
        taker = L.PLACES[spot].arms[0] if L.PLACES[spot].row else L.ROW_ARM
        origin, rotation = self.eyes.object_pose(thing)[0], self.eyes.rotation(thing)
        problems, tried = [], 0
        for moved, in_the_way in self._places_to_stand_up(thing, taker):
            if in_the_way:
                names = sorted(in_the_way)
                why = f"there is no room to stand it up because of the {' and the '.join(names)}"
                problems.append(NoPath(why, names))
                continue
            if tried == PLACES_TRIED:
                break
            tried += 1
            try:
                first = self._first_push(thing, moved)
                with self.eyes.imagine(thing, origin + moved, rotation):
                    self.tilter.plan(thing)
                    where, upright = self.tilter.standing(thing)
                    for off in (0.0, ENDS_UP_OFF, -ENDS_UP_OFF):  # or it would stand there with no way on
                        with self.eyes.imagine(thing, where + (off, off, 0.0), upright):
                            if L.PLACES[spot].row:
                                self._way_to_take(taker, thing, spot)
                            else:
                                self._way_out_of_row(taker, thing)
            except NoPath as no_way:
                problems.append(no_way)
                continue
            return first
        if not problems:
            raise NoPath(f"the {taker} arm can't reach any place where it could be stood up")
        # What can be moved out of the way is more use to know than what an arm can't reach, and the less, the better.
        raise min(
            problems, key=lambda no_way: len(no_way.blockers) + 2 * (LAPTOP in no_way.blockers) or np.inf
        )

    def _places_to_stand_up(self, thing: str, taker: str) -> list[tuple[np.ndarray, set[str]]]:
        """How far a flat book could be moved first, the shortest way first, and what is seen to be in the way there."""
        book, front = self._lie_of(thing), self.tilter.room_in_front(thing)
        most = book.x + front  # any closer to the user and it would stand over the edge
        xs = [book.x] * (front >= 0) + [x for x in most - LEAST_NUDGE - np.arange(0, 0.4, APART) if x > BACK]
        ys = [book.y] * (abs(book.y) < ASIDE_MOST) + list(np.arange(-0.25, 0.26, APART))
        self.arms.arms[L.ARMS[0]].solver.see(self.eyes.data)
        places, solver = [], self.arms.arms[taker].solver
        origin, standing = self.tilter.standing(
            thing
        )  # and this is where it would then be taken by its top end
        top = origin + standing @ (HOLDS[0][0] - book.length / 2, 0.0, HOLDS[0][1] * OBJECTS[thing].height)
        for x, y in product(xs, ys):
            moved = np.array([x - book.x, y - book.y, 0.0])
            if not any(0 < abs(by) < LEAST_NUDGE for by in moved) and not solver.too_far(top + moved):
                ways = np.abs(moved)
                places.append((ways.sum() + PUSH_COSTS * np.count_nonzero(ways), len(places), moved))
        return [(moved, self.tilter.in_the_way(thing, moved)) for *_, moved in sorted(places)]

    def _first_push(self, thing: str, moved: np.ndarray) -> Shove | None:
        """The first of the one or two pushes that move a book this far. Raises NoPath if they can't both be done."""
        book, problem = self._lie_of(thing), None
        origin, rotation = self.eyes.object_pose(thing)[0], self.eyes.rotation(thing)
        half = (book.half_depth, book.half_width)
        steps = [axis for axis in (1, 0) if moved[axis]]
        if not steps:
            return None
        for order in (steps, steps[::-1])[: len(steps)]:
            shoves, done = [], np.zeros(3)
            try:
                for axis in order:
                    way = float(np.sign(moved[axis]))
                    until = way * ((book.x, book.y)[axis] + moved[axis]) - half[axis]
                    shoves.append(Shove((way, 0.0) if axis == 0 else (0.0, way), until))
                    with self.eyes.imagine(thing, origin + done, rotation):
                        self._can_push(thing, shoves[-1])
                    done[axis] = moved[axis]
                return shoves[0]
            except NoPath as no_way:
                problem = problem or no_way
        raise problem

    def _can_push(self, thing: str, shove: Shove) -> str:
        """The arm that can give a flat book this push. Raises NoPath if neither can, or if something is in the way."""
        if in_the_way := self._in_front_of(thing, shove):
            names = " and the ".join(in_the_way)
            raise NoPath(f"it can't be pushed to where both arms reach it because of the {names}", in_the_way)
        book, problem = self._lie_of(thing), None
        for arm in sorted(L.ARMS, key=lambda arm: abs(L.ARM_BASE[arm][1] - book.y)):
            planner = self.arms.arms[arm].planner
            planner.solver.see(self.eyes.data, target=thing)
            try:
                push(planner, self.arms.data.qpos[self.arms.arms[arm].qpos].copy(), book, shove)
                return arm
            except NoPath as no_way:
                problem = problem or no_way
        raise problem

    def _in_front_of(self, thing: str, shove: Shove) -> list[str]:
        """What a flat book would bump into on the way of this push."""
        solver, book = self.arms.arms[L.ARMS[0]].solver, self._lie_of(thing)
        solver.see(self.eyes.data)
        origin, rotation = self.eyes.object_pose(thing)[0], self.eyes.rotation(thing)
        bumps = set()
        for far in np.arange(0.0, max(shove.far(book), 0.0) + 0.02, 0.02):
            x, y = far * np.array(shove.towards)
            bumps.update(solver.bumps_if_at(thing, origin + (x, y, 0.001), rotation))
        return sorted(bumps)

    def _push(self, thing: str, shove: Shove, again: int, on_tick: OnTick) -> Result | None:
        """Push a flat book along the table. None if the hand did what it could: look where the book is now."""
        try:
            arm = self._can_push(thing, shove)
        except NoPath as no_way:
            return Result(False, str(no_way))
        if problem := self._make_room(arm, on_tick) or self._opened(arm, on_tick):
            return problem
        rise, lean = RISE[min(again, 1)], (*shove.towards, PUSH[min(again, 1)])

        def lean_once_touching() -> None:
            if thing in self.arms.bumps(arm):
                self.arms.lean_on(arm, thing, lean)
            if on_tick:
                on_tick()

        pushed = self.arms.follow(
            arm,
            f"the {thing} to push it",
            lambda planner, q: push(planner, q, self._lie_of(thing), shove, rise),
            lean_once_touching,
            target=thing,
        )
        self.arms.lean_on(arm, None)
        if self.arms.stopped:
            return pushed
        self.arms.follow(arm, "above the table", lambda planner, q: planner.back_up(q), on_tick, target=thing)
        rested = self.arms.go_home(arm, on_tick)
        self.eyes.look(thing)
        return None if rested.ok else rested

    def _opened(self, arm: str, on_tick: OnTick) -> Result | None:
        opened = self.arms.grip(arm, shut=False, on_tick=on_tick)
        return None if opened.ok else opened

    # --- picking up -----------------------------------------------------------------------------

    def _pick(self, arm: str, thing: str, on_tick: OnTick) -> Result | None:
        """Returns None if the object is now in the hand, or a Result saying why it isn't."""
        if self.holding[arm] == thing:  # it may have been stopped while it was being pulled out
            return self._pull_out(arm, thing, on_tick) if self.in_cup(thing) else None
        opened = self.arms.grip(arm, shut=False, on_tick=on_tick)
        if not opened.ok:
            return opened
        where, grip = self.eyes.object_pose(thing)[0].copy(), self._grip
        place, _ = self._where_to_grip(thing, grip)

        def knocked() -> str | None:
            if np.linalg.norm(self.eyes.object_pose(thing)[0] - where) > SLIPPED:
                return f"the {thing} was knocked away"
            if self.arms.landed_on(arm, thing):
                return f"the {arm} hand came down on top of the {thing}"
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
            if not self.arms.stopped and self.arms.bumps(arm):
                # Out of its way first: it may be leaning against the hand, and stand up again by itself.
                self.arms.follow(
                    arm, "above it", lambda planner, q: planner.back_up(q), on_tick, target=thing
                )
                self._wait_until_still(thing, on_tick)
            return reached
        closed = self.arms.grip(arm, shut=True, on_tick=on_tick)
        caught = thing in self.arms.pinching(arm)
        if caught:
            self._now_holding(arm, thing)
        if not closed.ok:
            return closed
        if other := self._caught_too(arm, thing):  # let go while they are still in the cup
            opened = self.arms.grip(arm, shut=False, on_tick=on_tick)
            self._forget(arm)
            if not opened.ok:
                return opened
            return Result(False, f"the {other} stands so close to the {thing} that the hand caught both")
        if not caught:
            return Result(False, f"the {arm} hand closed but didn't catch the {thing}")
        if self.in_cup(thing):
            return self._pull_out(arm, thing, on_tick)
        return self._let_it_droop(arm, thing, on_tick) if grip.droop else None

    def _caught_too(self, arm: str, thing: str) -> str | None:
        """Another piece of cutlery that got stuck between the fingers. They are then further apart than they should be."""
        if not self.in_cup(thing):
            return None
        gap = self.arms.data.qpos[self.arms.arms[arm].solver.fingers].sum()
        others = [name for name in sorted(self.arms.fingering(arm)) if name != thing and self.in_cup(name)]
        return others[0] if others and gap > self._grip.width + TOO_FAR_APART else None

    def _pull_out(self, arm: str, thing: str, on_tick: OnTick) -> Result | None:
        """Pull a fork, spoon or knife straight up out of its cup. None if it is clear of that, and still in the hand."""
        cup = OBJECTS[thing].kept_in
        higher = self.eyes.object_pose(cup)[0][2] + OBJECTS[thing].height + PAST_THE_CUP
        far = float(higher - self.eyes.object_pose(thing)[0][2])
        out = self.arms.follow(
            arm, f"above the {cup}", lambda planner, q: planner.pull_out(q, far), on_tick, target=thing
        )
        # It leaned in the cup and may hang straight now. So what counts is that the fingers are still around it.
        if thing not in self.arms.pinching(arm):
            self._forget(arm)
            return Result(False, f"the {thing} slipped out of the {arm} hand")
        self._now_holding(arm, thing)
        if out.ok:
            return None
        return Result(False, f"{out.reason}; the {arm} hand is still holding the {thing}", out.error)

    def _let_it_droop(self, arm: str, thing: str, on_tick: OnTick) -> Result | None:
        """Lift something held by its rim just off the table, and see how it hangs. None if it is still in the hand."""
        lifted = self.arms.follow(
            arm, "just above the table", lambda planner, q: planner.lift_by(q, LET_HANG), on_tick
        )
        # It may hang steeper than worked out. So what counts is that the fingers are still around it.
        if thing not in self.arms.pinching(arm):
            self._forget(arm)
            return Result(False, f"the {thing} slipped out of the {arm} hand")
        self._now_holding(arm, thing)
        if lifted.ok:
            return None
        return Result(False, f"{lifted.reason}; the {arm} hand is still holding the {thing}", lifted.error)

    def _in_hand(self, arm: str, thing: str) -> bool:
        """Is the object still where it was in the hand when the fingers closed on it?"""
        return self._crept(arm, thing) < SLIPPED

    def _crept(self, arm: str, thing: str) -> float:
        """How far the object has moved in the hand since it was last looked at, in metres."""
        solver, data = self.arms.arms[arm].solver, self.eyes.data
        hand = data.site_xmat[solver.site].reshape(3, 3)
        offset = hand.T @ (data.body(thing).xpos - data.site_xpos[solver.site])
        if self._hangs(
            arm
        ):  # it may swing a little between the fingers, as long as they stay in the same place on it
            place = -data.body(thing).xmat.reshape(3, 3).T @ hand @ offset
            return float(np.linalg.norm(place + solver.held_turn.T @ solver.held_offset))
        return float(np.linalg.norm(offset - solver.held_offset))

    def _held_otherwise(self, arm: str) -> bool:
        """Does it sit in the hand differently from how the goal was planned? Gripped off its middle, a thing tilts.

        For cutlery and pens, always yes: laid down that thin, even a fifth of a degree makes a corner touch the table.
        """
        if OBJECTS[self.holding[arm]].flat:
            return True
        solver, (offset, turn) = self.arms.arms[arm].solver, self._planned_hold
        turned = np.arccos(np.clip((np.trace(turn.T @ solver.held_turn) - 1) / 2, -1, 1))
        return bool(np.linalg.norm(offset - solver.held_offset) > CREPT or turned > TILTED)

    def _notice_losses(self) -> None:
        for arm, thing in self.holding.items():
            if thing and self.lane in (None, arm) and not self._in_hand(arm, thing):
                self._forget(arm)

    def _forget(self, arm: str) -> None:
        if self.holding[arm]:
            self.eyes.look(self.holding[arm])
        self.holding[arm] = self.arms.arms[arm].load = None
        self.arms.arms[arm].solver.let_go()

    # --- putting down ---------------------------------------------------------------------------

    def _travel_height(self, goal: Goal) -> float:
        """How high the hand crosses the table while carrying the object."""
        held_at = goal.height - (SET_DOWN_GAP if goal.point[2] == 0 else -INTO_CONTAINER)
        return max(TRAVEL_HEIGHT, CARRY_GAP + held_at)

    def _way_across(self, planner, joints: np.ndarray, spot: str):
        """From picking something up to letting it go."""
        return self._carry_to(planner, joints, spot, self._goal)

    def _carry_to(self, planner, joints: np.ndarray, spot: str, goal: Goal):
        """Up, across and down to where the hand lets go."""
        return planner.to_place(
            joints,
            goal.point,
            spot,
            goal.height,
            self._travel_height(goal),
            goal.closing,
            goal.closing is not None,
            goal.tip,
            from_here=goal.hangs,
        )

    def _place(self, arm: str, thing: str, spot: str, on_tick: OnTick) -> Result:
        """Carry what is in the hand to a spot and let go. If it can't even be lifted from here, let go of it again."""
        result, held = (
            self._carry_over(arm, thing, spot, on_tick),
            f"; the {arm} hand is still holding the {thing}",
        )
        if result.ok or self.arms.stopped or self.holding[arm] != thing or arm in self._halfway:
            return result
        if abs(self.eyes.bottom(thing)) > ON_TABLE:
            return result
        # The hand has closed on it in a way that leads nowhere. Taken again after a new look, it may well work.
        return self._put_back(arm, thing, on_tick) or replace(result, reason=result.reason.removesuffix(held))

    def _carry_over(self, arm: str, thing: str, spot: str, on_tick: OnTick) -> Result:
        def now() -> np.ndarray:
            return self.arms.data.qpos[self.arms.arms[arm].qpos].copy()

        if not self._goal.hangs and self._held_otherwise(arm):
            self.arms.arms[arm].solver.see(self.eyes.data)
            try:
                self._goal = self._find_room(arm, thing, spot, now())
            except NoPath as no_way:
                return Result(False, f"{no_way}; the {arm} hand is still holding the {thing}")

        def dropped() -> str | None:
            return None if self._in_hand(arm, thing) else f"the {thing} slipped out of the {arm} hand"

        goal, tipping = self._goal, []

        def way(planner, q):
            legs = self._way_across(planner, q, spot)
            tipping[:] = [legs[-1]]
            return legs

        # Things creep a little between the fingers on the way. So above the spot, look again how this one is held.
        last = 2 if goal.tip else 1
        carried = self.arms.follow(
            arm, spot, lambda planner, q: way(planner, q)[:-last], on_tick, watch=dropped
        )
        if carried.ok:
            if OBJECTS[thing].flat or self._crept(arm, thing) > CREPT:
                self._now_holding(arm, thing)
                self.arms.arms[arm].solver.see(self.eyes.data)
                if not goal.hangs:
                    try:
                        goal = self._goal = self._find_room(arm, thing, spot, now())
                    except NoPath as no_way:
                        return Result(False, f"{no_way}; the {arm} hand is still holding the {thing}")
            tipping.clear()
            carried = self.arms.follow(arm, spot, way, on_tick, watch=dropped)
        if goal.tip and tipping and not carried.ok and not dropped():
            off = np.abs(tipping[0] - self.arms.data.qpos[self.arms.arms[arm].qpos]).max(axis=1)
            if off.argmin() > 0 and off.min() < NEARLY:
                self._halfway[arm] = Halfway(arm, thing, tipping[0])
        if not carried.ok:
            if dropped():
                self._forget(arm)
                return carried
            return Result(
                False, f"{carried.reason}; the {arm} hand is still holding the {thing}", carried.error
            )
        on_table = not goal.tip and not goal.hangs and goal.point[2] == 0
        if on_table and self.arms.came_down_on(arm, thing):
            # Something is closer than it looked. Let go here, and a mug leans on it.
            return Result(
                False,
                f"the {thing} came down on something at {spot}; the {arm} hand is still holding the {thing}",
            )
        light = bool(goal.tip and OBJECTS[thing].flat)
        apart = float(self.arms.data.qpos[self.arms.arms[arm].solver.fingers].max()) + self._crack(thing)
        opened = self.arms.grip(arm, shut=False, on_tick=on_tick, **({"apart": apart} if light else {}))
        self._forget(arm)
        if not opened.ok:
            return opened
        clear = self.arms.follow(
            arm,
            f"above {spot}",
            lambda planner, q: planner.back_off(q) if goal.tip else planner.back_up(q),
            on_tick,
            target=thing,
        )
        if light and (problem := self._opened(arm, on_tick)):
            return problem
        if not clear.ok:
            return Result(False, f"the {thing} was let go at {spot}, but {clear.reason}")
        if not self._wait_until_still(thing, on_tick):
            return Result(False, f"the {thing} was let go at {spot}, but it is still moving")
        return self._check(thing, spot)

    def _crack(self, thing: str) -> float:
        """How much further each finger opens to let go of something light."""
        steep, thick = np.arcsin(min(abs(self.eyes.rotation(thing)[2, 2]), 1.0)), solid_size(thing)[1]
        needs = PADS * np.tan(steep) + thick / np.cos(steep) - thick
        return float(np.clip(needs / 2 + 0.001, A_CRACK, 2 * A_CRACK))

    def _wait_until_still(self, thing: str, on_tick: OnTick) -> bool:
        """Wait for it to stop moving, and then have a new look at it."""
        data, end = self.arms.data, self.arms.data.time + SETTLE_TIME
        dof = self.arms.model.body(thing).dofadr[0]
        while data.time < end:
            if np.abs(data.qvel[dof : dof + 6]).max() < 0.02:
                self.eyes.look(thing)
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
        if lower := self.stacking.lies_on(thing):
            return ON_TOP + lower
        if thing == L.CHARGER and self.eyes.plugged_in:
            return L.POWER
        return next((spot for spot in L.SPOTS if self._check(thing, spot).ok), None)

    def posture(self, thing: str) -> str | None:
        """How an object rests, if that is worth telling: upright is normal, except for things that can lie flat."""
        if self._lying(thing):
            return "lying flat"
        if self._upright(thing):
            return "standing upright"
        if OBJECTS[thing].flat:
            return None
        if not self._standing(thing):
            return "fallen over"
        return "standing on its edge" if OBJECTS[thing].lies else None

    def _at(self, spot: str) -> str:
        return f"in the {spot}" if L.PLACES[spot].is_container else f"on {spot}"

    def _check(self, thing: str, spot: str) -> Result:
        """Look at where the object really is and compare that with where it should be."""
        position, middle, rest = (
            self.eyes.object_pose(thing)[0],
            self.eyes.middle(thing),
            rest_at(thing, spot),
        )
        lying = lies_there(thing, spot)
        error = L.off_by(spot, middle, OBJECTS[thing].radius, **self._how(thing, spot))
        if L.PLACES[spot].is_container:
            if L.is_inside(spot, position):
                return Result(True, f"the {thing} is {self._at(spot)}")  # anywhere inside will do
            return Result(False, f"the {thing} missed the {spot}", error)
        if position[2] < -0.05:
            return Result(False, f"the {thing} fell off the table", error)
        lean, turned = rest.misses(self.eyes.rotation(thing))
        if lean > UPRIGHT:
            what = "isn't lying flat with the right side up" if lying else "fell over"
            return Result(False, f"the {thing} {what} near {spot}", error)
        if error > ON_SPOT or abs(self.eyes.bottom(thing)) > 0.01:
            return Result(False, f"the {thing} ended up {error * 100:.1f} cm away from {spot}", error)
        if turned > rest.within:
            return Result(
                False, f"the {thing} is on {spot} but turned {turned:.0f} degrees the wrong way", error
            )
        return Result(True, f"the {thing} is {self._at(spot)}", error)
