"""Shares a list of moves out between the two arms, so that both can work at the same time.

Whenever an arm is free, it gets the next move on the list that it can do by itself and that keeps clear of the other arm.
So nobody has to wait for the language model between two moves: it hands over its whole plan at once, and hears afterwards
how each of them went.

Some moves need both arms: the laptop, and books that have to be stood up or laid down. Those are done one at a time, with
nothing else going on. So is everything that neither arm can do by itself right now, because Mover knows more ways, and
gives better reasons.

Each move runs in a thread of its own, but never two at once: they take turns between two ticks of the clock, always in
the same order. So the same desk still gives the same result every time.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from . import layout as L
from .arms import Result
from .both_hands import LAPTOP
from .mover import Mover, OnTick
from .objects import OBJECTS, is_book
from .paths import NoPath
from .scene import HOME
from .traffic import LOOK_AGAIN, Sweep, Traffic

AT_REST = 0.05  # radians
IN_FRONT = ("table_left", "table_centre", "table_right")
MIDDLE = "middle"  # where one arm sets something down for the other

OnDone = Callable[["Job"], None] | None


@dataclass(eq=False)
class Job:
    """One move that somebody asked for."""

    thing: str
    spot: str
    result: Result | None = None
    halfway: bool = False  # one arm has set it down in the middle, and it is the other one's turn
    alone: bool = False  # it went wrong once, so now it is done with nothing else going on
    by: list[str] = field(default_factory=list)  # which arms did it
    seconds: float = 0.0  # when it was done, counted from the start of the list


@dataclass
class _Plan:
    job: Job
    spot: str  # the middle, if this arm only passes it on
    sweeps: tuple[list[Sweep], list[Sweep], list[Sweep]]  # there, across, and back to rest
    start: np.ndarray  # where the arm was when it was made
    choices: tuple  # how it is held and let go of, for the Mover


class _Over(BaseException):
    """The list was abandoned."""


class _Turn:
    """Something an arm does, in a thread that only runs when it is told to, up to the next tick."""

    def __init__(self, arms, work: Callable[[], Result]):
        self.arms, self.work = arms, work
        self.result: Result | None = None
        self.error: BaseException | None = None
        self.over = False
        self._go, self._done = threading.Semaphore(0), threading.Semaphore(0)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        me = threading.get_ident()
        self.arms.turns[me] = self._wait
        self._go.acquire()
        try:
            if not self.over:
                self.result = self.work()
        except _Over:
            pass
        except BaseException as error:  # noqa: BLE001 - raised again in the thread that waits for this one
            self.error = error
        finally:
            del self.arms.turns[me]
            self._done.release()

    def _wait(self) -> None:
        self._done.release()
        self._go.acquire()
        if self.over:
            raise _Over

    def go(self) -> bool:
        """Let it work until it needs time to pass. True once it has finished."""
        self._go.release()
        self._done.acquire()
        if self.error:
            raise self.error
        return self.result is not None

    def abandon(self) -> None:
        if self.result is None and self.error is None:
            self.over = True
            self._go.release()
            self._thread.join()


class Together:
    def __init__(self, mover: Mover, take_turns: bool = False):
        """With `take_turns` only one arm works at a time, in the same order. That is to measure what the second one adds."""
        self.mover, self.arms, self.take_turns = mover, mover.arms, take_turns
        self.half = {arm: mover.one_arm(arm) for arm in L.ARMS}
        self.traffic = Traffic({arm: self.arms.arms[arm].solver for arm in L.ARMS}, self._joints)
        self.jobs: list[Job] = []
        self.at_work: dict[str, tuple[_Turn, Job | None]] = {}
        self.changes = 0  # goes up whenever something has been moved: then every plan has to be made again
        # This arm can't do that job, as things were at that change.
        self._no_use: dict[tuple[str, int], int] = {}
        self._plans: dict[tuple[str, int], tuple[int, _Plan]] = {}
        # When an arm last looked for work, and at which change.
        self._looked: dict[str, tuple[float, int]] = {}
        self._stuck = False
        self._alone: Job | None = None  # what is being done with nothing else going on
        self.both_moving = 0.0  # seconds

    def do(self, moves: list[tuple[str, str]], on_tick: OnTick = None, on_done: OnDone = None) -> list[Job]:
        """Do all of these, in this order as far as it matters. The jobs that come back say what became of each."""
        self.jobs, began = [Job(thing, spot) for thing, spot in moves], self.arms.data.time
        self._no_use.clear()
        self._plans.clear()
        done: set[int] = set()
        with self.arms.command():
            try:
                if problem := self.mover._undo_halfway(on_tick):
                    for job in self.jobs:
                        job.result = problem
                self.mover.look()
                while any(job.result is None for job in self.jobs):
                    if self.arms.stopped and not self.at_work:
                        for job in self.jobs:
                            job.result = job.result or Result(False, "stopped before this move began")
                    elif not self._at_the_same_time(on_tick):
                        self._one_with_both(on_tick)
                    for k, job in enumerate(self.jobs):
                        if job.result and k not in done:
                            done.add(k)
                            job.seconds = self.arms.data.time - began
                            if on_done:
                                on_done(job)
                while self.at_work:  # an arm that is still on its way back
                    self._pass_time(on_tick)
            finally:
                self._share(False)
                for turn, _ in self.at_work.values():
                    turn.abandon()
                self.at_work.clear()
        return self.jobs

    def doing(self) -> str:
        """What is going on right now, for people who are watching."""
        if self._alone:
            return f"both: {self._alone.thing} to {self._alone.spot}"
        jobs = [(arm, job) for arm, (_, job) in sorted(self.at_work.items()) if job]
        return ", ".join(f"{arm} arm: {job.thing} to {job.spot}" for arm, job in jobs)

    # --- both at once -----------------------------------------------------------------------------

    def _share(self, on: bool) -> None:
        """Both arms are at work from now on, or no longer."""
        self.arms.traffic = self.traffic if on else None
        for arm in L.ARMS:
            other = next(name for name in L.ARMS if name != arm)
            self.arms.arms[arm].solver.other_hand = (
                (lambda other=other: self.mover.holding[other]) if on else None
            )

    def _at_the_same_time(self, on_tick: OnTick) -> bool:
        """Give the free arms work and let one moment pass. False if there is nothing that one arm can do by itself."""
        self._share(True)
        before = [(job.result, job.halfway) for job in self.jobs]
        self._notice_rest()
        if not self.arms.stopped and not (self.take_turns and self.at_work):
            for arm in L.ARMS:
                if arm not in self.at_work and not (self.take_turns and self.at_work):
                    self._give_work(arm)
        if self.at_work:
            self._pass_time(on_tick)
            return True
        self._share(False)
        # Something turned out to be where it should be already: then look once more what there is to do.
        return before != [(job.result, job.halfway) for job in self.jobs]

    def _pass_time(self, on_tick: OnTick) -> None:
        self.traffic.idle = {arm for arm in L.ARMS if arm not in self.at_work}
        for arm in [arm for arm in L.ARMS if arm in self.at_work]:
            turn, job = self.at_work[arm]
            if turn.go():
                del self.at_work[arm]
                self._finish(arm, job, turn.result)
        self.arms.tick()
        self.both_moving += 0.02 * all(self.arms.arms[arm].legs for arm in L.ARMS)
        if on_tick:
            on_tick()

    def _joints(self, arm: str) -> np.ndarray:
        return self.arms.data.qpos[self.arms.arms[arm].qpos].copy()

    def _at_rest(self, arm: str) -> bool:
        return bool(np.abs(self._joints(arm) - HOME).max() < AT_REST)

    def _notice_rest(self) -> None:
        for arm in L.ARMS:
            if arm not in self.at_work and self._at_rest(arm):
                self.traffic.now[arm], self.traffic.later[arm] = None, []
                self.traffic.resting.add(arm)
            elif arm not in self.at_work and self.traffic.now[arm] is None:
                self.traffic.resting.discard(arm)
                self.traffic.now[arm] = self.traffic.outlines[arm].sweep([self._joints(arm)[None]])

    def _give_work(self, arm: str) -> None:
        """Start the next job this arm can do, or send it back to rest so that it isn't in the way."""
        when, changes = self._looked.get(arm, (-1.0, -1))
        if changes == self.changes and self.arms.data.time - when < LOOK_AGAIN * 0.02 or self._stuck:
            return
        self._looked[arm] = self.arms.data.time, self.changes
        for k in self._next_for(arm):
            plan = self._plan(arm, k)
            if plan and self.traffic.clear(arm, [sweep for part in plan.sweeps for sweep in part]):
                self._start(arm, plan)
                return
        if not self._at_rest(arm) and not self.mover.holding[arm]:
            self.traffic.retreating.add(arm)
            self.at_work[arm] = _Turn(self.arms, lambda: self.arms.go_home(arm)), None

    def _next_for(self, arm: str) -> list[int]:
        """The jobs that this arm may begin now, the first one first."""
        found, waiting = [], False
        busy = [job for _, job in self.at_work.values() if job]
        for k, job in enumerate(self.jobs):
            if job.result:
                continue
            earlier = [other for other in self.jobs[:k] if other.result is None]
            # The same thing twice, or one after another on the same spot, stays in order.
            if job in busy or any(job.thing == other.thing or job.spot == other.spot for other in earlier):
                waiting |= job not in busy
                continue
            # What goes in front of the person may not jump the queue. It would be in the way of the rest: a book needs an
            # empty table there to be stood up.
            clears = job.spot not in IN_FRONT
            tried = self._no_use.get((arm, k)) == self.changes
            if (clears or not waiting) and not tried and not self._takes_both(job):
                found.append(k)
            waiting = True
        return sorted(found, key=lambda k: self._urgency(arm, self.jobs[k]))

    def _urgency(self, arm: str, job: Job) -> int:
        """What the other arm set down in the middle comes first, and then what the other arm is going to wait for."""
        if job.halfway:
            return 0
        return 1 if arm not in L.SPOTS[job.spot].arms and self._is_near(arm, job.thing) else 2

    def _is_near(self, arm: str, thing: str) -> bool:
        """Is this the arm on that side of the table?"""
        y = self.mover.eyes.middle(thing)[1]
        return arm == min(L.ARMS, key=lambda name: abs(L.ARM_BASE[name][1] - y))

    def _takes_both(self, job: Job) -> bool:
        thing, eyes = job.thing, self.mover.eyes
        unplug = thing == L.CHARGER and eyes.plugged_in
        if job.alone or unplug or thing not in eyes.object_names or job.spot not in L.SPOTS:
            return True
        row = bool(L.SPOTS[job.spot].row)
        return is_book(thing) and (row or not self.mover._standing(thing)) or thing == LAPTOP

    def _plan(self, arm: str, k: int) -> _Plan | None:
        """How this arm would do a job, or its half of it. None if it can't."""
        changes, plan = self._plans.get((arm, k), (-1, None))
        if changes == self.changes and np.abs(plan.start - self._joints(arm)).max() < AT_REST:
            half = self.half[arm]
            half._grip, half._closing, half._exact, half._goal, half._planned_hold = plan.choices
            return plan
        job, half = self.jobs[k], self.half[arm]
        solver, planner = self.arms.arms[arm].solver, self.arms.arms[arm].planner
        planner.curious = False
        try:
            for spot in (job.spot, *(() if job.halfway else (MIDDLE,))):
                if self.mover.holding[arm] not in (None, job.thing) or not self._within_reach(
                    solver, job.thing, spot
                ):
                    continue
                if spot == MIDDLE and not self._can_pass(arm, k):
                    continue
                refused = half.can_move(job.thing, spot)
                if refused is not None and refused.ok:
                    if spot == job.spot:
                        job.result = refused
                        return None
                    job.halfway = True
                    return None
                if refused is None:
                    choices = half._grip, half._closing, half._exact, half._goal, half._planned_hold
                    plan = _Plan(job, spot, half.trip(job.thing, spot), self._joints(arm), choices)
                    self._plans[arm, k] = self.changes, plan
                    return plan
        except NoPath:
            pass
        finally:
            planner.curious = True
        self._no_use[arm, k] = self.changes
        return None

    def _within_reach(self, solver, thing: str, spot: str) -> bool:
        """Not ruled out at once by how far the arm can stretch."""
        at, (x, y, z) = self.mover.eyes.middle(thing), L.PLACES[spot].position
        return not solver.too_far(at) and not solver.too_far((x, y, max(z, 0.05)))

    def _can_pass(self, arm: str, k: int) -> bool:
        """Is setting it down in the middle of any use? Only if this arm can't take it all the way, and the other one can."""
        job, other = self.jobs[k], next(name for name in L.ARMS if name != arm)
        if OBJECTS[job.thing].flat or any(j.halfway and j.result is None for j in self.jobs):
            return False
        solver = self.arms.arms[other].solver
        x, y, z = L.PLACES[job.spot].position
        if solver.too_far((x, y, max(z, 0.05))) or self.mover.holding[other]:
            return False
        if not self._is_near(arm, job.thing):
            return False
        asked = self._no_use.get((other, k)) == self.changes or solver.too_far(
            self.mover.eyes.middle(job.thing)
        )
        if not asked:
            if other in self.at_work or self._plan(other, k):
                return False  # it can do all of it, or can't be asked yet
            self.arms.arms[arm].planner.curious = False
        half = self.half[other]
        return any(
            half._no_way_in(other, job.thing, job.spot, grip) is None
            for grip in half._grips(job.thing, job.spot, passed_on=True)
        )

    def _start(self, arm: str, plan: _Plan) -> None:
        half, job, traffic = self.half[arm], plan.job, self.traffic
        job.by.append(arm)

        def work() -> Result:
            sweeps = plan.sweeps
            for attempt in range(self.mover.tries):
                if attempt:
                    half._notice_losses()
                    self.mover.eyes.look(but=(*self.mover.holding.values(), *self._busy_things(arm)))
                    if (refused := half.can_move(job.thing, plan.spot)) is not None:
                        return refused
                    try:
                        sweeps = half.trip(job.thing, plan.spot)
                    except NoPath as no_way:
                        return Result(False, str(no_way))
                _, over, back = sweeps
                traffic.later[arm] = [*over, *back]
                result = half._pick(arm, job.thing, None)
                if result is None:
                    traffic.later[arm] = back
                    result = half._place(arm, job.thing, plan.spot, None)
                if result.ok or self.arms.stopped:
                    break
            return result

        way_in, over, back = plan.sweeps
        traffic.now[arm] = traffic.outlines[arm].sweep([self._joints(arm)[None]])
        traffic.later[arm] = [*way_in, *over, *back]
        traffic.resting.discard(arm)
        self.at_work[arm] = _Turn(self.arms, work), job

    def _busy_things(self, arm: str) -> list[str]:
        """What the other arm is after: it has made its plans from what it has seen."""
        return [job.thing for name, (_, job) in self.at_work.items() if name != arm and job]

    def _finish(self, arm: str, job: Job | None, result: Result) -> None:
        self.changes += 1
        self.traffic.now[arm] = self.traffic.outlines[arm].sweep([self._joints(arm)[None]])
        if job is None:
            self.traffic.retreating.discard(arm)
            self._stuck = not result.ok  # then the rest is done one at a time, which starts by making room
            return
        if result.ok and self.mover._check(job.thing, job.spot).ok:
            job.result = result
        elif result.ok:
            job.halfway = True
        elif self.arms.stopped:
            job.result = result
        else:
            job.alone = True

    # --- one at a time ----------------------------------------------------------------------------

    def _one_with_both(self, on_tick: OnTick) -> None:
        held = self.mover.holding.values()
        left = [job for job in self.jobs if job.result is None]
        job = min(left, key=lambda job: job.thing not in held)  # empty the hands first
        self._stuck = False
        self.traffic.now, self.traffic.later = dict.fromkeys(L.ARMS), {arm: [] for arm in L.ARMS}
        self._alone = job
        try:
            job.result = self.mover.put(job.thing, job.spot, on_tick)
        finally:
            self._alone = None
        job.by.append("both")
        self.changes += 1
