"""Turning the desk lamp on and off, by pressing the button on its cord."""

import numpy as np

from . import layout as L
from .arms import Result
from .mover import TIPS, Mover, OnTick
from .paths import Legs, NoPath, Planner
from .reach import JOINT_MARGIN, THIN, Reach

ARM = "left"  # the lamp stands in its corner
ABOVE = 0.004  # the hand stops here first
DEEP = 0.007  # and then aims this far below the top of the button, which only goes down 3 mm. That gives the push
ALONG_CORD = (0.0, np.pi / 2)  # which way the two fingers stand, side by side


def switch(mover: Mover, on: bool, on_tick: OnTick = None) -> Result:
    """Have the light on, or off. Whether it worked is judged by the light, not by the push."""
    return mover.extra(lambda: _once(mover, on, on_tick), on_tick)


def _once(mover: Mover, on: bool, on_tick: OnTick) -> Result:
    arms, eyes, word = mover.arms, mover.eyes, "on" if on else "off"
    if eyes.lamp_on == on:
        return Result(True, f"the lamp is {word}")
    if problem := mover.needs_free(ARM, "the switch") or mover.make_room(ARM, on_tick):
        return problem

    def above(planner: Planner, q: np.ndarray) -> Legs:
        with closed(planner):
            return planner.to_place(
                q, L.LAMP_SWITCH, "the switch of the lamp", TIPS + ABOVE, closing=ALONG_CORD
            )

    shut = arms.grip(ARM, shut=True, on_tick=on_tick)  # both fingertips together, as one finger
    if not shut.ok:
        return shut
    done = arms.follow(ARM, "the switch of the lamp", above, on_tick, target=L.LAMP_BUTTON)
    if done.ok:
        done = arms.follow(ARM, "the bottom of the button", _push, on_tick, target=L.LAMP_BUTTON)
        if arms.stopped:
            return done
        arms.follow(
            ARM, "above the switch", lambda planner, q: planner.back_up(q), on_tick, target=L.LAMP_BUTTON
        )
    if arms.stopped:
        return done
    arms.go_home(ARM, on_tick)
    arms.grip(ARM, shut=False, on_tick=on_tick)
    if eyes.lamp_on == on:
        return Result(True, f"the lamp is {word}")
    if arms.stopped or not done.ok and done.reason:
        return Result(False, f"the lamp is not {word} yet: {done.reason}")
    return Result(False, f"the button was pressed, but the lamp isn't {word}")


def _push(planner: Planner, q: np.ndarray) -> Legs:
    """Straight down on the button, and back up again."""
    solver = planner.solver
    with closed(planner):
        solver.ignored |= np.isin(solver.owner, (L.LAMP_BUTTON, "lamp"))  # aimed at below the case it sits on
        at, rotation = solver.at(q)
        here = Reach(q, 0.0, max(solver.room(q), JOINT_MARGIN))
        down = solver.straight_line(here, at, at - (0, 0, ABOVE + DEEP), rotation, steps=4)
    if down is None:
        raise NoPath(f"the {planner.arm} arm can't press the button from there")
    path = np.array([pose.joints for pose in down])
    return [path, path[::-1]]


class closed:
    """Plan for a moment as if the fingers were shut, instead of wide open."""

    def __init__(self, planner: Planner):
        self.solver = planner.solver

    def __enter__(self) -> None:
        self.before = self.solver.data.qpos[self.solver.fingers].copy()
        self.solver.data.qpos[self.solver.fingers] = THIN / 2

    def __exit__(self, *_) -> None:
        self.solver.data.qpos[self.solver.fingers] = self.before
