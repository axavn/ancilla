"""Taking the top napkin off the stack.

Fingers can't get under a napkin, just as they can't get under a flat book, and the trick is the same:
  1. press on it with both fingertips and slide it until its front sticks out over the edge of the table. Fingertips are
     rougher than paper, so only the top one comes along;
  2. pinch what sticks out from the side and swing it up, so that it hangs from the hand (`pinch` in flat.py).

This file only plans the first part. Mover carries it out and checks the result.
"""

from itertools import product

import numpy as np

from . import layout as L
from .flat import EDGE, Lying
from .objects import NAPKINS
from .paths import Legs, NoPath, Planner
from .reach import JOINT_MARGIN, Reach, hand_down

STACK = "napkins"  # what the loose ones lie on
SLIDES_TO = 0.063  # this much of it has to stick out over the edge...
ENOUGH = 0.0585  # ...and with less, the hand would hit the table
TIPS = 0.0044  # the fingertips are this far below the grip point
ABOVE = 0.002  # the hand stops here first
SINK = 0.0015  # it aims this far below the surface, and so keeps touching it
PRESS = 3.0  # newtons, straight down
WHERE = tuple(
    product((0.0, -0.03, 0.03, -0.05), (0.0, -0.02, 0.02))
)  # from its middle: closer or further, and aside
ACROSS = np.pi / 2  # the fingertips side by side, seen from the chair, so that the napkin goes straight


def on_stack(eyes, thing: str) -> bool:
    if STACK not in eyes.object_names or thing not in NAPKINS:
        return False
    away = np.linalg.norm((eyes.middle(thing) - eyes.middle(STACK))[:2])
    return bool(eyes.bottom(thing) > L.STACK_HEIGHT - L.NAPKIN_THICK / 2 and away < 0.09)


def on_top_of(eyes, thing: str) -> str | None:
    """The napkin that lies on this one, if there is one. The very top one, if there are several."""
    stacked = [name for name in eyes.object_names if on_stack(eyes, name)]
    top = max(stacked, key=lambda name: eyes.middle(name)[2], default=thing)
    return None if top == thing else top


def slide(planner: Planner, joints: np.ndarray, napkin: Lying) -> tuple[Legs, np.ndarray]:
    """The way to just above the napkin, and then the poses that press on it and slide it out over the edge."""
    solver, problem = planner.solver, None
    solver.ignored |= np.isin(solver.owner, (STACK, *NAPKINS))
    top, far = napkin.on + napkin.thick, SLIDES_TO - napkin.sticks_out + 0.003
    for closer, aside in WHERE:
        start = (napkin.x + closer, napkin.y + aside, top)
        try:
            legs = planner.to_place(joints, start, "the napkins", TIPS + ABOVE, closing=(ACROSS,))
        except NoPath as no_way:
            problem = problem or no_way
            continue
        path = [Reach(legs[-1][-1], 0.0, JOINT_MARGIN)]
        for along in (0.0, *np.linspace(0, far, 13)[1:]):
            at = np.array(start) + (along, 0, TIPS - SINK)
            pose = solver.solve(path[-1].joints, at, hand_down(ACROSS))
            if pose is None or pose.margin < JOINT_MARGIN or solver.touching():
                break
            if np.abs(pose.joints - path[-1].joints).max() > np.radians(15):
                break
            path.append(pose)
        else:
            return legs, np.array([pose.joints for pose in path])
    raise problem or NoPath(f"the {planner.arm} arm can't slide the top napkin over the edge of the table")


def slid(napkin: Lying) -> Lying:
    """Where it lies after that."""
    return Lying(
        EDGE + SLIDES_TO - napkin.length / 2,
        napkin.y,
        napkin.turn,
        napkin.length,
        napkin.width,
        napkin.thick,
        napkin.on,
    )
