"""Works out how to take hold of an object from its shape alone, so that nobody has to write it down.

Imagine the two fingertips coming in from either side. For many hand directions and heights, rays are shot at the
object from both sides, spread over the size of a fingertip. Where they hit tells how far apart the fingers
would end up and how much of each fingertip would touch. Whatever fits is ranked, best first.

This is geometry only. The planner then finds out whether an arm can get there, and scripts/check_grips.py lifts
every object for real.
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import cache

import mujoco
import numpy as np

from .objects import OBJECTS, add_object

WIDEST = 0.076  # the fingers open 8 cm; leave 2 mm either side
PALM = 0.034  # an object may stick up this far above the grip point: the palm is 2 mm further...
ROOMY = 0.026  # ...so if it can be avoided, no more than this
PAD_BELOW, PAD_ABOVE, PAD_HALF = 0.0044, 0.0126, 0.0075  # what a fingertip covers around the grip point
LOWEST = 0.006  # the fingertips end 4.4 mm below the grip point, and mustn't scrape the table
TOUCHES = 0.0015  # parts of the surface this much further in still count as touched
ENOUGH = 0.6  # at least this share of each fingertip has to touch
FAR = 0.3
HOLLOW = 0.02  # how far off the middle to look for a grip


@dataclass(frozen=True)
class Grip:
    """How a hand pointing straight down takes hold of an object that is standing up."""

    height: float  # how far above the object's base the fingers close
    width: float  # how far apart they are once they have
    # The direction they close along, in radians from the object's own x axis. None means any, for round things.
    across: float | None = None
    offset: tuple[float, float] = (0.0, 0.0)  # from the object's middle, in its own x and y


@cache
def _alone(name: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """The object by itself, standing at the origin."""
    root = ET.fromstring("<mujoco><asset/><worldbody/></mujoco>")
    add_object(name, root.find("worldbody"), root.find("asset"))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def solid_size(name: str) -> tuple[float, float, float]:
    """How long the object's solid shape is along its own x, y and z."""
    model, data = _alone(name)
    solid = np.flatnonzero(model.geom_contype)
    middle, half = model.geom_aabb[solid, :3], model.geom_aabb[solid, 3:]
    turned = data.geom_xmat[solid].reshape(-1, 3, 3)
    centre = data.geom_xpos[solid] + np.einsum("gij,gj->gi", turned, middle)
    reach = np.einsum("gij,gj->gi", np.abs(turned), half)
    return tuple(float(v) for v in (centre + reach).max(0) - (centre - reach).min(0))


def _surface(name: str, along: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """How far from the middle the object's solid surface is, for rays coming in along `-along`. nan is a miss."""
    model, data = _alone(name)
    solid, hit = np.array([1, 0, 0, 0, 0, 0], np.uint8), np.zeros(1, np.int32)
    found = []
    for start in starts:
        gone = mujoco.mj_ray(model, data, start + FAR * along, -along, solid, 1, -1, hit)
        found.append(FAR - gone if gone >= 0 else np.nan)
    return np.array(found)


def _try(name: str, angle: float, height: float, aside: float) -> tuple[float, Grip] | None:
    """The grip with the fingers closing along this direction, and how good it is, or None if it won't work."""
    along, side = np.array([np.cos(angle), np.sin(angle), 0]), np.array([-np.sin(angle), np.cos(angle), 0])
    spread = np.linspace(-PAD_HALF, PAD_HALF, 5)
    tall = np.linspace(-PAD_BELOW + 0.0005, PAD_ABOVE, 5)
    pad = np.array([side * (aside + s) + (0, 0, height + z) for s in spread for z in tall])
    near, far = _surface(name, along, pad), _surface(name, -along, pad)
    if np.isnan(near).all() or np.isnan(far).all():
        return None
    ends = np.nanmax(near), np.nanmax(far)
    width, middle = ends[0] + ends[1], (ends[0] - ends[1]) / 2
    touch = min(np.mean(near > ends[0] - TOUCHES), np.mean(far > ends[1] - TOUCHES))
    if width > WIDEST or touch < ENOUGH:
        return None
    # On the way down, the open fingers must also clear whatever is above.
    above = np.arange(height, OBJECTS[name].height, 0.004)
    column = np.array([side * (aside + s) + (0, 0, z) for s in spread for z in above]).reshape(-1, 3)
    for direction, sign in ((along, 1), (-along, -1)):
        reach = _surface(name, direction, column) - sign * middle
        if len(reach) and np.nanmax(np.append(reach, -1.0)) > 0.04 - 0.001:
            return None
    model, _ = _alone(name)
    offset = side * aside + along * middle
    heavy = model.body_ipos[1]
    lever = np.linalg.norm((offset - heavy)[:2])  # held far from its centre of gravity, it would swing
    under = max(heavy[2] - height, 0)  # held below it, it would topple
    tight = max(OBJECTS[name].height - height - ROOMY, 0)
    score = touch - 30 * tight - 20 * lever - 8 * under - 4 * width
    return score, Grip(round(height, 4), float(width), float(angle), (float(offset[0]), float(offset[1])))


@cache
def grips(name: str) -> tuple[Grip, ...]:
    """Ways to hold an object, best first. Empty if there are none, such as for things that are too wide."""
    top = OBJECTS[name].height
    low, high = max(LOWEST, top - PALM), max(LOWEST, top - PAD_ABOVE - 0.002)
    heights = np.unique(np.round(np.linspace(low, high, 5), 4))
    found: list[tuple[float, Grip]] = []
    for degrees in range(0, 180, 15):
        angle = np.radians(degrees)
        for aside in (0.0, *np.linspace(-HOLLOW, HOLLOW, 5)[[1, 3, 0, 4]]):
            here = [_try(name, angle, float(h), float(aside)) for h in heights]
            if any(here):
                found.append(max(filter(None, here), key=lambda one: one[0]))
                break  # nearest to the middle is best
    found.sort(key=lambda one: -one[0])
    if not found:
        return ()
    best = found[0][1]
    round_about = len(found) == 12 and np.ptp([grip.width for _, grip in found]) < 0.001
    if round_about and np.hypot(*best.offset) < 0.001:
        return (Grip(best.height, best.width),)
    return tuple(_tidy(grip) for _, grip in found[:6])


def _tidy(grip: Grip) -> Grip:
    """Less than a millimetre off the middle is just how round shapes are built from flat pieces."""
    return Grip(grip.height, grip.width, grip.across) if np.hypot(*grip.offset) < 0.001 else grip
