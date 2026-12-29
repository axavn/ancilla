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
from .reach import hand_down

WIDEST = 0.076  # the fingers open 8 cm; leave 2 mm either side
PALM = 0.034  # an object may stick up this far above the grip point: the palm is 2 mm further...
ROOMY = 0.026  # ...so if it can be avoided, no more than this
PAD_BELOW, PAD_ABOVE, PAD_HALF = 0.0044, 0.0126, 0.0075  # what a fingertip covers around the grip point
LOWEST = 0.006  # the fingertips end 4.4 mm below the grip point, and mustn't scrape the table
TOUCHES = 0.0015  # parts of the surface this much further in still count as touched
ENOUGH = 0.6  # at least this share of each fingertip has to touch
FAR = 0.3
INNER_FINGER = (
    0.05  # the hollow must be at least this wide from its middle, for the open finger that goes inside
)
THINNEST_WALL = 0.002
HOLLOW = 0.02  # how far off the middle to look for a grip


@dataclass(frozen=True)
class Grip:
    """How a hand pointing straight down takes hold of an object that is standing up."""

    height: float  # how far above the object's base the fingers close
    width: float  # how far apart they are once they have
    # The direction they close along, in radians from the object's own x axis. None means any, for round things.
    across: float | None = None
    offset: tuple[float, float] = (0.0, 0.0)  # from the object's middle, in its own x and y
    # Held by a wall that leans outwards, a thing tips until that wall is flat against the fingertips: this far, in radians.
    droop: float = 0.0
    level: bool = (
        False  # it lies flat on the table with its face up, and the hand pinches it across its own x axis
    )

    @property
    def hand(self) -> np.ndarray:
        """How the hand is turned, seen from the object it holds."""
        if self.level:
            x = np.cos(self.across or 0.0)
            return np.array([[x, 0, 0], [0, 0, 1], [0, -x, 0]], float)
        down, c, s = hand_down(self.across or 0.0), np.cos(self.droop), np.sin(self.droop)
        if not self.droop:
            return down
        out = np.array([np.cos(self.across), np.sin(self.across), 0.0])
        up, aside = np.array([0.0, 0.0, 1.0]), np.array([-out[1], out[0], 0.0])
        tips = np.outer(c * out + s * up, out) + np.outer(aside, aside) + np.outer(c * up - s * out, up)
        return tips.T @ down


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


def lowest(name: str, rotation: np.ndarray) -> float:
    """How far below the object's origin its solid shape reaches when it is turned like this: 0 if standing, else negative."""
    model, data = _alone(name)
    down = []
    for g in np.flatnonzero(model.geom_contype):
        up = (rotation @ data.geom_xmat[g].reshape(3, 3))[
            2
        ]  # the shape's own x, y and z: how far each goes up
        middle, size = (rotation @ data.geom_xpos[g])[2], model.geom_size[g]
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            down.append(middle - size[0] * np.hypot(up[0], up[1]) - size[1] * abs(up[2]))
        else:
            down.append(middle - np.abs(up) @ size)
    return float(min(down))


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


def _try_rim(name: str, angle: float, height: float) -> tuple[float, Grip] | None:
    """The grip on the wall of something hollow, one finger inside and one outside, on this side of its middle."""
    along, side = np.array([np.cos(angle), np.sin(angle), 0]), np.array([-np.sin(angle), np.cos(angle), 0])
    tall = np.linspace(-PAD_BELOW + 0.0005, PAD_ABOVE, 5)
    pad = np.array([side * s + (0, 0, height + z) for s in np.linspace(-PAD_HALF, PAD_HALF, 5) for z in tall])
    outside = _surface(name, along, pad)
    inside = FAR - _surface(name, -along, pad + FAR * along)  # looking outwards from the middle
    if np.isnan(outside).any() or np.isnan(inside).any() or inside.min() < INNER_FINGER:
        return None
    width, middle = outside.max() - inside.min(), (outside.max() + inside.min()) / 2
    if (
        width > WIDEST or (outside - inside).min() < THINNEST_WALL
    ):  # both rays end at the same place: it is solid
        return None
    column = outside.reshape(5, 5).max(axis=0)  # from the bottom of the fingertip to its top
    lean = float(np.arctan2(column[-1] - column[0], tall[-1] - tall[0]))
    tight = max(OBJECTS[name].height - height - ROOMY, 0)
    offset = along * middle
    grip = Grip(round(height, 4), float(width), float(angle), (float(offset[0]), float(offset[1])), lean)
    return -abs(lean) - 30 * tight - 4 * width, grip


def _rim_grips(name: str, heights: np.ndarray) -> tuple[Grip, ...]:
    """Ways to hold something too wide for the fingers by its rim, all round it, best first."""
    found = []
    for degrees in range(0, 360, 30):
        here = [_try_rim(name, np.radians(degrees), float(h)) for h in heights]
        if any(here):
            found.append(max(filter(None, here), key=lambda one: one[0]))
    found.sort(key=lambda one: -round(one[0], 3))
    return tuple(grip for _, grip in found)


@cache
def grips(name: str) -> tuple[Grip, ...]:
    """Ways to hold an object, best first. Empty if there are none, such as for things that are too wide."""
    top = OBJECTS[name].height
    low, high = max(LOWEST, top - PALM), max(LOWEST, top - PAD_ABOVE - 0.002)
    if OBJECTS[name].kept_in:  # only the very top sticks out
        low = high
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
        return _rim_grips(name, heights)
    best = found[0][1]
    round_about = len(found) == 12 and np.ptp([grip.width for _, grip in found]) < 0.001
    if round_about and np.hypot(*best.offset) < 0.001:
        return (Grip(best.height, best.width),)
    return tuple(_tidy(grip) for _, grip in found[:6])


@cache
def level_grip(name: str) -> Grip:
    """How to pick up something thin that lies flat: by its middle, right above the table."""
    model, _ = _alone(name)
    solid = np.flatnonzero(model.geom_contype)
    middle = np.array([0.0, 0.0, OBJECTS[name].height / 2])
    inside = np.all(np.abs(middle - model.geom_pos[solid]) <= model.geom_aabb[solid, 3:], axis=1)
    parts = solid[inside]
    width = 2 * float((np.abs(model.geom_pos[parts, 0]) + model.geom_aabb[parts, 3]).max())
    return Grip(LOWEST + 0.0004, width, 0.0, level=True)


def _tidy(grip: Grip) -> Grip:
    """Less than a millimetre off the middle is just how round shapes are built from flat pieces."""
    return Grip(grip.height, grip.width, grip.across) if np.hypot(*grip.offset) < 0.001 else grip
