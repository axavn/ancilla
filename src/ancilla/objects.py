"""The first five objects. Each one's origin is the middle of its base, so z is simply where it stands."""

import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .shapes import Shapes

WHITE, STEEL = (0.94, 0.94, 0.92, 1), (0.78, 0.79, 0.81, 1)
AXIS = 0.0005  # a radius of exactly zero would make zero-size triangles


def _mug(s: Shapes) -> None:
    r, h, wall, blue = 0.036, 0.095, 0.004, (0.16, 0.36, 0.62, 1)
    s.lathe(
        [(AXIS, 0), (r - 0.003, 0), (r, 0.004), (r, h), (r - wall, h), (r - wall, 0.006), (AXIS, 0.006)], blue
    )
    s.show("cylinder", (r - wall, 0.001), (0, 0, h / 2), rgba=(0.22, 0.11, 0.05, 1))  # coffee, half way up
    s.collide("cylinder", (r - wall, 0.003), (0, 0, 0.003), 0.20)  # heavy base stands in for the coffee
    s.ring(r - wall / 2, 0.0, h, wall, 0.22)
    for size, pos in (
        ((0.012, 0.005, 0.005), (r + 0.010, 0, 0.074)),
        ((0.012, 0.005, 0.005), (r + 0.010, 0, 0.026)),
        ((0.005, 0.005, 0.029), (r + 0.024, 0, 0.050)),
    ):
        s.box(size, pos, mass=0.01, rgba=blue)


def _textbook(s: Shapes) -> None:
    # Stands on its long edge with the 3.8 cm thickness across y. Lying flat, no gripper could get under it.
    length, thick, tall, cover = 0.24, 0.038, 0.17, 0.003
    red = (0.62, 0.13, 0.14, 1)
    s.collide("box", (length / 2, thick / 2, tall / 2), (0, 0, tall / 2), 0.9)
    s.show(
        "box",
        (length / 2 - 0.004, thick / 2 - cover, tall / 2 - 0.004),
        (0, 0, tall / 2),
        rgba=(0.95, 0.93, 0.86, 1),
    )
    for side in (-1, 1):
        s.show("box", (length / 2, cover / 2, tall / 2), (0, side * (thick - cover) / 2, tall / 2), rgba=red)
        s.show(
            "box", (0.07, 0.0004, 0.022), (0, side * (thick / 2 + 0.0003), 0.115), rgba=(0.95, 0.85, 0.55, 1)
        )
    s.show("box", (length / 2, thick / 2, cover / 2), (0, 0, cover / 2), rgba=red)  # the spine


def _bowl(s: Shapes) -> None:
    r, h, foot, wall = 0.075, 0.060, 0.035, 0.005
    curve = [
        (foot + (r - foot) * np.sin(t), 0.004 + (h - 0.004) * (1 - np.cos(t)))
        for t in np.linspace(0, np.pi / 2, 9)
    ]
    inside = [(max(x - wall, AXIS), min(z + wall * 0.8, h)) for x, z in reversed(curve)]
    s.lathe([(AXIS, 0), (foot, 0), *curve, *inside, (AXIS, 0.008)], (0.90, 0.93, 0.90, 1))
    s.collide("cylinder", (foot, 0.004), (0, 0, 0.004), 0.12)
    s.ring(0.054, 0.004, 0.022, wall, 0.08, lean=np.arctan2(0.034, 0.018))
    s.ring(0.071, 0.020, h, wall, 0.12, lean=np.arctan2(0.006, 0.040))


def _pill_bottle(s: Shapes) -> None:
    r, h = 0.021, 0.062
    s.lathe([(AXIS, 0), (r, 0), (r, h), (AXIS, h)], (0.93, 0.47, 0.08, 1))
    s.show("cylinder", (r + 0.0004, 0.017), (0, 0, 0.032), rgba=WHITE)  # label
    s.show("cylinder", (r + 0.002, 0.010), (0, 0, h + 0.009), rgba=WHITE)  # cap
    s.collide("cylinder", (r, h / 2), (0, 0, h / 2), 0.05)
    s.collide("cylinder", (r + 0.002, 0.010), (0, 0, h + 0.009), 0.01)


def _can(s: Shapes) -> None:
    r, h, neck = 0.033, 0.122, 0.027
    s.lathe(
        [
            (AXIS, 0),
            (neck, 0),
            (r, 0.008),
            (r, h - 0.012),
            (neck, h),
            (neck - 0.002, h - 0.003),
            (AXIS, h - 0.003),
        ],
        STEEL,
    )
    s.show("cylinder", (r + 0.0004, 0.048), (0, 0, 0.059), rgba=(0.12, 0.55, 0.35, 1))
    s.show("cylinder", (r + 0.0008, 0.010), (0, 0, 0.066), rgba=WHITE)
    s.collide("cylinder", (r, h / 2), (0, 0, h / 2), 0.02)


@dataclass(frozen=True)
class Grasp:
    """How a hand pointing straight down takes hold of an object that is standing up."""

    height: float  # how far above the object's base the fingers close
    width: float  # how far apart they are once they have
    # The directions the fingers may close along, in degrees from the object's own x axis. They turn with
    # the object. None means any direction will do, which is only true of round things.
    across: tuple[float, ...] | None = None

    @property
    def choices(self) -> tuple[float | None, ...]:
        """The directions to try, in radians, or a single None if any will do."""
        return (None,) if self.across is None else tuple(np.radians(self.across))


@dataclass(frozen=True)
class ObjectType:
    build: Callable[[Shapes], None]
    radius: float  # the circle it fits inside however it is turned, for placing things without overlap
    core: float  # the circle it always covers however it is turned: nothing else can stand there
    height: float
    grasp: Grasp | None = None  # None means not learnt yet


# Everything is held near its top: any lower and it would hit the palm, which is only 2.6 cm above the grip
# point. Held above its middle, an object also hangs steadily rather than swinging over.
#   mug: the handle points along x, so the fingers close across y, or up to 45 degrees either side of that.
#   textbook: only its thickness (3.8 cm, across y) fits between the fingers.
#   pill bottle: held by the cap, which is a little wider than the bottle.
OBJECTS: dict[str, ObjectType] = {
    "mug": ObjectType(_mug, 0.065, 0.036, 0.095, Grasp(0.078, 0.072, across=(90, 60, 120, 45, 135))),
    "textbook": ObjectType(_textbook, 0.125, 0.019, 0.17, Grasp(0.150, 0.038, across=(90,))),
    "bowl": ObjectType(_bowl, 0.080, 0.075, 0.060),
    "pill_bottle": ObjectType(_pill_bottle, 0.030, 0.023, 0.082, Grasp(0.066, 0.046)),
    "can": ObjectType(_can, 0.040, 0.033, 0.122, Grasp(0.10, 0.066)),
}


def add_object(name: str, worldbody: ET.Element, asset: ET.Element) -> None:
    body = ET.SubElement(worldbody, "body", name=name)
    ET.SubElement(body, "freejoint", name=f"{name}_joint")
    OBJECTS[name].build(Shapes(body, asset))
