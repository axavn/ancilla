"""Everything the arms may one day pick up. Each one's origin is the middle of its base, so z is simply where it stands."""

import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from . import layout as L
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


def _book(s: Shapes, size, mass: float, colour, title=(0.95, 0.85, 0.55, 1), cover=0.003) -> None:
    # Stands on its spine with its thickness across y, because no gripper can get under it when it lies flat.
    length, thick, tall = size
    s.collide("box", (length / 2, thick / 2, tall / 2), (0, 0, tall / 2), mass)
    s.show(
        "box",
        (length / 2 - 0.004, thick / 2 - cover, tall / 2 - 0.004),
        (0, 0, tall / 2),
        rgba=(0.95, 0.93, 0.86, 1),
    )
    for side in (-1, 1):
        s.show(
            "box", (length / 2, cover / 2, tall / 2), (0, side * (thick - cover) / 2, tall / 2), rgba=colour
        )
    s.show("box", (length / 2, thick / 2, cover / 2), (0, 0, cover / 2), rgba=colour)  # the spine
    # The front cover is the -y side, and is read with the spine on its left and the -x end at the top.
    front = -(thick / 2 + 0.0003)
    for x, high, wide in ((-0.24, 0.075, 0.33), (-0.08, 0.018, 0.26), (0.36, 0.018, 0.18)):
        s.show("box", (length * high, 0.0004, tall * wide), (length * x, front, tall / 2), rgba=title)


def _bowl(s: Shapes, colour=(0.90, 0.93, 0.90, 1)) -> None:
    r, h, foot, wall = 0.075, 0.060, 0.035, 0.005
    curve = [
        (foot + (r - foot) * np.sin(t), 0.004 + (h - 0.004) * (1 - np.cos(t)))
        for t in np.linspace(0, np.pi / 2, 9)
    ]
    inside = [(max(x - wall, AXIS), min(z + wall * 0.8, h)) for x, z in reversed(curve)]
    s.lathe([(AXIS, 0), (foot, 0), *curve, *inside, (AXIS, 0.008)], colour)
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


def _mouse(s: Shapes) -> None:
    half_length, half_width, h = 0.056, 0.031, 0.037
    outline = [(0.01, 0), (0.95, 0), (1, 0.008), (0.93, 0.022), (0.72, 0.031), (0.40, 0.0355), (0.01, h)]
    s.lathe(outline, (0.17, 0.18, 0.20, 1), stretch=(half_length, half_width))
    s.show("box", (0.007, 0.003, 0.003), (0.028, 0, 0.0325), rgba=STEEL)  # the wheel
    s.collide("box", (0.048, 0.027, 0.011), (0, 0, 0.011), 0.07)
    s.collide("box", (0.034, 0.018, 0.007), (0, 0, 0.029), 0.02)


def _water_bottle(s: Shapes) -> None:
    r, shoulder, neck, cap, h = 0.034, 0.155, 0.018, 0.021, 0.21
    s.lathe(
        [(AXIS, 0), (r - 0.002, 0), (r, 0.004), (r, shoulder), (neck, 0.178), (AXIS, 0.178)],
        (0.16, 0.45, 0.50, 1),
    )
    s.show("cylinder", (cap, (h - 0.176) / 2), (0, 0, (h + 0.176) / 2), rgba=(0.12, 0.13, 0.14, 1))
    s.collide("cylinder", (r, shoulder / 2), (0, 0, shoulder / 2), 0.47)
    s.collide("cylinder", (cap, (h - shoulder) / 2), (0, 0, (h + shoulder) / 2), 0.03)


def _gum(s: Shapes) -> None:
    s.box((0.0375, 0.016, 0.006), (0, 0, 0.006), mass=0.03, rgba=(0.16, 0.60, 0.44, 1))
    s.show("box", (0.0376, 0.0161, 0.0022), (0, 0, 0.0062), rgba=WHITE)
    s.show("box", (0.020, 0.008, 0.0003), (-0.004, 0, 0.0121), rgba=WHITE)


def _eraser(s: Shapes) -> None:
    s.collide("box", (0.0275, 0.0115, 0.006), (0, 0, 0.006), 0.02)
    s.show("box", (0.0275, 0.0112, 0.0058), (0, 0, 0.006), rgba=(0.96, 0.95, 0.94, 1))
    s.show("box", (0.018, 0.0117, 0.0061), (-0.0098, 0, 0.0061), rgba=(0.18, 0.28, 0.58, 1))  # the sleeve


def _calculator(s: Shapes) -> None:
    length, width, h = 0.145, 0.070, 0.015
    s.box((length / 2, width / 2, h / 2), (0, 0, h / 2), mass=0.12, rgba=(0.22, 0.24, 0.27, 1))
    s.show("box", (0.017, 0.029, 0.0006), (-0.046, 0, h), rgba=(0.66, 0.74, 0.64, 1))
    rows, columns = np.linspace(-0.014, 0.060, 6), np.linspace(-0.024, 0.024, 4)
    s.blocks([(x, y, h) for x in rows for y in columns[:3]], (0.0045, 0.0060, 0.0015), WHITE)
    s.blocks([(x, columns[3], h) for x in rows], (0.0045, 0.0060, 0.0015), (0.90, 0.50, 0.15, 1))


def _candle(s: Shapes) -> None:
    r, h = 0.036, 0.085
    s.lathe(
        [(AXIS, 0), (r, 0), (r, h), (r - 0.003, h), (r - 0.003, 0.066), (AXIS, 0.066)], (0.80, 0.62, 0.52, 1)
    )
    s.show("cylinder", (r - 0.003, 0.001), (0, 0, 0.066), rgba=(0.97, 0.94, 0.86, 1))
    s.show("cylinder", (r + 0.0004, 0.015), (0, 0, 0.036), rgba=WHITE)
    s.rod((0, 0, 0.066), (0.002, 0, 0.076), 0.001, (0.15, 0.13, 0.12, 1))
    s.collide("cylinder", (r, h / 2), (0, 0, h / 2), 0.35)


def _camera(s: Shapes) -> None:
    # The lens looks along y. A longer one would be in the way of the fingers.
    length, thick, h, black = 0.115, 0.036, 0.066, (0.12, 0.12, 0.13, 1)
    s.box((length / 2, thick / 2, h / 2), (0, 0, h / 2), mass=0.30, rgba=black)
    s.show("box", (length / 2 + 0.0003, thick / 2 + 0.0003, 0.007), (0, 0, h - 0.0065), rgba=STEEL)
    s.rod(
        (0.008, thick / 2, 0.029), (0.008, thick / 2 + 0.013, 0.029), 0.022, (0.20, 0.20, 0.21, 1), mass=0.06
    )
    s.rod((0.008, thick / 2 + 0.013, 0.029), (0.008, thick / 2 + 0.014, 0.029), 0.015, (0.10, 0.16, 0.30, 1))
    s.show("cylinder", (0.0065, 0.003), (-0.040, 0, h + 0.003), rgba=(0.75, 0.20, 0.16, 1))  # shutter button
    s.show("cylinder", (0.010, 0.003), (0.038, 0, h + 0.003), rgba=black)


def _chip_bag(s: Shapes) -> None:
    # A full bag standing up: thick at the bottom, pinched flat at the top. Stiff, unlike a real one.
    half_width, h, across, up = 0.075, 0.20, np.linspace(-1, 1, 13), np.linspace(0, 1, 15)
    thick = np.interp(up, (0, 0.12, 0.35, 0.65, 0.92, 1), (0.020, 0.027, 0.029, 0.023, 0.003, 0.001))
    front = np.array(
        [
            [(u * half_width, t * (1 - u**4) ** 0.5, v * h) for u in across]
            for v, t in zip(up, thick, strict=True)
        ]
    )
    vertices = np.concatenate([front.reshape(-1, 3), (front * (1, -1, 1)).reshape(-1, 3)])
    n, back, faces = len(across), front.shape[0] * front.shape[1], []
    for i in range(len(up) - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j
            faces += [(a, c, b), (a, d, c), (back + a, back + b, back + c), (back + a, back + c, back + d)]
    for j in range(n - 1):  # close the bottom and the top
        top = (len(up) - 1) * n + j
        faces += [(j, j + 1, back + j + 1), (j, back + j + 1, back + j)]
        faces += [(top, back + top + 1, top + 1), (top, back + top, back + top + 1)]
    s.mesh(vertices, faces, (0.84, 0.24, 0.16, 1))
    s.show("ellipsoid", (0.042, 0.0302, 0.034), (0, 0, 0.088), rgba=(0.97, 0.80, 0.25, 1))
    for bottom, top, half, mass in (
        (0, 0.12, 0.025, 0.035),
        (0.12, 0.165, 0.018, 0.010),
        (0.165, h, 0.004, 0.005),
    ):
        s.collide("box", (half_width * 0.93, half, (top - bottom) / 2), (0, 0, (top + bottom) / 2), mass)


def _plate(s: Shapes) -> None:
    # A small plate with a raised edge, the kind that can be held by its rim. On a flat one the fingers find nothing to grip.
    r, h, foot, wall = 0.080, 0.028, 0.052, 0.005
    curve = [
        (foot + (r - foot) * np.sin(t), 0.004 + (h - 0.004) * (1 - np.cos(t)))
        for t in np.linspace(0, np.pi / 2, 9)
    ]
    inside = [(max(x - wall, AXIS), min(z + wall * 0.8, h)) for x, z in reversed(curve)]
    s.lathe([(AXIS, 0), (foot, 0), *curve, *inside, (AXIS, 0.008)], (0.93, 0.92, 0.88, 1))
    s.collide("cylinder", (foot, 0.004), (0, 0, 0.004), 0.16)
    s.ring(0.064, 0.003, 0.011, wall, 0.05, lean=np.arctan2(0.022, 0.008))
    s.ring(0.0765, 0.009, h, wall, 0.07, lean=np.arctan2(0.004, 0.019))


def _ramekin(s: Shapes) -> None:
    # A small baking dish with a straight wall, just narrow enough for the fingers.
    r, h, wall = 0.036, 0.040, 0.005
    s.lathe(
        [(AXIS, 0), (r - 0.002, 0), (r, 0.003), (r, h), (r - wall, h), (r - wall, 0.006), (AXIS, 0.006)],
        (0.94, 0.93, 0.90, 1),
    )
    s.collide("cylinder", (r - 0.001, 0.003), (0, 0, 0.003), 0.07)
    s.ring(r - wall / 2, 0.003, h, wall, 0.09)


def _cookies(s: Shapes) -> None:
    s.box((0.065, 0.035, 0.0195), (0, 0, 0.0195), mass=0.18, rgba=(0.66, 0.10, 0.12, 1))
    s.show("box", (0.045, 0.012, 0.0003), (-0.010, 0, 0.0391), rgba=(0.95, 0.82, 0.40, 1))


def _phone(s: Shapes) -> None:
    length, width, h = 0.148, 0.070, 0.011  # in a case, screen up, its top at the -x end
    s.box((length / 2, width / 2, h / 2), (0, 0, h / 2), mass=0.21, rgba=(0.20, 0.27, 0.36, 1))
    s.show("box", (length / 2 - 0.004, width / 2 - 0.004, 0.0003), (0, 0, h), rgba=(0.03, 0.03, 0.04, 1))
    s.show("cylinder", (0.0025, 0.0003), (-length / 2 + 0.010, 0, h + 0.0002), rgba=(0.10, 0.12, 0.20, 1))


def _sticky_notes(s: Shapes) -> None:
    s.box((0.038, 0.0255, 0.0075), (0, 0, 0.0075), mass=0.05, rgba=(0.98, 0.88, 0.35, 1))
    for y, wide in ((-0.010, 0.026), (0.0, 0.020)):  # something written on the top one
        s.show("box", (wide, 0.0007, 0.0002), (wide - 0.032, y, 0.0150), rgba=(0.20, 0.25, 0.50, 1))


def _stapler(s: Shapes) -> None:
    length, width, red = 0.135, 0.036, (0.74, 0.13, 0.14, 1)
    s.box((length / 2, width / 2, 0.005), (0, 0, 0.005), mass=0.10, rgba=(0.16, 0.16, 0.17, 1))
    s.box((length / 2 - 0.006, 0.0125, 0.0175), (0.002, 0, 0.0275), mass=0.14, rgba=red)
    s.show("box", (0.016, 0.0127, 0.0060), (-0.040, 0, 0.0440), rgba=red)
    s.show("box", (length / 2 - 0.012, 0.0127, 0.0025), (0, 0, 0.0150), rgba=STEEL)


def _remote(s: Shapes) -> None:
    length, width, h = 0.170, 0.044, 0.020
    s.box((length / 2, width / 2, h / 2), (0, 0, h / 2), mass=0.11, rgba=(0.13, 0.13, 0.14, 1))
    s.show("cylinder", (0.0045, 0.001), (-0.072, 0.012, h), rgba=(0.80, 0.15, 0.13, 1))
    s.show("cylinder", (0.0140, 0.001), (-0.022, 0, h), rgba=(0.32, 0.33, 0.35, 1))
    keys = [(x, y, h) for x in (0.010, 0.024, 0.038, 0.052) for y in (-0.012, 0, 0.012)]
    s.blocks(keys, (0.0042, 0.0042, 0.0010), (0.62, 0.63, 0.65, 1))


def _wallet(s: Shapes) -> None:
    brown = (0.36, 0.22, 0.14, 1)
    s.collide("box", (0.0525, 0.036, 0.009), (0, 0, 0.009), 0.12)
    for z in (0.0040, 0.0140):  # folded in two, with something in between
        s.show("box", (0.0525, 0.036, 0.0039), (0, 0, z), rgba=brown)
    s.show("box", (0.0500, 0.034, 0.0012), (0.0015, 0.0012, 0.0090), rgba=(0.55, 0.68, 0.55, 1))


def _earbuds(s: Shapes) -> None:
    # A case for wireless ones, lying on its back.
    s.collide("box", (0.0290, 0.0225, 0.0105), (0, 0, 0.0105), 0.05)
    outline = [(0.01, 0), (0.86, 0), (0.98, 0.004), (1, 0.0105), (0.98, 0.017), (0.86, 0.021), (0.01, 0.021)]
    for x in (-0.0078, 0.0078):
        s.lathe(outline, WHITE, stretch=(0.0222, 0.0225), shift=(x, 0))
    s.show("box", (0.0078, 0.0194, 0.0105), (0, 0, 0.0105), rgba=WHITE)
    s.show("box", (0.0285, 0.0003, 0.0085), (0, 0.0075, 0.0125), rgba=(0.60, 0.60, 0.60, 1))
    s.show("cylinder", (0.0012, 0.0002), (0, -0.004, 0.0210), rgba=(0.25, 0.75, 0.35, 1))


def _lip_balm(s: Shapes) -> None:
    r, h = 0.0085, 0.068
    s.lathe([(AXIS, 0), (r, 0), (r, h), (AXIS, h)], (0.20, 0.55, 0.50, 1))
    s.show("cylinder", (r + 0.0003, 0.011), (0, 0, h - 0.011), rgba=WHITE)
    s.collide("cylinder", (r, h / 2), (0, 0, h / 2), 0.012, firm=True)


def _glasses(s: Shapes) -> None:
    # Folded, standing on the edge of the frame: the lenses face +y and the arms are folded behind them.
    dark = (0.16, 0.11, 0.09, 1)
    s.collide("box", (0.068, 0.0125, 0.0195), (0, 0, 0.0195), 0.03, firm=True)
    for side in (-1, 1):
        middle = side * 0.035
        s.show("box", (0.028, 0.0008, 0.0165), (middle, 0.0095, 0.0195), rgba=(0.62, 0.72, 0.78, 0.45))
        for z in (0.0018, 0.0372):
            s.show("box", (0.030, 0.0025, 0.0018), (middle, 0.0095, z), rgba=dark)
        for x in (-0.0290, 0.0290):
            s.show("box", (0.0018, 0.0025, 0.0195), (middle + x, 0.0095, 0.0195), rgba=dark)
        s.show("box", (0.0030, 0.0100, 0.0025), (side * 0.065, 0.001, 0.0300), rgba=dark)  # the hinge
        s.show("box", (0.062, 0.0015, 0.0022), (side * 0.004, -0.0060 - 0.0025 * side, 0.0290), rgba=dark)
    s.show("box", (0.0070, 0.0020, 0.0018), (0, 0.0095, 0.0270), rgba=dark)  # over the nose


def _crumpled(s: Shapes, half, dents: int, colour, mass: float) -> None:
    """Something squeezed into a lump. It has flat sides, so it doesn't roll away."""
    (x, y, z), rng = half, np.random.default_rng(dents)
    s.collide("box", (x * 0.92, y * 0.70, z), (0, 0, z), mass / 2, firm=True)
    s.collide("box", (x * 0.70, y * 0.92, z * 0.8), (0, 0, z), mass / 2, firm=True)
    around, up = 18, 11
    grid = np.array(
        [
            [
                (np.sin(b) * np.cos(a), np.sin(b) * np.sin(a), -np.cos(b))
                for a in np.linspace(0, 2 * np.pi, around, endpoint=False)
            ]
            for b in np.linspace(0.05, np.pi - 0.05, up)
        ]
    )
    grid *= np.abs(grid).max(axis=2, keepdims=True) ** -0.55  # between a ball and a box
    grid *= rng.uniform(0.84, 1.04, (up, around, 1))
    points = (grid * half + (0, 0, z)).reshape(-1, 3)
    points[:, 2] = np.clip(points[:, 2], 0.0003, 2 * z)
    faces = []
    for i in range(up - 1):
        for j in range(around):
            a, b = i * around + j, i * around + (j + 1) % around
            faces += [(a, b, b + around), (a, b + around, a + around)]
    top = (up - 1) * around
    faces += [(0, j + 1, j) for j in range(1, around - 1)]
    faces += [(top, top + j, top + j + 1) for j in range(1, around - 1)]
    s.mesh(points, faces, colour)


def _apple(s: Shapes) -> None:
    r, h, red = 0.036, 0.066, (0.76, 0.13, 0.12, 1)
    outline = [(0.010, 0.002), (0.018, 0), (0.028, 0.009), (0.0345, 0.024), (r, 0.038), (0.033, 0.053)]
    s.lathe([(AXIS, 0.004), *outline, (0.024, 0.063), (0.014, h), (0.005, 0.061), (AXIS, 0.058)], red)
    s.rod((0, 0, 0.057), (0.004, 0.002, 0.072), 0.0013, (0.30, 0.20, 0.12, 1))
    s.collide("cylinder", (0.021, h / 2), (0, 0, h / 2), 0.05)
    s.collide("cylinder", (0.0310, 0.0240), (0, 0, 0.0360), 0.05)
    s.collide("cylinder", (r, 0.0120), (0, 0, 0.0380), 0.07)


def _cup(s: Shapes, h: float, colour, mass: float) -> None:
    """A plain straight cup, 7.4 cm wide so that it fits between the fingers as a whole."""
    r, wall = CUP_RADIUS, 0.003
    s.lathe([(AXIS, 0), (r, 0), (r, h), (r - wall, h), (r - wall, 0.005), (AXIS, 0.005)], colour)
    s.collide("cylinder", (r - wall, 0.003), (0, 0, 0.003), mass * 0.4)
    s.ring(r - wall / 2, 0.0, h, wall, mass * 0.6)


# What stands in a cup sticks out by 2.3 cm at most: the palm is 3.6 cm above the grip point, and would hit
# anything longer when the whole cup is picked up.
CUP_RADIUS, STICKS_OUT = 0.037, 0.023


PENCIL_CUP = 0.12  # height of the cup
PEN = (0.009, 0.007, PENCIL_CUP + STICKS_OUT - L.CUP_FLOOR)  # width, thickness, length


def _pencil_cup(s: Shapes) -> None:
    _cup(s, PENCIL_CUP, (0.30, 0.33, 0.36, 1), 0.15)


def _pen(s: Shapes, colour, pencil: bool = False) -> None:
    """A pen or pencil standing on its blunt end. It is a bit flat, so it doesn't roll: a real pencil has six sides for that,
    and a real pen a clip."""
    wide, thick, long = PEN
    r = thick / 2
    s.collide("box", (wide / 2 - r, r, long / 2), (0, 0, long / 2), 0.004, firm=True)
    for side in (-1, 1):
        s.collide("cylinder", (r, long / 2), (side * (wide / 2 - r), 0, long / 2), 0.002, firm=True)
    tip, wood, dark = long - 0.018, (0.88, 0.72, 0.52, 1), (0.15, 0.15, 0.16, 1)
    if pencil:
        s.show("cylinder", (0.0037, (tip - 0.012) / 2), (0, 0, (tip + 0.012) / 2), rgba=colour)
        s.show("cylinder", (0.0037, 0.006), (0, 0, 0.006), rgba=(0.90, 0.50, 0.50, 1))  # the rubber
        s.lathe([(AXIS, tip), (0.0037, tip), (0.0008, long - 0.003), (AXIS, long - 0.003)], wood)
        s.lathe([(AXIS, long - 0.003), (0.0008, long - 0.003), (AXIS, long)], dark)
        return
    s.show("cylinder", (0.0036, tip / 2), (0, 0, tip / 2), rgba=(0.93, 0.93, 0.92, 1))
    s.show("cylinder", (0.0040, 0.022), (0, 0, 0.022), rgba=colour)
    s.show("box", (0.0010, 0.0008, 0.018), (0, -0.0036, 0.024), rgba=colour)  # the clip
    s.lathe([(AXIS, tip), (0.0036, tip), (0.0010, long), (AXIS, long)], colour)


def _utensil_cup(s: Shapes) -> None:
    _cup(s, CUTLERY_CUP, (0.86, 0.82, 0.74, 1), 0.20)


CUTLERY_CUP = 0.14  # height of the cup
CUTLERY = (0.020, 0.006, CUTLERY_CUP + STICKS_OUT - L.CUP_FLOOR)  # width of the head, thickness, length


def _cutlery(s: Shapes, kind: str) -> None:
    """A fork, spoon or knife standing on the end of its handle, with its flat side across y. Its handle is a thick one."""
    (wide, thick, long), neck, handle = CUTLERY, 0.108, 0.0040
    for half, low, high, mass in ((handle, 0, neck, 0.03), (wide / 2, neck, long, 0.01)):
        # With round edges, as real ones have. With square ones it could balance on its side.
        r, tall, middle = thick / 2, (high - low) / 2, (high + low) / 2
        s.collide("box", (half - r, r, tall), (0, 0, middle), mass / 2, firm=True)
        for side in (-1, 1):
            s.collide("cylinder", (r, tall), (side * (half - r), 0, middle), mass / 4, firm=True)
    s.show("box", (handle, 0.0026, 0.036), (0, 0, 0.036), rgba=STEEL)
    s.show("box", (0.0026, 0.0018, 0.022), (0, 0, 0.092), rgba=STEEL)
    middle, half = (long + neck) / 2, (long - neck) / 2
    if kind == "spoon":
        s.show("ellipsoid", (wide / 2, 0.0024, half + 0.002), (0, 0, middle - 0.002), rgba=STEEL)
    elif kind == "knife":
        s.show("box", (0.0070, 0.0010, half - 0.004), (0.0010, 0, middle - 0.004), rgba=STEEL)
        s.show("ellipsoid", (0.0070, 0.0010, 0.012), (0.0010, 0, long - 0.012), rgba=STEEL)
    else:
        s.show("ellipsoid", (wide / 2, 0.0014, 0.013), (0, 0, neck + 0.013), rgba=STEEL)
        for x in (-0.0084, -0.0028, 0.0028, 0.0084):
            s.show("box", (0.0013, 0.0012, 0.0165), (x, 0, long - 0.0165), rgba=STEEL)


# The tape measure stands on its flat edge, 3.4 cm thick across y, and the tape comes out along x.
TAPE_CASE = (0.070, 0.034, 0.068)
TAPE_LONGEST = 0.32
TAPE_SHUT = 0.0005  # the hook is this far from the case when the tape is all the way in
TAPE, TAPE_STRIP = "tape", "tape_strip"
# What a hand takes hold of, behind the hook: length, width, from and to which height.
TAPE_TAB = (0.026, 0.014, 0.004, 0.030)


def _tape_measure(s: Shapes) -> None:
    (length, thick, h), yellow, black = TAPE_CASE, (0.96, 0.78, 0.10, 1), (0.13, 0.13, 0.14, 1)
    half = length / 2
    s.collide("box", (half, thick / 2, h / 2), (0, 0, h / 2), 0.25)
    s.show("box", (half, thick / 2, 0.018), (0, 0, 0.018), rgba=black)
    s.rod((0, -thick / 2, h - half), (0, thick / 2, h - half), half, black)
    for side in (-1, 1):
        face = side * thick / 2
        s.rod((0, face, h - half), (0, face + side * 0.0008, h - half), half * 0.78, yellow)
        s.rod((0, face, h - half), (0, face + side * 0.0012, h - half), half * 0.30, WHITE)
    # The hook slides out against a spring that pulls it back with 2 to 3 N, like a real one. How far it is out is the reading.
    hook = s.part(
        TAPE,
        (half + TAPE_SHUT, 0, 0),
        (1, 0, 0),
        (0.0, TAPE_LONGEST),
        stiffness=4,
        springref=-0.5,
        damping=3,
        armature=0.05,
    )
    hook.box((0.0008, 0.0155, 0.010), (0.0008, 0, 0.012), mass=0.003, rgba=STEEL)
    long, wide, low, top = TAPE_TAB
    hook.box(
        (long / 2, wide / 2, (top - low) / 2), (0.0016 + long / 2, 0, (top + low) / 2), mass=0.006, rgba=black
    )
    # scene.py makes the tape itself as long as it is out. On the other side of the hook is room for what is measured.
    s.strip(TAPE_STRIP, (0.0002, 0.005, 0.0004), (half, -0.009, 0.007), yellow)


def _charger(s: Shapes) -> None:
    # A plug-in block lying down, prongs along x. No cable: that would need the socket too (step 8).
    half, thick = 0.026, 0.028
    s.box((half, half, thick / 2), (0, 0, thick / 2), mass=0.10, rgba=(0.95, 0.95, 0.94, 1))
    for y in (-0.0064, 0.0064):
        s.box((0.008, 0.0008, 0.0032), (half + 0.008, y, thick / 2), mass=0.002, rgba=STEEL)
    s.show("box", (0.0004, 0.0045, 0.0014), (-half, 0, thick / 2), rgba=(0.2, 0.2, 0.2, 1))  # the USB-C hole


IPAD, NOTEBOOK = (0.248, 0.0062, 0.179), (0.250, 0.015, 0.176)  # length, thickness, height on their long edge


def _ipad(s: Shapes) -> None:
    length, thick, tall = (v / 2 for v in IPAD)
    s.box((length, thick, tall), (0, 0, tall), mass=0.46, rgba=(0.62, 0.65, 0.70, 1))
    s.show("box", (length - 0.002, 0.0003, tall - 0.002), (0, -thick, tall), rgba=(0.05, 0.05, 0.06, 1))
    s.show(
        "box", (length - 0.010, 0.0003, tall - 0.010), (0, -thick - 0.0003, tall), rgba=(0.30, 0.27, 0.48, 1)
    )
    icons = [
        (x, -thick - 0.0006, tall + z) for x in np.linspace(-0.09, 0.09, 6) for z in (-0.06, 0.015, 0.05)
    ]
    s.blocks(icons, (0.0085, 0.0003, 0.0085), (0.93, 0.93, 0.96, 1))


def _notebook(s: Shapes) -> None:
    length, thick, tall = NOTEBOOK
    _book(s, NOTEBOOK, 0.28, (0.13, 0.20, 0.32, 1), title=(0.86, 0.82, 0.72, 1), cover=0.002)
    s.show(
        "box",
        (0.003, thick / 2 + 0.0008, tall / 2 + 0.0006),
        (length * 0.38, 0, tall / 2),
        rgba=(0.80, 0.30, 0.24, 1),
    )


@dataclass(frozen=True)
class Rest:
    """How an object should sit once it has been put somewhere: which side is up, and which way it faces.

    Both are directions in the object's own frame. "Away" is the side that should point away from the user,
    so a new object needs only this line to be set down, and checked, the right way round.
    """

    up: tuple[int, int, int] = (0, 0, 1)
    away: tuple[int, int, int] | None = None  # None means it looks the same all the way round
    within: float = 20.0  # how many degrees off still looks right
    angled: float = 0.0  # degrees anticlockwise from straight ahead: set by the spot, not by the object
    either_edge: bool = False  # may as well stand on its opposite edge, as a book may
    same_every: float = 360.0  # degrees after which it looks the same again: 180 if back to front is as good

    def misses(self, rotation: np.ndarray) -> tuple[float, float]:
        """Degrees off, for an object's rotation matrix: how far it leans, and how far it is turned."""
        up = rotation @ np.array(self.up, float)
        lean = float(np.degrees(np.arccos(np.clip(abs(up[2]) if self.either_edge else up[2], -1, 1))))
        if self.away is None:
            return lean, 0.0
        away = rotation @ np.array(self.away, float)
        turned = float(np.degrees(np.arctan2(-away[1], -away[0]))) - self.angled  # straight away is along -x
        return lean, abs((turned + self.same_every / 2) % self.same_every - self.same_every / 2)

    @property
    def other_edge(self) -> "Rest":
        """The same, but standing on the opposite edge."""
        return replace(self, up=tuple(-v for v in self.up))

    @property
    def headings(self) -> list[float]:
        """Turns to aim for, in radians, best first. All leave some room for landing a little crooked."""
        round_again = np.arange(0, 360, self.same_every)
        return [float(np.radians(again + skew)) for again in round_again for skew in self.skews]

    @property
    def skews(self) -> list[float]:
        """How many degrees from straight each of the headings is, for one way round."""
        return [self.within * part for part in (0, 0.35, -0.35, 0.7, -0.7)]

    def rotation(self, turn: float = 0.0) -> np.ndarray:
        """The rotation matrix of an object resting like this, turned a little if asked (radians)."""
        up, away = np.array(self.up, float), np.array(self.away or (-1, 0, 0), float)
        own = np.column_stack([-away, np.cross(up, -away), up])  # what ends up along the table's x, y and z
        turn += np.radians(self.angled)
        c, s = np.cos(turn), np.sin(turn)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ own.T


@dataclass(frozen=True)
class ObjectType:
    build: Callable[[Shapes], None]
    radius: float  # the circle it fits inside however it is turned, for placing things without overlap
    core: float  # the circle it always covers however it is turned: nothing else can stand there
    height: float
    stands: Rest  # required, so that no object can be added without saying how it should sit
    lies: Rest | None = None  # how it lies when it is out to be used, if that isn't how it stands
    upright: Rest | None = None  # how it stands when it is put away, if that isn't how it stands: books only
    flat: bool = False  # can't stand by itself, so it lies wherever it is put
    kept_in: str | None = None  # what it stands in as long as nobody has used it


# How things face, seen from the chair. A book that is put away stands as on a bookshelf: the top of the page up and the
# spine towards the user. In use it lies with its front cover (its -y side) up, its spine on the left and the top of
# the page away from the user. `stands` is how it can be picked up in between: on one of its long edges.
ANY_WAY_ROUND = Rest()  # upright, and round enough that nobody can tell which way it faces
ON_A_LONG_EDGE = Rest(away=(0, 1, 0), same_every=180, either_edge=True)
SPINE_OUT = Rest(up=(-1, 0, 0), away=(0, 0, 1))
READY_TO_READ = Rest(up=(0, -1, 0), away=(-1, 0, 0))
LENGTHWAYS = Rest(away=(0, 1, 0), same_every=180)
HEAD_AWAY = Rest(up=(0, -1, 0), away=(0, 0, 1))  # cutlery: face up, handle towards the user
POINT_AWAY = replace(HEAD_AWAY, same_every=180, either_edge=True)  # pens: straight ahead is enough

OBJECTS: dict[str, ObjectType] = {
    "mug": ObjectType(
        _mug,
        0.065,
        0.036,
        0.095,
        stands=Rest(away=(0, 1, 0), within=50),
    ),
    "textbook": ObjectType(
        partial(_book, size=(0.24, 0.038, 0.17), mass=0.9, colour=(0.62, 0.13, 0.14, 1)),
        0.125,
        0.019,
        0.17,
        stands=ON_A_LONG_EDGE,
        lies=READY_TO_READ,
        upright=SPINE_OUT,
    ),
    "bowl": ObjectType(_bowl, 0.080, 0.075, 0.060, stands=ANY_WAY_ROUND),
    "pill_bottle": ObjectType(_pill_bottle, 0.030, 0.023, 0.082, stands=ANY_WAY_ROUND),
    "can": ObjectType(_can, 0.040, 0.033, 0.122, stands=ANY_WAY_ROUND),
    "novel": ObjectType(
        partial(_book, size=(0.20, 0.026, 0.13), mass=0.30, colour=(0.16, 0.42, 0.36, 1)),
        0.101,
        0.013,
        0.13,
        stands=ON_A_LONG_EDGE,
        lies=READY_TO_READ,
        upright=SPINE_OUT,
    ),
    "cookbook": ObjectType(
        partial(_book, size=(0.23, 0.030, 0.16), mass=0.65, colour=(0.86, 0.52, 0.18, 1), title=WHITE),
        0.116,
        0.015,
        0.16,
        stands=ON_A_LONG_EDGE,
        lies=READY_TO_READ,
        upright=SPINE_OUT,
    ),
    "mouse": ObjectType(_mouse, 0.057, 0.031, 0.037, stands=Rest(away=(1, 0, 0))),
    "water_bottle": ObjectType(_water_bottle, 0.034, 0.034, 0.21, stands=ANY_WAY_ROUND),
    "gum": ObjectType(_gum, 0.041, 0.016, 0.012, stands=LENGTHWAYS),
    "eraser": ObjectType(_eraser, 0.030, 0.0115, 0.012, stands=LENGTHWAYS),
    "calculator": ObjectType(_calculator, 0.081, 0.035, 0.0165, stands=Rest(away=(-1, 0, 0))),
    "candle": ObjectType(_candle, 0.037, 0.036, 0.085, stands=ANY_WAY_ROUND),
    "camera": ObjectType(_camera, 0.061, 0.018, 0.072, stands=Rest(away=(0, -1, 0))),
    "chip_bag": ObjectType(_chip_bag, 0.080, 0.004, 0.20, stands=LENGTHWAYS),
    "tape_measure": ObjectType(_tape_measure, 0.060, 0.017, 0.068, stands=LENGTHWAYS),
    "ipad": ObjectType(
        _ipad,
        0.125,
        0.0031,
        0.179,
        stands=Rest(away=(0, 1, 0)),
        lies=Rest(up=(0, -1, 0), away=(-1, 0, 0), same_every=180),
    ),
    "notebook": ObjectType(
        _notebook,
        0.126,
        0.0075,
        0.177,
        stands=Rest(away=(0, 1, 0), either_edge=True),
        lies=READY_TO_READ,
        upright=SPINE_OUT,
    ),
    "pencil_cup": ObjectType(_pencil_cup, CUP_RADIUS, CUP_RADIUS, 0.143, stands=ANY_WAY_ROUND),
    "utensil_cup": ObjectType(_utensil_cup, CUP_RADIUS, CUP_RADIUS, 0.163, stands=ANY_WAY_ROUND),
    "charger": ObjectType(_charger, 0.044, 0.026, 0.028, stands=Rest(away=(1, 0, 0))),
    "plate": ObjectType(_plate, 0.084, 0.080, 0.028, stands=ANY_WAY_ROUND),
    "phone": ObjectType(_phone, 0.082, 0.035, 0.011, stands=Rest(away=(-1, 0, 0))),
    "sticky_notes": ObjectType(_sticky_notes, 0.046, 0.0255, 0.015, stands=Rest(away=(0, 1, 0))),
    "stapler": ObjectType(_stapler, 0.070, 0.0125, 0.045, stands=LENGTHWAYS),
    "remote": ObjectType(_remote, 0.088, 0.022, 0.021, stands=Rest(away=(-1, 0, 0))),
    "wallet": ObjectType(_wallet, 0.064, 0.036, 0.018, stands=LENGTHWAYS),
    "earbuds": ObjectType(_earbuds, 0.037, 0.0225, 0.021, stands=Rest(away=(0, 1, 0))),
    "lip_balm": ObjectType(_lip_balm, 0.0085, 0.0085, 0.068, stands=ANY_WAY_ROUND),
    "glasses": ObjectType(_glasses, 0.070, 0.0125, 0.039, stands=LENGTHWAYS),
    "paper_ball": ObjectType(
        partial(_crumpled, half=(0.030, 0.028, 0.025), dents=1, colour=WHITE, mass=0.006),
        0.036,
        0.025,
        0.050,
        stands=ANY_WAY_ROUND,
    ),
    "wrapper": ObjectType(
        partial(_crumpled, half=(0.050, 0.020, 0.013), dents=2, colour=(0.20, 0.42, 0.70, 1), mass=0.005),
        0.052,
        0.016,
        0.026,
        stands=ANY_WAY_ROUND,
    ),
    "apple": ObjectType(_apple, 0.036, 0.036, 0.066, stands=ANY_WAY_ROUND),
}
OBJECTS |= {
    kind: ObjectType(
        partial(_cutlery, kind=kind),
        0.080,
        CUTLERY[1] / 2,
        CUTLERY[2],
        stands=ANY_WAY_ROUND,
        lies=HEAD_AWAY,
        flat=True,
        kept_in="utensil_cup",
    )
    for kind in ("fork", "spoon", "knife")
}
OBJECTS |= {
    name: ObjectType(
        build,
        0.070,
        PEN[1] / 2,
        PEN[2],
        stands=ANY_WAY_ROUND,
        lies=POINT_AWAY,
        flat=True,
        kept_in="pencil_cup",
    )
    for name, build in (
        ("pencil", partial(_pen, colour=(0.95, 0.72, 0.15, 1), pencil=True)),
        ("blue_pen", partial(_pen, colour=(0.12, 0.22, 0.60, 1))),
        ("red_pen", partial(_pen, colour=(0.70, 0.12, 0.12, 1))),
    )
}


def rest_at(thing: str, spot: str) -> Rest | None:
    """How an object should sit on a spot, or None in the tub and the bin, where any way will do."""
    kind, place = OBJECTS[thing], L.PLACES[spot]
    if place.is_container:
        return None
    if kind.flat:  # nobody minds which way it points where it is only passed on or put away
        if place.any_way_round:
            return replace(kind.lies, same_every=90, within=45)
        return replace(kind.lies, same_every=90) if place.put_away else kind.lies
    if place.any_way_round:
        return replace(kind.stands, away=None)
    if place.turn is not None:  # exactly so, or the arm can't swing it upright from there
        return replace(kind.stands, away=(1, 0, 0), same_every=360, within=10, angled=place.turn - 180)
    if kind.upright and place.put_away:
        return kind.upright
    if kind.lies and not place.put_away:
        return kind.lies
    return replace(kind.stands, angled=place.angled)


def lies_there(thing: str, spot: str) -> bool:
    """Does it lie flat on this spot, instead of standing?"""
    rest, lies = rest_at(thing, spot), OBJECTS[thing].lies
    return rest is not None and lies is not None and rest.up == lies.up


def is_book(thing: str) -> bool:
    """Does it stand upright in the row when it is put away?"""
    return OBJECTS[thing].upright is not None


ON_TOP = "on_"  # "on_novel" is the place on top of the novel


def book_below(spot: str) -> str | None:
    """The book that this place is on top of, or None if it is an ordinary spot."""
    name = spot.removeprefix(ON_TOP)
    return name if name != spot and name in OBJECTS and is_book(name) else None


# What the final film is about. Kept apart, so that the random desks, and what was measured on them, stay as they were.
FOR_THE_FILM = ("linear_algebra", "physics", "calculus", "black_bowl", "ramekin", "cookie_box")
OBJECTS |= {
    name: ObjectType(
        partial(_book, size=size, mass=mass, colour=colour, title=WHITE),
        radius,
        size[1] / 2,
        size[2],
        stands=ON_A_LONG_EDGE,
        lies=READY_TO_READ,
        upright=SPINE_OUT,
    )
    for name, size, mass, colour, radius in (
        ("linear_algebra", (0.24, 0.038, 0.17), 0.9, (0.07, 0.15, 0.31, 1), 0.125),
        ("physics", (0.23, 0.030, 0.16), 0.65, (0.06, 0.36, 0.38, 1), 0.116),
        ("calculus", (0.21, 0.028, 0.14), 0.45, (0.77, 0.24, 0.15, 1), 0.106),
    )
}
OBJECTS |= {
    "black_bowl": ObjectType(
        partial(_bowl, colour=(0.10, 0.10, 0.11, 1)), 0.080, 0.075, 0.060, stands=ANY_WAY_ROUND
    ),
    "ramekin": ObjectType(_ramekin, 0.036, 0.036, 0.040, stands=ANY_WAY_ROUND),
    "cookie_box": ObjectType(_cookies, 0.074, 0.035, 0.039, stands=Rest(away=(0, 1, 0))),
}

FIRST_FIVE = ("mug", "textbook", "bowl", "pill_bottle", "can")


def add_object(name: str, worldbody: ET.Element, asset: ET.Element) -> None:
    body = ET.SubElement(worldbody, "body", name=name)
    ET.SubElement(body, "freejoint", name=f"{name}_joint")
    OBJECTS[name].build(Shapes(body, asset))
