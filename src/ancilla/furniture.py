"""The laptop, and the things that never move: the lamp and the rack. Sizes and places are in layout.py."""

import numpy as np

from . import layout as L
from .shapes import Shapes

ALUMINIUM, DARK, BLACK = (0.72, 0.74, 0.76, 1), (0.10, 0.11, 0.13, 1), (0.05, 0.05, 0.06, 1)


def laptop(s: Shapes) -> None:
    """Open, with x from the hinge towards the user."""
    depth, width, thick = L.LAPTOP_SIZE
    # A real 13-inch laptop weighs about 1.3 kg, most of it in the base. Otherwise it would tip over backwards.
    s.box((depth / 2, width / 2, thick / 2), (0, 0, thick / 2), mass=0.9, rgba=ALUMINIUM)
    rows, columns = np.linspace(-0.072, 0.004, 5), np.linspace(-0.125, 0.125, 14)
    s.show("box", (0.048, 0.136, 0.0003), (-0.034, 0, thick), rgba=(0.45, 0.46, 0.48, 1))
    s.blocks([(x, y, thick + 0.001) for x in rows for y in columns], (0.0080, 0.0082, 0.0008), DARK)
    s.show("box", (0.034, 0.055, 0.0004), (0.062, 0, thick), rgba=(0.62, 0.64, 0.66, 1))  # trackpad

    # The screen's own directions: `up` along it from the hinge and `out` of its face, towards the user.
    lean, lid = L.SCREEN_TILT, 0.0025
    up, out = np.array([-np.sin(lean), 0, np.cos(lean)]), np.array([np.cos(lean), 0, np.sin(lean)])
    turn = (np.cos(lean / 2), 0, -np.sin(lean / 2), 0)
    middle = np.array([-depth / 2, 0, thick]) + up * depth / 2
    s.collide("box", (lid, width / 2, depth / 2), middle, 0.4, quat=turn)
    s.show("box", (lid, width / 2, depth / 2), middle, rgba=ALUMINIUM, quat=turn)

    def panel(across, along, half_width, half_height, layer, rgba) -> None:
        at = middle + up * along + (0, across, 0) + out * (lid + 0.0004 * layer)
        s.show("box", (0.0004, half_width, half_height), at, rgba=rgba, quat=turn)

    panel(0, 0, width / 2 - 0.003, depth / 2 - 0.003, 0, BLACK)
    panel(0, 0.003, width / 2 - 0.009, depth / 2 - 0.012, 1, (0.20, 0.42, 0.66, 1))
    panel(-0.035, 0.012, 0.085, 0.062, 2, (0.95, 0.96, 0.97, 1))  # a document
    for line in range(7):
        panel(
            -0.045 - 0.008 * (line % 3),
            0.055 - 0.014 * line,
            0.055 - 0.008 * (line % 3),
            0.0022,
            3,
            ALUMINIUM,
        )
    panel(0.095, 0.022, 0.035, 0.045, 2, (0.16, 0.19, 0.25, 1))


def lamp(s: Shapes) -> None:
    """A desk lamp in the corner, leaning in over the table, with a switch on its cord."""
    green, brass = (0.10, 0.24, 0.20, 1), (0.72, 0.58, 0.32, 1)
    s.lathe([(0.0005, 0), (0.072, 0), (0.075, 0.004), (0.070, 0.016), (0.0005, 0.018)], green)
    s.collide("cylinder", (0.075, 0.009), (0, 0, 0.009), 1.0)
    x, y, top = np.subtract(L.LAMP_SWITCH, (*L.LAMP, 0))
    s.rod((0.07, 0, 0.003), (x, y, 0.003), 0.003, BLACK)
    thin = 0.0018  # half the thickness of the solid part of the button. It must not touch the case, even pressed all the way
    case = (top - 2 * thin - L.BUTTON_TRAVEL - 0.0005) / 2
    s.box((0.030, 0.014, case), (x, y, case), rgba=(0.92, 0.92, 0.90, 1))
    # The button goes down when it is pressed with 1 to 3 N, and comes back up by itself. scene.py turns the light on.
    button = s.part(
        L.LAMP_BUTTON,
        (x, y, top - thin),
        (0, 0, 1),
        (-L.BUTTON_TRAVEL, 0.0),
        stiffness=600,
        springref=0.0017,
        damping=2,
        armature=0.02,
    )
    button.collide("cylinder", (0.011, thin), (0, 0, 0), 0.005)
    button.show("cylinder", (0.011, 0.004), (0, 0, thin - 0.004), rgba=(0.78, 0.25, 0.20, 1))
    elbow, head = np.array([-0.045, -0.040, 0.27]), np.array([0.045, 0.035, 0.42])
    s.rod((-0.015, -0.012, 0.015), elbow, 0.006, brass, mass=0.1)
    s.rod(elbow, head, 0.006, brass, mass=0.1)
    s.show("sphere", (0.011,), elbow, rgba=brass)
    s.lathe(
        [
            (r, z + head[2])
            for r, z in (
                (0.0005, 0.02),
                (0.022, 0.018),
                (0.062, -0.055),
                (0.059, -0.055),
                (0.018, 0.012),
                (0.0005, 0.014),
            )
        ],
        green,
        shift=head[:2],
    )
    s.show("sphere", (0.022,), head - (0, 0, 0.022), material="bulb")
    s.light(L.LAMP_LIGHT, head - (0, 0, 0.05), (0.15, 0.12, -1))
    s.collide("cylinder", (0.062, 0.038), head - (0, 0, 0.017), 0.2)


def power_strip(s: Shapes) -> None:
    """A strip with three sockets that face the user. One of them has real holes, the other two are only pictures.

    The holes are 1.5 mm wider than the pins on every side. A real socket is tighter, but has slanted edges that guide them in.
    """
    (depth, width, height), white = L.STRIP_SIZE, (0.93, 0.93, 0.91, 1)
    y0, z0 = L.SOCKET[0] - L.STRIP[1], L.SOCKET[1]
    face, deep = depth / 2, L.PINS + 0.002
    wide, high = 0.0008 + 0.0015, 0.0032 + 0.0015  # half of each
    s.box(((depth - deep) / 2, width / 2, height / 2), (-deep / 2, 0, height / 2), rgba=white)
    at = face - deep / 2
    for low, top in ((0.0, z0 - high), (z0 + high, height)):
        s.box((deep / 2, width / 2, (top - low) / 2), (at, 0, (top + low) / 2), rgba=white)
    left, right = y0 - 0.0064, y0 + 0.0064
    for a, b in ((-width / 2, left - wide), (left + wide, right - wide), (right + wide, width / 2)):
        s.box((deep / 2, (b - a) / 2, high), (at, (a + b) / 2, z0), rgba=white)
    for y in (y0 - 0.07, y0 - 0.14):
        for pin in (-0.0064, 0.0064):
            s.show("box", (0.0003, 0.0011, 0.0042), (face, y + pin, z0), rgba=BLACK)
    s.show(
        "box", (0.004, 0.009, 0.0008), (0.0, width / 2 - 0.018, height), material="power"
    )  # glows while in use
    s.rod((-0.02, width / 2 - 0.01, 0.004), (L.WALL_X - L.STRIP[0], width / 2 + 0.012, 0.004), 0.0035, white)


def rack(s: Shapes) -> None:
    """Two slots a little wider than the iPad and the notebook."""
    from .objects import IPAD, NOTEBOOK

    (depth, width, height), floor, wall = L.RACK_SIZE, L.RACK_FLOOR, 0.002
    s.box((depth / 2, width / 2, floor / 2), (0, 0, floor / 2), material="walnut")
    for middle, thing in ((L.RACK_SLOT, IPAD), (-L.RACK_SLOT, NOTEBOOK)):
        for side in (-1, 1):
            x = middle + side * (thing[1] / 2 + 0.0015 + wall)
            s.box((wall, width / 2 - 0.02, height / 2), (x, 0, height / 2), material="walnut")
