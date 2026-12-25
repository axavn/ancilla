"""Helpers that write MuJoCo XML.

Every solid thing gets two versions of its shape:
  * collision (group 0): a few simple boxes and cylinders. The physics uses these. Hidden in pictures.
  * visual    (group 1): the nice-looking version. It has no effect on the physics.
"""

import xml.etree.ElementTree as ET

import numpy as np

SIDES = 40  # how many flat faces make up a round visual shape


def fmt(values) -> str:
    return " ".join(f"{v:.6g}" for v in np.atleast_1d(values))


class Shapes:
    """Collects the shapes of one body, plus the meshes and materials they need."""

    def __init__(self, body: ET.Element, asset: ET.Element):
        self.body, self.asset, self.name, self._count = body, asset, body.get("name"), 0

    def _geom(self, kind: str, **attributes) -> None:
        self._count += 1
        ET.SubElement(self.body, "geom", name=f"{self.name}_{kind}{self._count}", **attributes)

    def collide(self, shape: str, size, pos, mass: float, quat=(1, 0, 0, 0)) -> None:
        self._geom(
            "col",
            type=shape,
            size=fmt(size),
            pos=fmt(pos),
            quat=fmt(quat),
            mass=fmt(mass),
            group="0",
            condim="4",
            friction="1 0.005 0.0001",
            solref="0.01 1",
            rgba="0.2 0.7 0.3 0.4",
        )

    def show(self, shape: str, size, pos, rgba=(1, 1, 1, 1), material: str | None = None) -> None:
        look = {"material": material} if material else {"rgba": fmt(rgba)}
        self._geom("vis", type=shape, size=fmt(size), pos=fmt(pos), **_VISUAL, **look)

    def box(self, half_size, pos, mass: float = 0.1, **look) -> None:
        """A box that is both seen and touched."""
        self.collide("box", half_size, pos, mass)
        self.show("box", half_size, pos, **look)

    def lathe(self, profile, rgba) -> None:
        """Spin a closed (radius, height) outline around the vertical axis, like a potter's wheel."""
        self._count += 1
        mesh = f"{self.name}_mesh{self._count}"
        angles = np.linspace(0, 2 * np.pi, SIDES, endpoint=False)
        vertices = [(r * np.cos(a), r * np.sin(a), z) for r, z in profile for a in angles]
        faces, rings = [], len(profile)
        for ring in range(rings):
            here, above = ring * SIDES, ((ring + 1) % rings) * SIDES
            for i in range(SIDES):
                j = (i + 1) % SIDES
                faces += [(here + i, here + j, above + j), (here + i, above + j, above + i)]
        ET.SubElement(
            self.asset,
            "mesh",
            name=mesh,
            vertex=fmt(np.ravel(vertices)),
            face=" ".join(str(v) for v in np.ravel(faces)),
            inertia="shell",
        )
        # MuJoCo re-centres meshes on their centre of mass, then puts them back using the geom pose.
        self._geom("vis", type="mesh", mesh=mesh, rgba=fmt(rgba), **_VISUAL)

    def ring(
        self, radius: float, bottom: float, top: float, thickness: float, mass: float, pieces=12, lean=0.0
    ):
        """A hollow round wall for the physics, built from flat boxes. Meshes would be filled in solid."""
        half_width = (radius + thickness / 2) * np.tan(np.pi / pieces)
        for k in range(pieces):
            a = 2 * np.pi * k / pieces
            turn = np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
            tilt = np.array([np.cos(lean / 2), 0, np.sin(lean / 2), 0])
            self.collide(
                "box",
                (thickness / 2, half_width, (top - bottom) / 2 / np.cos(lean)),
                (radius * np.cos(a), radius * np.sin(a), (top + bottom) / 2),
                mass / pieces,
                quat=_multiply(turn, tilt),
            )


_VISUAL = {"group": "1", "contype": "0", "conaffinity": "0", "mass": "0"}


def _multiply(a, b):
    """Combine two rotations written as quaternions (w, x, y, z)."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )
