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

    def part(self, name: str, pos, axis, travel: tuple[float, float], **joint) -> "Shapes":
        """A piece that slides along one direction, such as a button. Its joint has the same name."""
        body = ET.SubElement(self.body, "body", name=name, pos=fmt(pos))
        ET.SubElement(
            body, "joint", name=name, type="slide", axis=fmt(axis), range=fmt(travel), limited="true",
            **{key: f"{value:g}" for key, value in joint.items()},
        )  # fmt: skip
        return Shapes(body, self.asset)

    def _geom(self, kind: str, **attributes) -> None:
        self._count += 1
        ET.SubElement(self.body, "geom", name=f"{self.name}_{kind}{self._count}", **attributes)

    def collide(
        self,
        shape: str,
        size,
        pos,
        mass: float,
        quat=(1, 0, 0, 0),
        friction: float = 1.0,
        firm: bool = False,
    ) -> None:
        """Between two things, the rougher of them decides. So only smooth things can slide over each other.

        `firm` is for light things. In MuJoCo everything creeps a little between the fingers, and a spoon crept 12 mm while
        it was carried across the table. With contacts that react as fast as the time step allows, it is 2 mm.
        """
        self._geom(
            "col",
            type=shape,
            size=fmt(size),
            pos=fmt(pos),
            quat=fmt(quat),
            mass=fmt(mass),
            group="0",
            condim="4",
            friction=f"{friction:g} 0.005 0.0001",
            solref="0.004 1" if firm else "0.01 1",
            solmix="1000" if firm else "1",  # where a firm thing touches another, the contact is a firm one
            rgba="0.2 0.7 0.3 0.4",
        )

    def show(
        self, shape: str, size, pos, rgba=(1, 1, 1, 1), material: str | None = None, quat=(1, 0, 0, 0)
    ) -> None:
        look = {"material": material} if material else {"rgba": fmt(rgba)}
        self._geom("vis", type=shape, size=fmt(size), pos=fmt(pos), quat=fmt(quat), **_VISUAL, **look)

    def strip(self, name: str, size, pos, rgba) -> None:
        """Something flat with a name of its own, whose length scene.py changes while it is in use. For looks only."""
        ET.SubElement(
            self.body, "geom", name=name, type="box", size=fmt(size), pos=fmt(pos), rgba=fmt(rgba), **_VISUAL
        )

    def rod(self, start, end, radius: float, rgba, mass: float | None = None) -> None:
        """A round stick between two points. It can only be touched if it is given a mass."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        length = np.linalg.norm(end - start)
        x, y, z = (end - start) / length
        quat = (1, 0, 0, 0) if z > 1 - 1e-9 else np.array([1 + z, -y, x, 0]) / np.sqrt(2 * (1 + z))
        size, middle = (radius, length / 2), (start + end) / 2
        self.show("cylinder", size, middle, rgba=rgba, quat=quat)
        if mass is not None:
            self.collide("cylinder", size, middle, mass, quat=quat)

    def light(self, name: str, pos, towards) -> None:
        """A lamp that is off until somebody turns it on."""
        ET.SubElement(
            self.body, "light", name=name, pos=fmt(pos), dir=fmt(towards), active="false", cutoff="65", exponent="6",
            diffuse="1.6 1.25 0.75", specular="0.3 0.25 0.2", attenuation="0.6 0.4 1.2",
        )  # fmt: skip

    def box(self, half_size, pos, mass: float = 0.1, **look) -> None:
        """A box that is both seen and touched."""
        self.collide("box", half_size, pos, mass)
        self.show("box", half_size, pos, **look)

    def lathe(self, profile, rgba, stretch=(1.0, 1.0), shift=(0.0, 0.0)) -> None:
        """Spin a closed (radius, height) outline around the vertical axis, like a potter's wheel.

        `stretch` squashes the round shape into an oval by scaling x and y, and `shift` moves it off centre.
        """
        angles = np.linspace(0, 2 * np.pi, SIDES, endpoint=False)
        vertices = [
            (r * np.cos(a) * stretch[0] + shift[0], r * np.sin(a) * stretch[1] + shift[1], z)
            for r, z in profile
            for a in angles
        ]
        faces, rings = [], len(profile)
        for ring in range(rings):
            here, above = ring * SIDES, ((ring + 1) % rings) * SIDES
            for i in range(SIDES):
                j = (i + 1) % SIDES
                faces += [(here + i, here + j, above + j), (here + i, above + j, above + i)]
        self.mesh(vertices, faces, rgba)

    def blocks(self, middles, half_size, rgba) -> None:
        """Many equal boxes drawn as one shape, such as keys. The arms never notice them, so they cost little."""
        corners = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half_size
        sides = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        triangles = np.array([t for a, b, c, d in sides for t in ((a, b, c), (a, c, d))])
        middles = np.asarray(middles, float)
        vertices = (middles[:, None] + corners).reshape(-1, 3)
        self.mesh(vertices, np.concatenate([triangles + 8 * i for i in range(len(middles))]), rgba)

    def mesh(self, vertices, faces, rgba) -> None:
        """Any shape made of triangles, for looks only."""
        self._count += 1
        mesh = f"{self.name}_mesh{self._count}"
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
