"""The simulated work table: two Franka Panda arms, a wall behind, our own furniture and the objects.

The arms are MuJoCo Menagerie's Panda, downloaded by scripts/get_robot.py. Everything else is written here as
MuJoCo XML. Names inside an arm start with its side, such as "left/joint1" or "right/hand".
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from . import layout as L
from .objects import OBJECTS, add_object
from .shapes import Shapes, fmt

ROBOT = Path(__file__).resolve().parents[2] / "robot" / "franka_emika_panda" / "panda.xml"

# Resting pose: hands pulled back over their own half of the table, fingers down, clear of each other.
HOME = np.array([0.0, -0.55, 0.0, -2.45, 0.0, 1.90, np.pi / 4])

TORQUE = (87, 87, 87, 87, 12, 12, 12)  # the most each joint's motor can turn with, in newton metres
SQUEEZE = 20.0  # newtons from each finger. The real hand can do 35 for as long as it likes
GRIP_POINT = 0.107  # from the hand's origin, along the fingers: 4 mm short of the fingertips

CAMERAS = {  # name: (position, point it looks at), measured from the middle of the table top
    "user": ((1.55, 0.0, 1.15), (-0.05, 0.0, 0.10)),
    "corner": ((1.15, 1.25, 0.95), (-0.05, 0.0, 0.10)),
    "above": ((0.05, 0.0, 2.25), (0.0, 0.0, 0.0)),
}


class TableScene:
    """Two arms, a table against a wall, a dish tub, a bin and the objects."""

    def __init__(self, objects: tuple[str, ...] = tuple(OBJECTS), seed: int | None = None):
        self.object_names = tuple(objects)
        self.rng = np.random.default_rng(seed)
        self.model = self._build()
        self.data = mujoco.MjData(self.model)
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self.reset()

    # --- building -------------------------------------------------------------------------------

    def _build(self) -> mujoco.MjModel:
        root = ET.fromstring(ROOM)
        self._world, self._asset = root.find("worldbody"), root.find("asset")
        self._add_cameras()
        self._add_table()
        self._add_containers()
        for name in self.object_names:
            add_object(name, self._world, self._asset)
        spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
        for side, turn in zip(L.ARMS, (np.pi / 2, -np.pi / 2), strict=True):
            place = spec.worldbody.add_frame(
                pos=[*L.ARM_BASE[side], L.TABLE_HEIGHT], quat=[np.cos(turn / 2), 0, 0, np.sin(turn / 2)]
            )
            spec.attach(_panda(), prefix=f"{side}/", frame=place)
        return spec.compile()

    def _add_cameras(self) -> None:
        for name, (eye, target) in CAMERAS.items():
            eye, target = np.array(eye), np.array(target)
            back = (eye - target) / np.linalg.norm(eye - target)
            right = np.cross((0, 0, 1) if name != "above" else (-1, 0, 0), back)
            right /= np.linalg.norm(right)
            ET.SubElement(
                self._world,
                "camera",
                name=name,
                fovy="42",
                pos=fmt(eye + (0, 0, L.TABLE_HEIGHT)),
                xyaxes=fmt([*right, *np.cross(back, right)]),
            )

    def _static(self, name: str, x: float, y: float, z: float = L.TABLE_HEIGHT) -> Shapes:
        body = ET.SubElement(self._world, "body", name=name, pos=fmt((x, y, z)))
        return Shapes(body, self._asset)

    def _add_table(self) -> None:
        (depth, width, thick), steel, leg = L.TABLE_SIZE, (0.16, 0.17, 0.19, 1), 0.025
        table = self._static("table", 0, 0, 0)
        table.box((depth / 2, width / 2, thick / 2), (0, 0, L.TABLE_HEIGHT - thick / 2), material="wood")
        under = L.TABLE_HEIGHT - thick
        for x in (-1, 1):
            at = x * (depth / 2 - 0.06)
            for y in (-1, 1):
                table.box((leg, leg, under / 2), (at, y * (width / 2 - 0.06), under / 2), rgba=steel)
            table.box((leg / 2, width / 2 - 0.06, leg), (at, 0, under - leg), rgba=steel)

        room, half = self._static("wall", L.WALL_X, 0, 0), 0.05
        room.box((half, 2.5, 1.4), (-half, 0, 1.4), material="paint")
        room.show("box", (0.006, 2.5, 0.05), (0.006, 0, 0.05), rgba=(0.93, 0.93, 0.91, 1))  # skirting board

    def _add_containers(self) -> None:
        tub, (d, w, h), wall = self._static("dish_tub", *L.TUB_CENTRE), L.TUB_SIZE, 0.004
        grey = (0.55, 0.62, 0.68, 1)
        tub.box((d / 2, w / 2, wall), (0, 0, wall), rgba=grey)
        for end in (-1, 1):
            tub.box((d / 2, wall, h / 2), (0, end * (w / 2 - wall), h / 2), rgba=grey)
            tub.box((wall, w / 2, h / 2), (end * (d / 2 - wall), 0, h / 2), rgba=grey)

        trash, r, h = self._static("trash_bin", *L.BIN_CENTRE), L.BIN_RADIUS, L.BIN_HEIGHT
        base = r * 0.82
        trash.lathe(
            [(0.0005, 0), (base, 0), (r, h), (r - 0.004, h), (base - 0.004, 0.005), (0.0005, 0.005)],
            (0.20, 0.21, 0.23, 1),
        )
        trash.collide("cylinder", (base, 0.003), (0, 0, 0.003), 0.1)
        trash.ring((base + r) / 2 - 0.002, 0, h, 0.004, 0.1, lean=np.arctan2(r - base, h))

    # --- starting a run -------------------------------------------------------------------------

    def reset(self) -> None:
        """Arms back to rest and the objects somewhere new. Make a new Mover or Arms afterwards."""
        mujoco.mj_resetData(self.model, self.data)
        for side in L.ARMS:
            for k, angle in enumerate(HOME, start=1):
                self.data.joint(f"{side}/joint{k}").qpos = angle
            for k in (1, 2):
                self.data.joint(f"{side}/finger_joint{k}").qpos = FINGERS_OPEN
            self.data.actuator(f"{side}/fingers").ctrl = FINGERS_OPEN
        for name, (x, y, turn) in random_start(self.object_names, self.rng).items():
            self.place(name, (x, y, 0.001), turn)
        mujoco.mj_forward(self.model, self.data)

    def place(self, name: str, position, turn: float = 0.0) -> None:
        """Put an object somewhere instantly (for setting up a scene, never for the arms to cheat with)."""
        x, y, z = position
        self.set_pose(name, [x, y, z + L.TABLE_HEIGHT, np.cos(turn / 2), 0, 0, np.sin(turn / 2)])

    def set_pose(self, name: str, pose) -> None:
        """Like place(), but leaning any way: position from the floor, then a rotation quaternion."""
        joint = self.data.joint(f"{name}_joint")
        joint.qpos, joint.qvel = pose, 0
        mujoco.mj_kinematics(self.model, self.data)  # or object_pose would report the old place

    def object_pose(self, name: str) -> tuple[np.ndarray, float]:
        """An object's position from the table centre, and how far it leans from upright in degrees."""
        body = self.data.body(name)
        up = body.xmat[8]
        return body.xpos - (0, 0, L.TABLE_HEIGHT), float(np.degrees(np.arccos(np.clip(up, -1, 1))))

    def object_turn(self, name: str) -> float:
        """Which way an object's own x axis points, in radians anticlockwise seen from above."""
        rotation = self.data.body(name).xmat.reshape(3, 3)
        return float(np.arctan2(rotation[1, 0], rotation[0, 0]))

    def picture(self, camera: str = "user", width: int = 1280, height: int = 800) -> np.ndarray:
        renderer = self._renderers.get((width, height))
        if renderer is None:
            renderer = self._renderers[width, height] = mujoco.Renderer(self.model, height, width)
        renderer.update_scene(self.data, camera, looks())
        return renderer.render()

    @property
    def mj(self) -> tuple[mujoco.MjModel, mujoco.MjData]:
        return self.model, self.data


def looks() -> mujoco.MjvOption:
    """What to draw: the nice shapes, not the plain ones used only for collisions."""
    options = mujoco.MjvOption()
    hide_collision_shapes(options)
    return options


def hide_collision_shapes(options: mujoco.MjvOption) -> None:
    options.geomgroup[0] = 0  # ours
    options.geomgroup[3] = 0  # the arms'


FINGERS_OPEN, FINGERS_SHUT = (
    0.04,
    -0.02,
)  # aimed past shut, so that thin things are squeezed as hard as fat ones

ROOM = """
<mujoco model="ancilla">
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="20"/>
  <size memory="64M"/>
  <visual>
    <global offwidth="1920" offheight="1200"/>
    <headlight ambient="0.32 0.32 0.34" diffuse="0.28 0.28 0.28" specular="0 0 0"/>
    <quality shadowsize="8192"/>
  </visual>
  <asset>
    <material name="wood" rgba="0.80 0.64 0.45 1" specular="0.15" shininess="0.2"/>
    <material name="paint" rgba="0.80 0.83 0.82 1" specular="0" shininess="0"/>
    <texture name="planks" type="2d" builtin="checker" rgb1="0.46 0.43 0.40" rgb2="0.43 0.40 0.37"
      width="256" height="256"/>
    <material name="floor" texture="planks" texrepeat="6 6" specular="0.05" shininess="0"/>
    <texture type="skybox" builtin="gradient" rgb1="0.90 0.92 0.94" rgb2="0.75 0.78 0.82" width="256" height="256"/>
  </asset>
  <worldbody>
    <light pos="0.5 -0.6 2.6" dir="-0.2 0.25 -1" type="directional" diffuse="0.5 0.5 0.48"
      specular="0.2 0.2 0.2"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="floor" group="1"/>
  </worldbody>
</mujoco>
"""


def _panda() -> mujoco.MjSpec:
    """Menagerie's Panda with our own motors.

    Its motors take a target angle and push towards it. Ours take a raw torque, because arms.py works out
    how hard to push. Its fingers squeeze with only 2 N each, too little to lift the textbook, so they are
    stronger here. A bar links the two, as in the real hand, so they always close evenly.
    """
    if not ROBOT.exists():
        raise FileNotFoundError(f"{ROBOT} is missing. Run: uv run python scripts/get_robot.py")
    panda = mujoco.MjSpec.from_file(str(ROBOT))
    for old in [*panda.actuators, *panda.keys]:
        panda.delete(old)
    for k, limit in enumerate(TORQUE, start=1):
        motor = panda.add_actuator(name=f"motor{k}", target=f"joint{k}")
        motor.trntype = mujoco.mjtTrn.mjTRN_JOINT
        motor.ctrllimited, motor.ctrlrange = True, (-limit, limit)
    # The tendon "split" shares its pull between the fingers, half each.
    fingers = panda.add_actuator(name="fingers", target="split")
    fingers.trntype = mujoco.mjtTrn.mjTRN_TENDON
    fingers.set_to_position(kp=2000)
    fingers.ctrllimited, fingers.ctrlrange = True, (FINGERS_SHUT, FINGERS_OPEN)
    fingers.forcelimited, fingers.forcerange = True, (-2 * SQUEEZE, 2 * SQUEEZE)
    for k in (1, 2):
        panda.joint(f"finger_joint{k}").damping = [100, 0, 0]  # shuts at 0.2 m/s; without it they slam
    half = np.sqrt(0.5)
    panda.body("hand").add_site(name="grip", pos=[0, 0, GRIP_POINT], quat=[half, 0, 0, -half], group=4)
    return panda


def random_start(names, rng: np.random.Generator) -> dict[str, tuple[float, float, float]]:
    """Pick a random (x, y, turn) for each object so that none overlap."""
    (x0, x1), (y0, y1) = L.START_AREA
    for _ in range(1000):
        placed: dict[str, tuple[float, float, float]] = {}
        for name in sorted(names, key=lambda n: -OBJECTS[n].radius):  # biggest first
            for _ in range(50):
                x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
                gap = 0.02
                in_front = x - OBJECTS[name].radius >= L.CONTAINERS_FRONT + gap
                if (
                    in_front
                    and L.can_start_at(x, y)
                    and all(
                        np.hypot(x - px, y - py) > OBJECTS[name].radius + OBJECTS[other].radius + gap
                        for other, (px, py, _) in placed.items()
                    )
                ):
                    placed[name] = (x, y, rng.uniform(-np.pi, np.pi))
                    break
            else:
                break  # no room left: start again
        else:
            return placed
    raise RuntimeError(f"could not fit {len(names)} objects in the start area")
