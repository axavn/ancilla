"""The simulated work table: two Franka Panda arms, a wall behind, our own furniture and the objects.

The arms are MuJoCo Menagerie's Panda, downloaded by scripts/get_robot.py. Everything else is written here as
MuJoCo XML. Names inside an arm start with its side, such as "left/joint1" or "right/hand".
"""

import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from . import furniture
from . import layout as L
from .contacts import carefully
from .objects import OBJECTS, Rest, add_object, is_book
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


class Reads:
    """Where the objects are, read from `model` and `data`: the real ones here, or what the arms can see (eyes.py)."""

    model: mujoco.MjModel
    data: mujoco.MjData

    def object_pose(self, name: str) -> tuple[np.ndarray, float]:
        """An object's position from the table centre, and how far it leans from upright in degrees."""
        body = self.data.body(name)
        up = body.xmat[8]
        return body.xpos - (0, 0, L.TABLE_HEIGHT), float(np.degrees(np.arccos(np.clip(up, -1, 1))))

    def object_turn(self, name: str) -> float:
        """Which way an object's own x axis points, in radians anticlockwise seen from above."""
        rotation = self.data.body(name).xmat.reshape(3, 3)
        return float(np.arctan2(rotation[1, 0], rotation[0, 0]))

    def rotation(self, name: str) -> np.ndarray:
        """An object's rotation matrix: the columns are where its own x, y and z axes point."""
        return self.data.body(name).xmat.reshape(3, 3).copy()

    def middle(self, name: str) -> np.ndarray:
        """The middle of an object, from the table centre. Unlike its origin, this stays put when it lies down."""
        centre = self.rotation(name) @ (0, 0, OBJECTS[name].height / 2)
        return self.data.body(name).xpos - (0, 0, L.TABLE_HEIGHT) + centre

    def bottom(self, name: str) -> float:
        """How high its lowest solid point is above the table."""
        lowest = np.inf
        for g in np.flatnonzero(self.model.geom_bodyid == self.model.body(name).id):
            if self.model.geom_contype[g]:
                middle, half = self.model.geom_aabb[g][:3], self.model.geom_aabb[g][3:]
                down = self.data.geom_xmat[g].reshape(3, 3)[2]
                lowest = min(lowest, self.data.geom_xpos[g][2] + down @ middle - np.abs(down) @ half)
        return float(lowest - L.TABLE_HEIGHT)


class TableScene(Reads):
    """Two arms, a table against a wall, a dish tub, a bin, a laptop, a lamp, a rack and the objects.

    Without a list of objects, it is a lived-in desk: everything that has a home, and a few loose things.
    """

    def __init__(self, objects: tuple[str, ...] | None = None, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.object_names = lived_in_desk(self.rng) if objects is None else tuple(objects)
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
        self._add_furniture()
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

    def _static(self, name: str, x: float, y: float, z: float = L.TABLE_HEIGHT, turn: float = 0.0) -> Shapes:
        quat = fmt((np.cos(turn / 2), 0, 0, np.sin(turn / 2)))
        body = ET.SubElement(self._world, "body", name=name, pos=fmt((x, y, z)), quat=quat)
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

    def _add_furniture(self) -> None:
        x, y, turn = L.LAPTOP
        half = turn / 2
        at = {"pos": f"{x} {y} {L.TABLE_HEIGHT + 0.0005}", "quat": f"{np.cos(half)} 0 0 {np.sin(half)}"}
        laptop = ET.SubElement(self._world, "body", name="laptop", **at)
        ET.SubElement(laptop, "freejoint", name="laptop_joint")  # it can be carried, by both arms together
        furniture.laptop(Shapes(laptop, self._asset))
        furniture.lamp(self._static("lamp", *L.LAMP))
        furniture.rack(self._static("rack", *L.RACK, turn=L.RACK_TURN))

    # --- the lamp -------------------------------------------------------------------------------

    @property
    def lamp_on(self) -> bool:
        return bool(self.model.light(L.LAMP_LIGHT).active[0])

    def _light_up(self, on: bool) -> None:
        self.model.light(L.LAMP_LIGHT).active[0] = on
        self.model.mat("bulb").emission[0] = 1.0 if on else 0.0

    def react(self) -> None:
        """What the desk does by itself, asked after every tick: the lamp goes on or off each time its button goes down."""
        down = -self.data.joint(L.LAMP_BUTTON).qpos[0] / L.BUTTON_TRAVEL
        if not self._button_down and down > 0.7:
            self._button_down = True
            self._light_up(not self.lamp_on)
        elif down < 0.3:
            self._button_down = False

    # --- starting a run -------------------------------------------------------------------------

    def reset(self) -> None:
        """Arms back to rest, tidy things in their homes and loose ones somewhere new.

        Make a new Mover or Arms afterwards.
        """
        mujoco.mj_resetData(self.model, self.data)
        self._button_down = False
        self._light_up(False)
        for side in L.ARMS:
            for k, angle in enumerate(HOME, start=1):
                self.data.joint(f"{side}/joint{k}").qpos = angle
            for k in (1, 2):
                self.data.joint(f"{side}/finger_joint{k}").qpos = FINGERS_OPEN
            self.data.actuator(f"{side}/fingers").ctrl = FINGERS_OPEN
        for name in filter(L.HOMES.get, self.object_names):  # the cup before what stands in it
            x, y, z, turn = L.HOMES[name]
            if OBJECTS[name].kept_in in self.object_names:
                self.stand_in(name)
            elif OBJECTS[name].flat:
                self.lay(name, (x, y, z + 0.0002), OBJECTS[name].lies)
            else:
                self.place(name, (x, y, z + 0.001), turn)
        for name, (x, y, turn) in random_start(self.object_names, self.rng).items():
            if is_book(name):  # lying about, more or less straight
                askew = MOST_ASKEW * turn / np.pi
                self.lay(name, (x, y, 0.001), replace(OBJECTS[name].lies, angled=askew))
            else:
                self.place(name, (x, y, 0.001), turn)
        carefully(mujoco.mj_forward, self.model, self.data)

    def place(self, name: str, position, turn: float = 0.0) -> None:
        """Put an object somewhere instantly (for setting up a scene, never for the arms to cheat with)."""
        x, y, z = position
        self.set_pose(name, [x, y, z + L.TABLE_HEIGHT, np.cos(turn / 2), 0, 0, np.sin(turn / 2)])

    def stand_in(self, name: str) -> None:
        """Put a fork or a pen in its cup, leaning against its own side of the rim."""
        (x, y, _, side), lean = L.HOMES[name], L.LEANS_IN_CUP
        cup, at_home = self.data.body(OBJECTS[name].kept_in).xpos, L.HOMES[OBJECTS[name].kept_in]
        from_middle = np.hypot(x - at_home[0], y - at_home[1])
        out, quat = np.array([np.cos(side), np.sin(side), 0.0]), np.zeros(4)
        tilted = np.array([[np.cos(lean), 0, np.sin(lean)], [0, 1, 0], [-np.sin(lean), 0, np.cos(lean)]])
        around = np.array([[out[0], -out[1], 0], [out[1], out[0], 0], [0, 0, 1]])
        mujoco.mju_mat2Quat(quat, (around @ tilted).ravel())
        self.set_pose(name, [*(cup + from_middle * out + (0, 0, L.CUP_FLOOR + 0.001)), *quat])

    def lay(self, name: str, position, rest: Rest) -> None:
        """Like place(), but resting any way: its middle goes above this point, its lowest side on it."""
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rest.rotation().ravel())
        self.set_pose(name, [0, 0, L.TABLE_HEIGHT, *quat])
        x, y, z = np.asarray(position, float) - (*self.middle(name)[:2], self.bottom(name))
        self.set_pose(name, [x, y, z + L.TABLE_HEIGHT, *quat])

    def set_pose(self, name: str, pose) -> None:
        """Like place(), but leaning any way: position from the floor, then a rotation quaternion."""
        joint = self.data.joint(f"{name}_joint")
        joint.qpos, joint.qvel = pose, 0
        mujoco.mj_kinematics(self.model, self.data)  # or object_pose would report the old place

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
    <material name="bulb" rgba="1.0 0.97 0.88 1" emission="0"/>
    <material name="walnut" rgba="0.36 0.25 0.18 1" specular="0.15" shininess="0.2"/>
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


MOST_ASKEW = 20.0  # degrees. A flat book turned further than flat.SQUARE can't be pushed aside squarely
LOOSE = tuple(name for name in OBJECTS if name not in L.HOMES)  # these start scattered over the front


def lived_in_desk(rng: np.random.Generator, loose: int = 7) -> tuple[str, ...]:
    """Everything that has a home, and a random few of the rest: all of them at once would leave no room."""
    chosen = set(rng.choice(LOOSE, loose, replace=False))
    return tuple(name for name in OBJECTS if name in L.HOMES or name in chosen)


def room_to_start(name: str) -> float:
    """The radius of a circle that something loose stays inside. A book lying flat takes more room than one on its edge."""
    kind = OBJECTS[name]
    return float(np.hypot(kind.radius, kind.height / 2)) if is_book(name) else kind.radius


def random_start(names, rng: np.random.Generator) -> dict[str, tuple[float, float, float]]:
    """Pick a random (x, y, turn) for each loose object so that none overlap. Those with a home are left out."""
    names = [name for name in names if name not in L.HOMES]
    size = {name: room_to_start(name) for name in names}
    (x0, x1), (y0, y1) = L.START_AREA
    for _ in range(1000):
        placed: dict[str, tuple[float, float, float]] = {}
        for name in sorted(names, key=lambda n: -size[n]):  # biggest first
            for _ in range(50):
                x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
                gap = 0.02
                in_front = x - size[name] >= L.CONTAINERS_FRONT + gap
                if (
                    in_front
                    and L.can_start_at(x, y, size[name])
                    and all(
                        np.hypot(x - px, y - py) > size[name] + size[other] + gap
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
