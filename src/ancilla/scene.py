"""The simulated table: robosuite's two Panda arms plus our own furniture and objects."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from robosuite.environments.manipulation.two_arm_env import TwoArmEnv
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask

from . import layout as L
from .objects import OBJECTS, add_object
from .shapes import Shapes, fmt

# Resting pose: hands pulled back over their own half of the table, fingers down, clear of each other.
HOME = np.array([0.0, -0.55, 0.0, -2.45, 0.0, 1.90, np.pi / 4])

CAMERAS = {  # name: (position, point it looks at), measured from the middle of the table top
    "user": ((1.55, 0.0, 1.15), (-0.05, 0.0, 0.10)),
    "corner": ((1.15, 1.25, 0.95), (-0.05, 0.0, 0.10)),
    "above": ((0.05, 0.0, 2.25), (0.0, 0.0, 0.0)),
}


class TableScene(TwoArmEnv):
    """Two arms, a table, a dish tub, a bin and the objects."""

    def __init__(self, objects: tuple[str, ...] = tuple(OBJECTS), **kwargs):
        self.object_names = tuple(objects)
        options = {
            "robots": ["Panda", "Panda"],
            "env_configuration": "opposed",
            "base_types": "NullMount",  # no pedestal: the arms are bolted to the table
            "initialization_noise": None,
            "has_renderer": False,
            "has_offscreen_renderer": False,
            "use_camera_obs": False,
            "control_freq": 20,
            "horizon": 10**9,
            "ignore_done": True,
        }
        super().__init__(**(options | kwargs))

    # --- building -------------------------------------------------------------------------------

    def _load_model(self) -> None:
        super()._load_model()
        for robot, arm, turn in zip(self.robots, L.ARMS, (np.pi / 2, -np.pi / 2), strict=True):
            robot.robot_model.set_base_xpos(np.array([*L.ARM_BASE[arm], L.TABLE_HEIGHT]))
            robot.robot_model.set_base_ori(np.array([0, 0, turn]))
            robot.init_qpos = HOME

        arena = TableArena(table_full_size=L.TABLE_SIZE, table_offset=(0, 0, L.TABLE_HEIGHT))
        arena.set_origin([0, 0, 0])
        self._add_looks(arena)
        self.model = ManipulationTask(arena, [robot.robot_model for robot in self.robots])
        self._add_furniture()
        self._set_lighting()
        self._remove_air()
        self._limit_memory()
        for name in self.object_names:
            add_object(name, self.model.worldbody, self.model.asset)

    def _add_looks(self, arena: TableArena) -> None:
        ET.SubElement(
            arena.asset, "material", name="wood", rgba="0.80 0.64 0.45 1", specular="0.15", shininess="0.2"
        )
        arena.table_visual.set("material", "wood")
        for name, (eye, target) in CAMERAS.items():
            eye, target = np.array(eye), np.array(target)
            back = (eye - target) / np.linalg.norm(eye - target)
            right = np.cross((0, 0, 1) if name != "above" else (-1, 0, 0), back)
            right /= np.linalg.norm(right)
            ET.SubElement(
                arena.worldbody,
                "camera",
                name=name,
                mode="fixed",
                fovy="42",
                pos=fmt(eye + (0, 0, L.TABLE_HEIGHT)),
                xyaxes=fmt([*right, *np.cross(back, right)]),
            )

    def _set_lighting(self) -> None:
        for light in self.model.worldbody.findall("light"):
            self.model.worldbody.remove(light)
        ET.SubElement(
            self.model.worldbody,
            "light",
            pos="0.5 -0.6 2.6",
            dir="-0.2 0.25 -1",
            directional="true",
            diffuse="0.5 0.5 0.48",
            specular="0.2 0.2 0.2",
        )
        visual = self.model.root.find("visual")
        if visual is None:
            visual = ET.SubElement(self.model.root, "visual")
        for tag, settings in {
            "headlight": {"ambient": "0.32 0.32 0.34", "diffuse": "0.28 0.28 0.28", "specular": "0 0 0"},
            "quality": {"shadowsize": "8192"},
        }.items():
            found = visual.find(tag)
            (ET.SubElement(visual, tag) if found is None else found).attrib.update(settings)

    def _remove_air(self) -> None:
        """Turn air drag off. It should be tiny, but here it was strong enough to stall the wrists.

        MuJoCo guesses each part's size from its weight and inertia. robosuite's 10 gram fingertips have
        placeholder inertia, which makes them look like 2.4 m cubes pushing through the air.
        """
        self.model.root.find("option").set("density", "0")

    def _limit_memory(self) -> None:
        """Reserve 64 MB for each copy of the simulation. robosuite's settings reserve 1.3 GB and use 2 MB."""
        size = self.model.root.find("size")
        if size is None:
            size = ET.SubElement(self.model.root, "size")
        size.attrib.clear()
        size.set("memory", "64M")

    def _static(self, name: str, x: float, y: float) -> Shapes:
        body = ET.SubElement(self.model.worldbody, "body", name=name, pos=fmt((x, y, L.TABLE_HEIGHT)))
        return Shapes(body, self.model.asset)

    def _add_furniture(self) -> None:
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

    def _setup_references(self) -> None:
        super()._setup_references()
        self.sim.model.site_rgba[:, 3] = 0  # hide the grippers' coloured marker lines

    # --- starting a run -------------------------------------------------------------------------

    def _reset_internal(self) -> None:
        super()._reset_internal()
        for name, (x, y, turn) in random_start(self.object_names, self.rng).items():
            self.place(name, (x, y, 0.001), turn)

    def place(self, name: str, position, turn: float = 0.0) -> None:
        """Put an object somewhere instantly (for setting up a scene, never for the arms to cheat with)."""
        x, y, z = position
        pose = [x, y, z + L.TABLE_HEIGHT, np.cos(turn / 2), 0, 0, np.sin(turn / 2)]
        self.sim.data.set_joint_qpos(f"{name}_joint", np.array(pose))
        self.sim.data.set_joint_qvel(f"{name}_joint", np.zeros(6))
        mujoco.mj_kinematics(*self.mj)  # or object_pose would report the old place until the next step

    def object_pose(self, name: str) -> tuple[np.ndarray, float]:
        """An object's position from the table centre, and how far it leans from upright in degrees."""
        body = self.sim.model.body_name2id(name)
        up = self.sim.data.body_xmat[body].reshape(3, 3)[2, 2]
        position = self.sim.data.body_xpos[body] - (0, 0, L.TABLE_HEIGHT)
        return position, float(np.degrees(np.arccos(np.clip(up, -1, 1))))

    def object_turn(self, name: str) -> float:
        """Which way an object's own x axis points, in radians anticlockwise seen from above."""
        rotation = self.sim.data.body_xmat[self.sim.model.body_name2id(name)].reshape(3, 3)
        return float(np.arctan2(rotation[1, 0], rotation[0, 0]))

    def picture(self, camera: str = "user", width: int = 1280, height: int = 800) -> np.ndarray:
        return self.sim.render(width=width, height=height, camera_name=camera)[::-1]

    @property
    def mj(self) -> tuple[mujoco.MjModel, mujoco.MjData]:
        """MuJoCo's own model and data, for code that doesn't need robosuite."""
        return self.sim.model._model, self.sim.data._data

    # robosuite asks every task for these. We score runs ourselves, so there is nothing to reward here.
    def reward(self, action=None) -> float:
        return 0.0

    def _check_success(self) -> bool:
        return False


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
