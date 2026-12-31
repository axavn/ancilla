"""Writes down what happened on the desk, so that Blender can draw it again and make it look real.

Nothing is made up later: a take holds every visible shape and where each one really was, 25 times a second. The
simulation stands still while an arm plans, so those pauses are not in a take.
"""

from pathlib import Path

import mujoco
import numpy as np

from .scene import TableScene

FPS = 25
SHAPES = {
    int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
    int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
    int(mujoco.mjtGeom.mjGEOM_BOX): "box",
    int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
}


class Take:
    """Call `snap` for every frame, and `save` at the end."""

    def __init__(self, env: TableScene):
        self.env = env
        self.bodies, self.sizes, self.lamp, self.power, self.words = [], [], [], [], []
        model = env.model
        self.seen = [g for g in range(model.ngeom) if model.geom_group[g] in (1, 2)]

    def snap(self, words: str = "") -> None:
        data = self.env.data
        self.bodies.append(np.hstack([data.xpos, data.xquat]).astype(np.float32))
        self.sizes.append(
            np.hstack([self.env.model.geom_size[self.seen], self.env.model.geom_pos[self.seen]])
        )
        self.lamp.append(self.env.lamp_on)
        self.power.append(self.env.plugged_in)
        self.words.append(words)

    def save(self, path: Path) -> Path:
        """One .npz file that numpy alone can read, since Blender has its own Python."""
        model = self.env.model
        shapes, meshes = {}, {}
        for g in self.seen:
            mesh = int(model.geom_dataid[g]) if SHAPES[int(model.geom_type[g])] == "mesh" else -1
            if mesh >= 0 and mesh not in meshes:
                first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                face, faces = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
                meshes[mesh] = len(meshes)
                shapes[f"vertices_{meshes[mesh]}"] = model.mesh_vert[first : first + count]
                shapes[f"faces_{meshes[mesh]}"] = model.mesh_face[face : face + faces]
        material = [int(model.geom_matid[g]) for g in self.seen]
        sizes = np.array(self.sizes, np.float32)
        changing = np.flatnonzero(np.ptp(sizes, axis=0).max(axis=1) > 1e-6)  # the tape, when it is pulled out
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            fps=FPS,
            bodies=np.array(self.bodies),
            lamp=np.array(self.lamp),
            power=np.array(self.power),
            words=np.array(self.words),
            shape=np.array([SHAPES[int(model.geom_type[g])] for g in self.seen]),
            name=np.array([model.geom(g).name for g in self.seen]),
            of=np.array([model.body(model.geom_bodyid[g]).name for g in self.seen]),
            body=model.geom_bodyid[self.seen],
            position=model.geom_pos[self.seen],
            turn=model.geom_quat[self.seen],
            size=sizes[0],
            changing=changing,
            changes=sizes[:, changing],
            mesh=np.array(
                [
                    meshes.get(int(model.geom_dataid[g]), -1)
                    if SHAPES[int(model.geom_type[g])] == "mesh"
                    else -1
                    for g in self.seen
                ]
            ),
            material=np.array(["" if m < 0 else model.mat(m).name for m in material]),
            colour=np.array(
                [
                    model.geom_rgba[g] if m < 0 else model.mat_rgba[m]
                    for g, m in zip(self.seen, material, strict=True)
                ]
            ),
            **shapes,
        )
        return path
