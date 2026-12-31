"""Finding contacts without the simulator giving up.

MuJoCo 3.9.0 stops with an error when two boxes touch while they are parallel to within about a billionth of a radian: it
then finds nine contacts and has room for eight. That happens when things lie in a stack, and when the planner imagines a book
lying exactly level on top of another one. Tilted by a hair they give eight again, so that is what happens here.
"""

import re
from collections.abc import Callable

import mujoco
import numpy as np

A_HAIR = 1e-5  # radians: a hundredth of a millimetre over the length of a book, and never seen to fail
TRIES = 5


def _too_parallel(error: mujoco.FatalError) -> tuple[int, int]:
    """The two shapes it was about. Any other error is a real one."""
    pair = re.search(r"returned \d+ contacts for geom pair \((\d+), (\d+)\)", str(error))
    if pair is None:
        raise error
    return int(pair[1]), int(pair[2])


def _hair(attempt: int) -> np.ndarray:
    """A tiny turn about a level axis, as a quaternion. Not along an edge of anything, and larger each time."""
    turn = np.zeros(4)
    mujoco.mju_axisAngle2Quat(turn, np.array([np.cos(1.0), np.sin(1.0), 0.0]), A_HAIR * (attempt + 1))
    return turn


def find_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """What touches what, with every shape where it is now. For planning: nothing is moved, only the shape is tilted."""
    for attempt in range(TRIES):
        try:
            return mujoco.mj_collision(model, data)
        except mujoco.FatalError as error:
            shape, turn = _too_parallel(error)[1], np.zeros(9)
            mujoco.mju_quat2Mat(turn, _hair(attempt))
            data.geom_xmat[shape] = (turn.reshape(3, 3) @ data.geom_xmat[shape].reshape(3, 3)).ravel()
    mujoco.mj_collision(model, data)


def carefully(step: Callable, model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Take a step of the simulation that looks for contacts. If it has to, it tilts the loose thing itself by a hair."""
    for attempt in range(TRIES):
        try:
            return step(model, data)
        except mujoco.FatalError as error:
            for shape in _too_parallel(error):
                joint = model.body_jntadr[model.body_rootid[model.geom_bodyid[shape]]]
                if joint >= 0 and model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
                    start = model.jnt_qposadr[joint] + 3
                    tilted = np.zeros(4)
                    mujoco.mju_mulQuat(tilted, _hair(attempt), data.qpos[start : start + 4])
                    data.qpos[start : start + 4] = tilted
                    break
    step(model, data)
