"""What the arms can see: where everything is, but slightly wrong, as with the cameras of a real robot.

Each look puts every object a few millimetres and degrees away from where it really is. Looking again gives another
error, and that is why it can help to look again after something went wrong. Only where loose things are is uncertain.
The arms know their own joints exactly, the furniture doesn't move, and touch is not a matter of seeing.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import mujoco
import numpy as np

from . import layout as L
from .objects import OBJECTS
from .scene import Reads, TableScene

LAPTOP = "laptop"
OFF, TURNED = 0.004, 2.0  # the usual error: metres along x and along y, and degrees
IN_RACK = ("ipad", "notebook")
NEAR_SLOT, LIFTED = (
    0.03,
    0.02,
)  # seen this close to its slot, and no higher than this, it can only be standing in it


class Eyes(Reads):
    """Reads like the scene itself. With no error at all, it is the scene itself."""

    def __init__(self, env: TableScene, off: float = 0.0, turned: float = 0.0, seed: int | None = None):
        """`off` (metres, along x and along y) and `turned` (degrees) are the typical error: a third of them are larger."""
        self.model, self.object_names = env.model, env.object_names
        self.off, self.turned = off, np.radians(turned)
        self._env, self._rng = env, None
        if off or turned:  # the same desk gives the same errors again, unless another seed is asked for
            self._rng = np.random.default_rng(env.rng.integers(2**32) if seed is None else seed)
        self._seen, self._made_from = mujoco.MjData(env.model), None
        self._imagined: mujoco.MjData | None = None
        self._errors: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.look()

    @property
    def data(self) -> mujoco.MjData:
        """The world as it looks from here."""
        real = self._env.data
        if self._imagined is not None:
            return self._imagined
        if not self._errors:
            return real
        if self._made_from is None or not np.array_equal(real.qpos, self._made_from):
            self._made_from = real.qpos.copy()
            self._seen.qpos[:] = real.qpos
            for name, (shift, turn) in self._errors.items():
                body, quat = real.body(name), np.zeros(4)
                rotation = body.xmat.reshape(3, 3)
                mujoco.mju_mat2Quat(quat, (rotation @ turn).ravel())
                self._seen.joint(f"{name}_joint").qpos = [*(body.xpos + rotation @ shift), *quat]
            mujoco.mj_kinematics(self.model, self._seen)
        return self._seen

    @property
    def lamp_on(self) -> bool:
        """Nobody mistakes a light for the dark."""
        return self._env.lamp_on

    @property
    def tape_reading(self) -> float:
        """The number on the tape measure. It has a line for every millimetre."""
        return round(self._env.tape_reading, 3)

    @property
    def plugged_in(self) -> bool:
        """The power strip glows."""
        return self._env.plugged_in

    @contextmanager
    def imagine(self, name: str, position: np.ndarray, rotation: np.ndarray) -> Iterator[None]:
        """See one thing somewhere else for a moment, to find out what could be done with it there."""
        before, data, quat = self._imagined, mujoco.MjData(self.model), np.zeros(4)
        data.qpos[:] = self.data.qpos
        mujoco.mju_mat2Quat(quat, rotation.ravel())
        data.joint(f"{name}_joint").qpos = [*(position + (0, 0, L.TABLE_HEIGHT)), *quat]
        mujoco.mj_kinematics(self.model, data)
        self._imagined = data
        try:
            yield
        finally:
            self._imagined = before

    def look(self, *things: str, but: tuple[str | None, ...] = ()) -> None:
        """Look at these things again, or at everything except what is in a hand."""
        if self._rng is None:
            return
        for name in things or (*self.object_names, LAPTOP):
            shift, turn = self._rng.normal(0, self.off, 2), self._rng.normal(0, self.turned)
            if name not in but:
                self._mistake(name, *self._lined_up(name, np.array([*shift, 0.0]), turn))

    def in_rack(self, name: str, shift=(0.0, 0.0)) -> bool:
        """Does it stand in its slot in the rack, if it is seen this far from where it is?"""
        if name not in IN_RACK:
            return False
        x, y, floor, _ = L.HOMES[name]
        aside = self._env.middle(name)[:2] + shift - (x, y)
        return bool(np.hypot(*aside) <= NEAR_SLOT and self._env.object_pose(name)[0][2] <= floor + LIFTED)

    def _lined_up(self, name: str, shift: np.ndarray, turn: float) -> tuple[np.ndarray, float]:
        """What stands in the rack has to be in line with its slot, and the arms know exactly where the furniture is.

        The slot is only 1.5 mm wider on each side. Seen 4 mm off, the notebook would seem to be stuck in the wood, and no
        way out of there would look clear. How far along the slot it stands is still a matter of seeing.
        """
        if name == L.CHARGER and self.plugged_in:  # and it can only be in one place then
            return np.zeros(3), 0.0
        if not self.in_rack(name, shift[:2]):
            return shift, turn
        x, y, _, facing = L.HOMES[name]
        aside = self._env.middle(name)[:2] + shift[:2] - (x, y)
        askew = self._env.object_turn(name) + turn - facing
        across = np.array([np.cos(L.RACK_TURN), np.sin(L.RACK_TURN), 0.0])
        return shift - (aside @ across[:2]) * across, turn - float(np.arctan2(np.sin(askew), np.cos(askew)))

    def _mistake(self, name: str, shift: np.ndarray, turn: float) -> None:
        """See something this far from where it is. From then on the error moves along with it, as if painted on."""
        body = self._env.data.body(name)
        rotation = body.xmat.reshape(3, 3)
        c, s = np.cos(turn), np.sin(turn)
        around = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        middle = rotation @ (0, 0, OBJECTS[name].height / 2 if name in OBJECTS else 0.0)
        self._errors[name] = (rotation.T @ (shift + middle - around @ middle), rotation.T @ around @ rotation)
        self._made_from = None

    def felt(self, name: str, across: np.ndarray) -> None:
        """The fingers have closed on it, so some things are no longer in doubt.

        Its sides lie flat against the fingertips, which tells how it is turned. And it is right between them, wherever
        it seemed to be. Only how far along the fingertips it sits is still a matter of seeing.
        """
        if name in self._errors:
            rotation = self._env.data.body(name).xmat.reshape(3, 3)
            middle = np.array([0.0, 0.0, OBJECTS[name].height / 2])
            shift, turn = self._errors[name]
            seen = rotation @ (shift + turn @ middle - middle)  # how far off its middle seems to be
            self._errors[name] = (rotation.T @ (seen - (seen @ across) * across), np.eye(3))
            self._made_from = None

    def mistake(self, name: str) -> float:
        """How far off it is now, in metres. For the checks, never for the arms."""
        return float(np.linalg.norm(self.middle(name) - self._env.middle(name)))
