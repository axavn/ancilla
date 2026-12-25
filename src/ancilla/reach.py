"""Can an arm put its hand somewhere? Finds joint angles for a hand pose (inverse kinematics).

Method: start from a guess, see how far the hand is from the target, nudge the joints in the direction
that shrinks the error, and repeat. That is damped least squares. One guess can get stuck, so a fixed
set of different arm shapes is tried, and an answer only counts if no joint is near its limit and the arm touches nothing.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import mujoco
import numpy as np

from . import layout as L
from .scene import HOME

POSITION_TOLERANCE = 0.001  # 1 mm
ANGLE_TOLERANCE = np.radians(0.5)
JOINT_MARGIN = np.radians(3)  # stay this far from every joint limit
COMFORTABLE = np.radians(20)  # stop looking for a better pose once every joint has this much room


def hand_pointing(direction, turn: float = 0.0) -> np.ndarray:
    """Hand rotation with the fingers along `direction`. The fingers open and close along the x column.

    With turn=0 the fingers open sideways (level with the table); turn spins the hand about its fingers.
    """
    z = np.asarray(direction, float) / np.linalg.norm(direction)
    x = np.array([0.0, 1.0, 0.0]) if abs(z[2]) > 0.99 else np.cross((0, 0, 1), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = np.cos(turn), np.sin(turn)
    return np.column_stack([c * x + s * y, -s * x + c * y, z])


def hand_choices(approach: str) -> list[np.ndarray]:
    """Hand rotations worth trying, best first."""
    if approach == "above":  # turning by half a turn is the same grip, so half a circle is enough
        return [hand_pointing((0, 0, -1), t) for t in np.radians([0, 90, 45, 135, 22.5, 67.5, 112.5, 157.5])]
    if approach == "front":  # reach in towards the back, dipping and swinging a little if that helps
        return [
            hand_pointing((-np.cos(dip) * np.cos(swing), np.cos(dip) * np.sin(swing), -np.sin(dip)))
            for dip in np.radians([0, 15, 30])
            for swing in np.radians([0, 20, -20, 40, -40])
        ]
    raise ValueError(f"unknown approach {approach!r}")


@dataclass
class Reach:
    joints: np.ndarray
    position_error: float
    margin: float  # distance of the tightest joint from its limit, in radians


class ArmSolver:
    """Works on its own copy of the simulation state, so solving never moves the real arms."""

    def __init__(self, model: mujoco.MjModel, arm: str):
        index = L.ARMS.index(arm)
        self.model, self.data = model, mujoco.MjData(model)
        self.base, self.facing = np.array(L.ARM_BASE[arm]), (np.pi / 2, -np.pi / 2)[index]
        self.site = model.site(f"gripper{index}_right_grip_site").id
        joints = [model.joint(f"robot{index}_joint{i}") for i in range(1, 8)]
        self.qpos = np.array([j.qposadr[0] for j in joints])
        self.dofs = np.array([j.dofadr[0] for j in joints])
        self.low, self.high = np.array([j.range for j in joints]).T
        for i in range(2):  # the other arm waits in its resting pose
            for k in range(7):
                self.data.qpos[model.joint(f"robot{i}_joint{k + 1}").qposadr[0]] = HOME[k]
            self.data.qpos[model.joint(f"gripper{i}_right_finger_joint1").qposadr[0]] = 0.04
            self.data.qpos[model.joint(f"gripper{i}_right_finger_joint2").qposadr[0]] = -0.04
        owner = [model.body(model.geom_bodyid[g]).name for g in range(model.ngeom)]
        self.mine = np.array([n.startswith((f"robot{index}_", f"gripper{index}_")) for n in owner])
        # Loose objects are ignored: this asks about the layout, not about today's clutter.
        self.loose = np.array([model.body_dofnum[model.body_rootid[b]] == 6 for b in model.geom_bodyid])

    def solutions(self, position, rotation) -> Iterator[Reach]:
        """Every different arm shape found that puts the grip point at `position` (from the table centre)."""
        target = np.asarray(position, float) + (0, 0, L.TABLE_HEIGHT)
        seen: list[np.ndarray] = []
        for guess in self._guesses(position):
            found = self._descend(guess, target, rotation)
            if found is None or any(np.abs(found.joints - old).max() < 0.1 for old in seen):
                continue
            seen.append(found.joints)
            if found.margin >= JOINT_MARGIN and not self.touching():
                yield found

    def _guesses(self, position) -> list[np.ndarray]:
        """Different arm shapes to start from: shoulder aimed near the target, elbow out to either side."""
        dx, dy = np.asarray(position[:2]) - self.base
        aim = (np.arctan2(dy, dx) - self.facing + np.pi) % (2 * np.pi) - np.pi
        shapes = []
        for elbow in (0.0, 0.8, -0.8, 1.6, -1.6):
            for wrist in (0.0, np.pi / 2, -np.pi / 2):
                shape = HOME + (aim - elbow, 0, elbow, 0, 0, 0, wrist)
                shapes.append(shape)
        for side in (1, -1):  # forearm rolled over, which suits reaching level into a shelf
            shapes.insert(
                0, np.array([aim - 0.64 * side, 0.61, 0.16 * side, -2.64, 2.04 * side, 1.61, np.pi / 4])
            )
        return [np.clip(shape, self.low + JOINT_MARGIN, self.high - JOINT_MARGIN) for shape in shapes]

    def straight_line(self, start: Reach, begin, end, rotation, steps: int = 12) -> list[Reach] | None:
        """Poses that slide the hand from `begin` to `end` with no bumps and no sudden joint swings."""
        path, lift = [start], np.array([0, 0, L.TABLE_HEIGHT])
        for t in np.linspace(0, 1, steps + 1)[1:]:
            target = (1 - t) * np.asarray(begin) + t * np.asarray(end) + lift
            pose = self._descend(path[-1].joints, target, rotation)
            if pose is None or pose.margin < JOINT_MARGIN or self.touching():
                return None
            if np.abs(pose.joints - path[-1].joints).max() > np.radians(15):
                return None  # the hand moved 1 cm but the arm would have to flip over
            path.append(pose)
        return path

    def _descend(self, q, target, rotation) -> Reach | None:
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for attempt in range(80):
            self.data.qpos[self.qpos] = q
            mujoco.mj_kinematics(self.model, self.data)
            if attempt == 0 and self.data.site_xmat[self.site].reshape(3, 3)[:, 0] @ rotation[:, 0] < 0:
                rotation = rotation * (
                    -1,
                    -1,
                    1,
                )  # two fingers grip the same after half a turn; use the nearer
            mujoco.mj_comPos(self.model, self.data)
            shift = target - self.data.site_xpos[self.site]
            now = self.data.site_xmat[self.site].reshape(3, 3)
            twist = 0.5 * sum(np.cross(now[:, i], rotation[:, i]) for i in range(3))
            # The cross products vanish at exactly half a turn, so also check the angle itself.
            angle = np.arccos(np.clip((np.trace(now.T @ rotation) - 1) / 2, -1, 1))
            if np.linalg.norm(shift) < POSITION_TOLERANCE and angle < ANGLE_TOLERANCE:
                margin = float(np.minimum(q - self.low, self.high - q).min())
                return Reach(q.copy(), float(np.linalg.norm(shift)), margin)
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site)
            jac = np.vstack([jacp, jacr])[:, self.dofs]
            error = np.concatenate([shift, twist])
            pull = jac.T @ np.linalg.inv(jac @ jac.T + 1e-4 * np.eye(6))
            # Seven joints for six numbers leaves one spare motion: swinging the elbow without moving the
            # hand. Use it to drift towards the middle of each joint's range.
            spare = np.eye(7) - pull @ jac
            step = pull @ error + spare @ (0.1 * ((self.low + self.high) / 2 - q))
            step *= min(1.0, 0.3 / max(np.abs(step).max(), 1e-9))
            q = np.clip(q + step, self.low, self.high)
        return None

    def touching(self) -> list[tuple[str, str]]:
        """Everything the arm bumps into in the pose just solved, including itself."""
        mujoco.mj_collision(self.model, self.data)
        hits = []
        for c in self.data.contact[: self.data.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            if c.dist < 0 and (self.mine[a] or self.mine[b]) and not (self.loose[a] or self.loose[b]):
                hits.append((self.model.geom(a).name, self.model.geom(b).name))
        return hits


GRASP_HEIGHT = 0.05  # how far above a surface the fingers close
BACK_OFF = 0.12  # the hand arrives here first, then moves straight in


def reach_spot(solver: ArmSolver, spot: L.Spot) -> list[Reach] | None:
    """The comfiest way into a spot: poses from waiting just outside to being there, or None."""
    at = np.array(spot.position) + (0, 0, GRASP_HEIGHT)
    best, best_room = None, 0.0
    for rotation in hand_choices(spot.approach):
        # Approach from above lifts straight up. From the front the hand backs out along its fingers.
        away = np.array([0, 0, 1.0]) if spot.approach == "above" else -rotation[:, 2]
        for there in solver.solutions(at, rotation):
            # Work outwards from the spot, the tight end, then reverse it to get the way in.
            path = solver.straight_line(there, at, at + BACK_OFF * away, rotation)
            if path is None:
                continue
            room = min(pose.margin for pose in path)
            if room > best_room:
                best, best_room = path[::-1], room
            if room >= COMFORTABLE:
                return best
    return best
