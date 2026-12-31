"""Can an arm put its hand somewhere? Finds joint angles for a hand pose (inverse kinematics).

Method: start from a guess, see how far the hand is from the target, nudge the joints in the direction
that shrinks the error, and repeat. That is damped least squares. One guess can get stuck, so a fixed
set of different arm shapes is tried, and an answer only counts if no joint is near its limit and the arm touches nothing.
"""

import copy
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import mujoco
import numpy as np

from . import layout as L
from .contacts import find_contacts
from .objects import OBJECTS
from .scene import FINGERS_OPEN, HOME

POSITION_TOLERANCE = 0.001  # 1 mm
ANGLE_TOLERANCE = np.radians(0.5)
CLEARANCE = 0.02  # while travelling, keep this far from everything else
GAP = 0.005  # and even close to a spot, keep this far from loose objects
THIN = 0.002  # empty fingers shut completely. Planned like that, they would seem to bump into each other
JOINT_MARGIN = np.radians(3)  # stay this far from every joint limit
OUT_OF_THE_WAY = -5.0  # metres: far below the floor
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


@dataclass(frozen=True)
class Tip:
    """Tipping something over the edge it stands on, to lay it down."""

    edge: tuple[float, float, float]  # a point on that edge, from the table centre
    axis: tuple[float, float, float]  # the direction of the edge: it turns anticlockwise about this
    slide: tuple[float, float, float] = (0.0, 0.0, 0.0)  # the edge moves this far along the table meanwhile
    right_up: bool = False  # a quarter turn, to stand something up, instead of as far down as it will go


# A hand can't lay a book all the way down, because the palm is wider than the book is tall. It lets go at the
# lowest angle it can reach, and only if that is low enough for the rest of the way to be a gentle drop.
TIP_STEP, TIP_LEAST, TIP_MOST = np.radians(3), np.radians(51), np.radians(66)
TIP_CLEARANCE = 0.002
CLEAR_OF_TABLE = 0.015

EVERY_WAY = tuple(np.radians([90, 0, 45, 135, 67.5, 22.5, 157.5, 112.5]))


def turn_about(axis: np.ndarray, angle: float) -> np.ndarray:
    """The rotation about an axis, in radians."""
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def hand_down(closing: float) -> np.ndarray:
    """A hand pointing straight down whose fingers close along this direction on the table (radians)."""
    return hand_pointing((0, 0, -1), np.pi / 2 - closing)


def hands_down(closing: tuple[float, ...] | None = None) -> list[np.ndarray]:
    """Ways to turn a hand that points straight down. Half a circle covers every different grip."""
    return [hand_down(angle) for angle in (EVERY_WAY if closing is None else closing)]


def owner_of(model: mujoco.MjModel, geom: int) -> str:
    """The name of the thing this shape is part of. A tape measure and its hook are one thing, although they can move apart."""
    body = model.geom_bodyid[geom]
    root = model.body_rootid[body]
    return model.body(root if model.body_dofnum[root] == 6 else body).name


@dataclass
class Reach:
    joints: np.ndarray
    position_error: float
    margin: float  # distance of the tightest joint from its limit, in radians


class ArmSolver:
    """Works on its own copy of the simulation state, so solving never moves the real arms."""

    def __init__(self, model: mujoco.MjModel, arm: str):
        self.model = copy.deepcopy(model)
        self.data = mujoco.MjData(self.model)
        self.base, self.facing = np.array(L.ARM_BASE[arm]), (np.pi / 2, -np.pi / 2)[L.ARMS.index(arm)]
        self.site = model.site(f"{arm}/grip").id
        joints = [model.joint(f"{arm}/joint{i}") for i in range(1, 8)]
        self.qpos = np.array([j.qposadr[0] for j in joints])
        self.dofs = np.array([j.dofadr[0] for j in joints])
        self.fingers = finger_joints(model, arm)
        self.low, self.high = np.array([j.range for j in joints]).T
        for side in L.ARMS:  # until see() says otherwise, both arms are in their resting pose
            self.data.qpos[arm_joints(model, side)] = HOME
            self.data.qpos[finger_joints(model, side)] = FINGERS_OPEN
        self._measure_stretch(f"{arm}/link2", f"{arm}/link6")
        self.owner = np.array([owner_of(model, g) for g in range(model.ngeom)])
        hand = {f"{arm}/{part}" for part in ("hand", "left_finger", "right_finger")}
        self.arm_geoms = np.array([n.startswith(f"{arm}/") for n in self.owner])
        self.hand_geoms = np.array([n in hand for n in self.owner])
        self.loose = np.array([model.body_dofnum[model.body_rootid[b]] == 6 for b in model.geom_bodyid])
        self.margins = model.geom_margin.copy()
        self.solid = model.geom_contype > 0
        self.inside: dict[str, str] = {}  # what stands in what: the fork in its cup
        self.firm = np.zeros(
            len(self.owner), bool
        )  # loose things that serve as the table for now: see stand_on()
        # While both arms are at work: tells what is in the other hand. traffic.py keeps the arms themselves apart, so
        # plans are made as if the other one were at rest with nothing in its hand.
        self.other_hand: Callable[[], str | None] | None = None
        other = next(side for side in L.ARMS if side != arm)
        self.other_arm = arm_joints(model, other), finger_joints(model, other)
        names = set(self.owner)
        self._kept = [(name, OBJECTS[name].kept_in) for name in OBJECTS if name in names]
        self._kept = [(name, cup) for name, cup in self._kept if cup in names]
        # Until see() is called, loose objects are ignored: that asks about the layout, not today's clutter.
        self.ignored = self.loose & (self.owner != "laptop")  # which is nearly always in its usual place
        self.let_go()

    def _measure_stretch(self, shoulder: str, wrist: str) -> None:
        """How long the arm can get from shoulder to wrist. Only the elbow, joint 4, changes that."""

        def where(joints):
            self.at(joints)
            return self.data.body(shoulder).xpos.copy(), self.data.body(wrist).xpos.copy()

        self.shoulder, wrist_at_rest = where(HOME)
        hand = self.data.site_xpos[self.site]  # pointing straight down in the resting pose
        self.wrist_beside = np.linalg.norm((hand - wrist_at_rest)[:2])
        self.wrist_above = wrist_at_rest[2] - hand[2]
        self.stretch = 0.0
        for elbow in np.linspace(self.low[3], self.high[3], 100):
            a, b = where([*HOME[:3], elbow, *HOME[4:]])
            self.stretch = max(self.stretch, np.linalg.norm(b - a))

    def too_far(self, position) -> bool:
        """Is this further than the arm can stretch with its hand pointing straight down?

        It only rules out the impossible, but at once, where solving would take seconds to give up.
        """
        out = np.linalg.norm(np.asarray(position[:2]) - self.shoulder[:2]) - self.wrist_beside
        up = position[2] + L.TABLE_HEIGHT + self.wrist_above - self.shoulder[2]
        return bool(np.hypot(max(out, 0.0), up) > self.stretch + 0.005)

    def see(self, data: mujoco.MjData, target: str | None = None, around_it: bool = False) -> None:
        """Update where everything else is. The hand may come right up to the target, but not hit it.

        While both arms are at work, plans are made as if the other one were at rest. `around_it` sees it where it is.
        """
        fingers = self.data.qpos[self.fingers].copy()  # planned as if open, which needs the most room
        self.data.qpos[:] = data.qpos
        self.data.qpos[self.fingers] = fingers
        self.ignored[:] = False
        self.inside = {name: cup for name, cup in self._kept if stands_in(data, name, cup)}
        if self.other_hand and not around_it:
            self.data.qpos[self.other_arm[0]], self.data.qpos[self.other_arm[1]] = HOME, FINGERS_OPEN
            theirs = self.other_hand()
            for name in (
                theirs,
                *(name for name, its_cup in self.inside.items() if theirs and its_cup == theirs),
            ):
                if name:
                    self.data.qpos[self.model.joint(f"{name}_joint").qposadr[0] + 2] = OUT_OF_THE_WAY
        # Taking one thing out of a cup, the hand comes close to the cup and to the rest of what is in it.
        cup = self.inside.get(target or "")
        with_it = [
            target or "",
            cup,
            *(name for name, its_cup in self.inside.items() if cup and its_cup == cup),
        ]
        self.target = np.isin(self.owner, [name for name in with_it if name])
        # Whatever stands in a cup goes along with it.
        taken = {target, self.holds[0] if self.holds else None}
        self.ignored |= np.isin(
            self.owner, [name for name, its_cup in self.inside.items() if its_cup in taken]
        )

    def stand_on(self, *names: str) -> None:
        """From now on, something is taken off these or put down on them. So the hand may come as close to them as to the table."""
        self.firm = np.isin(self.owner, names)

    def situation(self) -> tuple:
        """Everything that decides what this arm can reach right now. Equal means that nothing has changed."""
        qpos = self.data.qpos.copy()
        qpos[self.qpos] = qpos[self.fingers] = 0.0
        held: tuple = ()
        if self.held_qpos is not None:
            qpos[self.held_qpos : self.held_qpos + 7] = 0.0
            closed = np.asarray(self.finger_places[0], float).round(5).tobytes()
            held = (self.held_offset.round(5).tobytes(), self.held_turn.round(5).tobytes(), closed)
        return (
            qpos.round(6).tobytes(),
            self.ignored.tobytes(),
            self.target.tobytes(),
            self.firm.tobytes(),
            self.held.tobytes(),
            held,
        )

    def carry(self, name: str, data: mujoco.MjData) -> None:
        """From now on, treat an object as part of the hand, held just as it is held in `data`."""
        body, hand = self.model.body(name).id, data.site_xmat[self.site].reshape(3, 3)
        offset = hand.T @ (data.xpos[body] - data.site_xpos[self.site])
        closed = np.maximum(data.qpos[self.fingers], THIN / 2)
        self._hold(name, offset, hand.T @ data.xmat[body].reshape(3, 3), closed)

    @contextmanager
    def imagine_carrying(self, name: str, point, hand: np.ndarray, width: float) -> Iterator[None]:
        """Plan as if the hand already held an object at this point, with the fingers `width` apart.

        `point` and the rotation of the `hand` are given in the object's own frame. Afterwards the hand holds what it
        really holds again.
        """
        really = self.holds
        self._hold(name, -hand.T @ np.asarray(point), hand.T, width / 2)
        try:
            yield
        finally:
            self.let_go()
            if really:
                self._hold(*really)

    def _hold(self, name: str, offset: np.ndarray, turn: np.ndarray, closed) -> None:
        self.holds = (name, offset, turn, closed)
        self.held = self.owner == name
        self.held_qpos = self.model.jnt_qposadr[self.model.body(name).jntadr[0]]
        self.held_offset, self.held_turn = offset, turn
        self.finger_places = (closed, FINGERS_OPEN)  # it arrives with them closed, then opens them
        self.mine = self.arm_geoms | self.held
        self._notice_near_misses()

    def is_near(self, name: str, position, distance: float) -> bool:
        """Is any solid part of an object within `distance` of an upright line through `position`?"""
        for g in np.flatnonzero(self.owner == name):
            if not self.solid[g]:
                continue
            # Slide the line's height through the part, so tall and short things are treated alike.
            z = self.data.geom_xpos[g][2]
            point = np.array([position[0], position[1], z])
            local = self.data.geom_xmat[g].reshape(3, 3).T @ (point - self.data.geom_xpos[g])
            outside = np.maximum(np.abs(local) - self.model.geom_aabb[g][3:], 0)
            if np.linalg.norm(outside) < distance:
                return True
        return False

    def let_go(self) -> None:
        self.holds: tuple | None = None
        self.held, self.held_qpos = np.zeros(len(self.owner), bool), None
        self.target = np.zeros(len(self.owner), bool)
        self.mine = self.arm_geoms.copy()
        self._notice_near_misses()

    def _notice_near_misses(self) -> None:
        self.model.geom_margin[:] = np.where(self.mine, CLEARANCE, self.margins)
        self._watch(self.mine)

    def _watch(self, movers: np.ndarray) -> None:
        """Only look for bumps that involve these shapes. The rest of a full desk touching itself takes far longer.

        MuJoCo compares two shapes if the `contype` of one matches the `conaffinity` of the other.
        """
        model = self.model
        model.geom_contype[:] = self.solid & movers
        model.geom_conaffinity[:] = self.solid
        model.body_contype[:] = model.body_conaffinity[:] = 0
        np.bitwise_or.at(model.body_contype, model.geom_bodyid, model.geom_contype)
        np.bitwise_or.at(model.body_conaffinity, model.geom_bodyid, model.geom_conaffinity)

    def _move_held_object(self) -> None:
        hand, quat = self.data.site_xmat[self.site].reshape(3, 3), np.zeros(4)
        mujoco.mju_mat2Quat(quat, (hand @ self.held_turn).ravel())
        place = self.data.site_xpos[self.site] + hand @ self.held_offset
        self.data.qpos[self.held_qpos : self.held_qpos + 7] = [*place, *quat]
        mujoco.mj_kinematics(self.model, self.data)

    def at(self, joints) -> tuple[np.ndarray, np.ndarray]:
        """Hand position (from the table centre) and rotation for some joint angles."""
        self.data.qpos[self.qpos] = joints
        mujoco.mj_kinematics(self.model, self.data)
        rotation = self.data.site_xmat[self.site].reshape(3, 3).copy()
        return self.data.site_xpos[self.site] - (0, 0, L.TABLE_HEIGHT), rotation

    def room(self, joints) -> float:
        """How far the tightest joint is from its limit."""
        return float(np.minimum(joints - self.low, self.high - joints).min())

    def solutions(self, position, rotation, exact: bool = False) -> Iterator[Reach]:
        """Every different arm shape found that puts the grip point at `position` (from the table centre).

        Two fingers grip the same after half a turn, so the hand may come either way round unless it is `exact`.
        """
        target = np.asarray(position, float) + (0, 0, L.TABLE_HEIGHT)
        seen: list[np.ndarray] = []
        for guess in self._guesses(position, exact):
            found = self._descend(guess, target, rotation, exact)
            if found is None or any(np.abs(found.joints - old).max() < 0.1 for old in seen):
                continue
            seen.append(found.joints)
            if found.margin >= JOINT_MARGIN and not self.touching():
                yield found

    def _guesses(self, position, every_turn: bool) -> list[np.ndarray]:
        """Different arm shapes to start from: shoulder aimed near the target, elbow out to either side."""
        dx, dy = np.asarray(position[:2]) - self.base
        aim = (np.arctan2(dy, dx) - self.facing + np.pi) % (2 * np.pi) - np.pi
        shapes = []
        for elbow in (0.0, 0.8, -0.8, 1.6, -1.6):
            for wrist in (0.0, np.pi / 2, -np.pi / 2, -np.pi)[: 4 if every_turn else 3]:
                shape = HOME + (aim - elbow, 0, elbow, 0, 0, 0, wrist)
                shapes.append(shape)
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

    def tip(self, start: Reach, tip: Tip) -> list[Reach]:
        """Poses that tip an object over one of its bottom edges.

        Laying it down goes as far as the hand can. Standing it up is all or nothing: without a way to do the
        whole quarter turn, only the starting pose comes back.
        """
        at, rotation = self.at(start.joints)
        path, corner = [start], np.array(tip.edge)
        most, clearance = (np.pi / 2, 0.0) if tip.right_up else (TIP_MOST, TIP_CLEARANCE)
        for angle in np.arange(TIP_STEP, most + 1e-6, TIP_STEP):
            # Lying flat it would twist in the fingers if it were dragged, so that waits until it is well up.
            part = max(angle / most - 1 / 3, 0) * 1.5
            drawn = part * np.array(tip.slide)
            if tip.right_up and any(
                tip.slide
            ):  # clear of the table meanwhile, or it lags behind and ends up leaning
                drawn[2] += CLEAR_OF_TABLE * min(1.0, 6 * part, 6 * (1 - part))
            turn = np.zeros(9)
            quat = [np.cos(angle / 2), *(np.sin(angle / 2) * np.array(tip.axis))]
            mujoco.mju_quat2Mat(turn, np.array(quat))
            turn = turn.reshape(3, 3)
            target = corner + drawn + turn @ (at - corner) + (0, 0, L.TABLE_HEIGHT)
            pose = self._descend(path[-1].joints, target, turn @ rotation, exact=True)
            if pose is None or pose.margin < JOINT_MARGIN or self.touching(clearance):
                break
            if np.abs(pose.joints - path[-1].joints).max() > np.radians(20):
                break
            path.append(pose)
        return (
            path
            if not tip.right_up or angle > most - TIP_STEP / 2 and len(path) > round(most / TIP_STEP)
            else path[:1]
        )

    def guesses(self, position) -> list[np.ndarray]:
        """Arm shapes to start solving from."""
        return self._guesses(position, every_turn=True)

    def solve(self, start: np.ndarray, position, rotation: np.ndarray, exact: bool = False) -> Reach | None:
        """One arm shape that puts the hand exactly there, found from this starting shape. Bumps aren't checked."""
        return self._descend(start, np.asarray(position) + (0, 0, L.TABLE_HEIGHT), rotation, exact)

    @contextmanager
    def empty_handed(self):
        """Plan for a moment as if what the hand holds had been let go of, and were out of the way."""
        ignored, held_qpos = self.ignored.copy(), self.held_qpos
        self.ignored |= self.held
        self.held_qpos = None
        try:
            yield
        finally:
            self.ignored[:], self.held_qpos = ignored, held_qpos

    def bumps_if_at(self, name: str, position, rotation: np.ndarray) -> list[str]:
        """What an object would bump into if it rested here. Touching the table doesn't count."""
        body, quat = self.model.body(name), np.zeros(4)
        mujoco.mju_mat2Quat(quat, rotation.ravel())
        start = self.model.jnt_qposadr[body.jntadr[0]]
        before = self.data.qpos[start : start + 7].copy()
        self.data.qpos[start : start + 7] = [*(np.asarray(position) + (0, 0, L.TABLE_HEIGHT)), *quat]
        mujoco.mj_kinematics(self.model, self.data)
        self._watch(self.owner == name)
        find_contacts(self.model, self.data)
        self._watch(self.mine)
        found = set()
        for c in self.data.contact[: self.data.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            if (self.owner[a] == name) == (self.owner[b] == name) or self.ignored[a] or self.ignored[b]:
                continue
            other = b if self.owner[a] == name else a
            if self.owner[other] != "table" and not self.arm_geoms[other] and c.dist < GAP:
                found.add(str(self.owner[other]))
        self.data.qpos[start : start + 7] = before
        return self.without_contents(found)

    def without_contents(self, names) -> list[str]:
        """Sorted, and without what stands in a cup that is itself among them."""
        return sorted(name for name in names if self.inside.get(name) not in names)

    def _descend(self, q, target, rotation, exact: bool = False) -> Reach | None:
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for attempt in range(50):  # the ones that work out take 9 on average, and 49 at most
            self.data.qpos[self.qpos] = q
            mujoco.mj_kinematics(self.model, self.data)
            across = self.data.site_xmat[self.site].reshape(3, 3)[:, 0]
            if attempt == 0 and not exact and across @ rotation[:, 0] < 0:
                # Two fingers grip the same after half a turn, so use whichever way round is nearer.
                rotation = rotation * np.array([-1, -1, 1])
            mujoco.mj_comPos(self.model, self.data)
            shift = target - self.data.site_xpos[self.site]
            now = self.data.site_xmat[self.site].reshape(3, 3)
            # Half the sum of the cross products of the axes. np.cross does the same, but far slower.
            turn = rotation @ now.T
            twist = 0.5 * np.array(
                [turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]]
            )
            # The cross products vanish at exactly half a turn, so also check the angle itself.
            angle = np.arccos(np.clip((turn[0, 0] + turn[1, 1] + turn[2, 2] - 1) / 2, -1, 1))
            if np.linalg.norm(shift) < POSITION_TOLERANCE and angle < ANGLE_TOLERANCE:
                return Reach(q.copy(), float(np.linalg.norm(shift)), self.room(q))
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

    def touching(self, clearance: float = 0.0) -> list[tuple[str, str]]:
        """Everything the arm bumps into in the pose just solved, including itself.

        With a clearance (at most CLEARANCE), also anything else that is closer than that.
        """
        if self.held_qpos is None:
            return self._hits(clearance)
        hits = []
        for place in self.finger_places:  # ends with them open, which is how everything else expects them
            self.data.qpos[self.fingers] = place
            mujoco.mj_kinematics(self.model, self.data)
            self._move_held_object()
            hits += self._hits(clearance)
        return hits

    def _hits(self, clearance: float) -> list[tuple[str, str]]:
        find_contacts(self.model, self.data)
        hits = []
        for c in self.data.contact[: self.data.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            if self.ignored[a] or self.ignored[b] or not (self.mine[a] or self.mine[b]):
                continue
            if (self.held[a] and self.hand_geoms[b]) or (self.held[b] and self.hand_geoms[a]):
                continue  # the fingers are meant to touch what they hold
            if self.mine[a] and self.mine[b]:
                room = 0.0
            else:
                other = b if self.mine[a] else a
                if self.target[other] or self.firm[other]:
                    room = clearance  # right up to it at the end, but not brushing past it on the way
                else:
                    room = max(clearance, GAP) if self.loose[other] else clearance
            if c.dist < room:
                hits.append((str(self.owner[a]), str(self.owner[b])))
        return hits


def stands_in(data: mujoco.MjData, name: str, cup: str) -> bool:
    """Is this thing's lower end inside that cup?"""
    foot = data.body(cup).xmat.reshape(3, 3).T @ (data.body(name).xpos - data.body(cup).xpos)
    return bool(np.hypot(foot[0], foot[1]) < OBJECTS[cup].core and 0 <= foot[2] < OBJECTS[cup].height)


def arm_joints(model: mujoco.MjModel, arm: str) -> np.ndarray:
    return np.array([model.joint(f"{arm}/joint{k}").qposadr[0] for k in range(1, 8)])


def finger_joints(model: mujoco.MjModel, arm: str) -> np.ndarray:
    return np.array([model.joint(f"{arm}/finger_joint{k}").qposadr[0] for k in (1, 2)])


GRASP_HEIGHT = 0.05  # how far above a surface the fingers close
BACK_OFF = 0.12  # the hand arrives this far above first, then moves straight down


def reach_spot(
    solver: ArmSolver,
    position,
    height: float = GRASP_HEIGHT,
    closing: tuple[float, ...] | None = None,
    accept: Callable[[list[Reach]], bool] = lambda path: True,
    exact: bool = False,
) -> list[Reach] | None:
    """The comfiest way straight down to `height` above a place: poses from waiting above to being there.

    `closing` lists the directions the fingers may close along. None means any. `accept` can turn a way
    down, however comfy, for reasons of its own. `exact` means that half a turn makes a difference.
    """
    at = np.array(position) + (0, 0, height)
    if solver.too_far(at) or solver.too_far(at + (0, 0, BACK_OFF)):
        return None
    best, best_room = None, 0.0
    for rotation in hands_down(closing):
        for there in solver.solutions(at, rotation, exact):
            # Work upwards from the spot, the tight end, then reverse it to get the way in.
            path = solver.straight_line(there, at, at + (0, 0, BACK_OFF), rotation)
            if path is None:
                continue
            room = min(pose.margin for pose in path)
            if room > best_room and accept(path[::-1]):
                best, best_room = path[::-1], room
                if room >= COMFORTABLE:
                    return best
    return best
    return best
