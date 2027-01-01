"""Drives the simulated motors: follows planned paths, holds still between them, and stops on demand.

Every 2 ms, for each joint, the control law asks "how should this joint be accelerating?":

    wanted acceleration = the plan's acceleration
                        + STIFFNESS * (planned angle - real angle)
                        + DAMPING   * (planned speed - real speed)

and turns that into a motor torque using the arm's own physics (its inertia, plus gravity). Robotics books
call this computed torque control. With DAMPING = 2 * sqrt(STIFFNESS) errors die away without wobbling.
"""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

from . import layout as L
from .contacts import carefully
from .eyes import Eyes
from .paths import Legs, NoPath, Planner
from .reach import ArmSolver, arm_joints
from .scene import FINGERS_OPEN, FINGERS_SHUT, TableScene
from .traffic import LEAST, LOOK_AGAIN, Traffic

STIFFNESS = 400.0
DAMPING = 2 * np.sqrt(STIFFNESS)
TOP_SPEED = 1.0  # radians per second for the fastest joint; the real Panda allows a bit over 2
TOP_ACCELERATION = 4.0
STEPS_PER_TICK = 10  # physics steps between pictures: 10 x 2 ms = 50 pictures a second

ARRIVED = 0.01  # the target for step 2: within 1 cm
SETTLED = 0.002  # stop waiting early once this close
SETTLE_TIME = 0.6
BLOCKED_ERROR = 0.08  # radians behind the plan that means something is in the way
BLOCKED_TIME = 0.10

LONGEST_WAIT = 120.0  # seconds for the other arm to get out of the way, longer than any job takes
GRIP_TIME = 1.0  # the most time to allow for the fingers to finish moving


@dataclass(frozen=True)
class Result:
    """What happened to a command. `reason` is written so the agent can act on it."""

    ok: bool
    reason: str
    error: float = float("nan")  # metres between the hand (or the object being moved) and where it should be
    seconds: float = 0.0


class _Leg:
    """One leg with smooth timing: speed rises from zero and returns to zero."""

    def __init__(self, poses: np.ndarray, gaps: np.ndarray | None = None):
        """`gaps` says how long each pose takes compared with the others. Normally that is how far the joints turn."""
        gaps = _gaps(poses) if gaps is None else gaps
        along = np.concatenate([[0], np.cumsum(gaps)]) / gaps.sum()
        self.curve = CubicSpline(along, poses, bc_type="natural") if len(poses) > 2 else None
        self.poses = poses
        slopes = self.curve(np.linspace(0, 1, 50), 1) if self.curve else (poses[1] - poses[0])[None]
        steepest = np.abs(slopes).max()
        # 1.875 and 5.77 are the peak speed and acceleration of the ease curve below.
        self.duration = max(1.875 * steepest / TOP_SPEED, np.sqrt(5.77 * steepest / TOP_ACCELERATION), 0.05)

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Planned angles, speeds and accelerations, t seconds in."""
        u = min(t / self.duration, 1.0)
        s = u**3 * (10 - 15 * u + 6 * u**2)
        ds = 30 * u**2 * (1 - u) ** 2 / self.duration
        dds = 60 * u * (1 - u) * (1 - 2 * u) / self.duration**2
        if self.curve is None:
            slope, bend = self.poses[1] - self.poses[0], 0.0
            place = self.poses[0] + slope * s
        else:
            place, slope, bend = self.curve(s), self.curve(s, 1), self.curve(s, 2)
        return place, slope * ds, bend * ds**2 + slope * dds


def _gaps(poses: np.ndarray) -> np.ndarray:
    return np.maximum(np.abs(np.diff(poses, axis=0)).max(axis=1), 1e-6)


class _Arm:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, name: str):
        self.name = name
        self.solver = ArmSolver(model, name)
        self.planner = Planner(self.solver, name)
        self.qpos = arm_joints(model, name)
        self.dofs = np.array([model.joint(f"{name}/joint{k}").dofadr[0] for k in range(1, 8)])
        self.motors = np.array([model.actuator(f"{name}/motor{k}").id for k in range(1, 8)])
        self.limits = model.actuator_ctrlrange[self.motors, 1]
        self.finger_motor = model.actuator(f"{name}/fingers").id
        self.finger_dofs = [model.joint(f"{name}/finger_joint{k}").dofadr[0] for k in (1, 2)]
        self.finger_bodies = [f"{name}/left_finger", f"{name}/right_finger"]
        data.ctrl[self.finger_motor] = FINGERS_OPEN
        self.load: int | None = None  # the body it is holding up, if any
        self.pushing = np.zeros(3)  # the force it has to push something along with, in newtons
        self.legs: list[_Leg] = []
        self.leg_started = 0.0
        self.behind_since: float | None = None
        self.trouble: str | None = None
        self.hold = data.qpos[self.qpos].copy()


class Arms:
    """Both arms. Call tick() over and over to make time pass; go_to() does that for you."""

    def __init__(self, env: TableScene, eyes: Eyes | None = None):
        self.env, (self.model, self.data) = env, env.mj
        carefully(mujoco.mj_forward, self.model, self.data)
        self.eyes = eyes or Eyes(env)  # plans are made from what these see, not from where things really are
        self.reached_for = 0  # how many times a hand has set off for an object
        self.arms = {name: _Arm(self.model, self.data, name) for name in L.ARMS}
        self._stop = threading.Event()
        self._stops = self._stops_handled = 0  # counted, so a quick resume can't revive a stopped move
        self._stops_before: int | None = None  # when the command that is being carried out began
        self._mass = np.zeros((self.model.nv, self.model.nv))
        self.traffic: Traffic | None = None  # keeps the arms apart while both are at work (together.py)
        self.turns: dict[
            int, Callable[[], None]
        ] = {}  # and these threads wait for the clock instead of moving it

    # --- stopping -------------------------------------------------------------------------------

    def stop(self) -> None:
        """Freeze both arms now. Safe to call from any thread, and never waits for anything.

        The fingers keep doing what they were doing: letting go would drop whatever they hold.
        """
        self._stop.set()
        self._stops += 1

    def resume(self) -> None:
        """Allow movement again. The interrupted plans are gone, so nothing moves until told to."""
        self._stop.clear()

    @property
    def stopped(self) -> bool:
        """Frozen now, or stopped at some point during this command. Resuming doesn't bring that one back to life."""
        return self._stop.is_set() or self._stops_before not in (None, self._stops)

    @contextmanager
    def command(self) -> Iterator[None]:
        """Everything done in here is one command, which a stop at any moment ends, even between two movements."""
        if self._stops_before is not None:  # part of a bigger command
            yield
            return
        self._stops_before = self._stops
        self._obey_stop()  # finish off an older stop now, or the first tick would cancel this new command
        try:
            yield
        finally:
            self._stops_before = None

    def _obey_stop(self) -> None:
        stops = self._stops  # read once: another thread may add to it at any moment
        if stops != self._stops_handled:
            self._stops_handled = stops
            self.freeze()

    def freeze(self) -> None:
        """Forget the plans of both arms and hold still, wherever they are."""
        for arm in self.arms.values():
            self._freeze_arm(arm)

    def _freeze_arm(self, arm: _Arm) -> None:
        if arm.legs:
            arm.legs = []
            arm.hold = self.data.qpos[arm.qpos].copy()

    # --- moving ---------------------------------------------------------------------------------

    def go_to(self, arm: str, spot: str, on_tick: Callable[[], None] | None = None) -> Result:
        """Bring one hand to the grasping height above a named spot, and wait until it gets there."""
        if spot not in L.SPOTS:
            return Result(False, f"there is no spot called {spot}")
        position = np.array(L.SPOTS[spot].position)
        return self.follow(arm, spot, lambda planner, q: planner.to_place(q, position, spot), on_tick)

    def go_home(self, arm: str, on_tick: Callable[[], None] | None = None) -> Result:
        return self.follow(arm, "its resting pose", lambda planner, q: planner.home(q), on_tick)

    def follow(
        self,
        name: str,
        goal: str,
        plan: Callable[[Planner, np.ndarray], Legs],
        on_tick: Callable[[], None] | None = None,
        target: str | None = None,
        watch: Callable[[], str | None] | None = None,
    ) -> Result:
        """Make a plan, follow it and wait until it is done.

        `target` is the object being reached for. `watch` is asked after every tick whether something has
        gone wrong; if it answers with a reason, the arm stops there.
        """
        if name not in self.arms:
            return Result(False, f"there is no {name} arm")
        arm, began, stops = self.arms[name], self.data.time, self._stops
        if self.stopped:
            return Result(False, "stopped: the arms are frozen until someone resumes them")
        self._obey_stop()  # finish off an older stop now, or the first tick would cancel this new move
        try:
            legs = self._way(name, plan, target, stops)
        except NoPath as problem:
            return Result(False, str(problem))
        if isinstance(legs, str):
            return Result(False, f"{legs} {goal}")
        self.reached_for += bool(target and legs)
        target = arm.solver.at(legs[-1][-1] if legs else arm.hold)[0]
        if self._stops != stops:
            return Result(False, f"stopped before setting off for {goal}")
        self.start(name, legs)

        settle_until = None
        while True:
            self.tick()
            if on_tick:
                on_tick()
            error, seconds = float(np.linalg.norm(self.hand(name) - target)), self.data.time - began
            if self._stops != stops:
                return Result(False, f"stopped on the way to {goal}", error, seconds)
            if arm.trouble:
                return Result(False, f"{arm.trouble} on the way to {goal}", error, seconds)
            if watch and (problem := watch()):
                self._freeze_arm(arm)
                return Result(False, f"{problem} on the way to {goal}", error, seconds)
            if arm.legs:
                continue
            settle_until = settle_until or self.data.time + SETTLE_TIME
            still = np.abs(self.data.qvel[arm.dofs]).max() < 0.01
            if (error < SETTLED and still) or self.data.time >= settle_until:
                ok = error <= ARRIVED
                reason = f"at {goal}" if ok else f"ended {error * 100:.1f} cm away from {goal}"
                return Result(ok, reason, error, seconds)

    def _way(
        self, name: str, plan: Callable[[Planner, np.ndarray], Legs], target: str | None, stops: int
    ) -> Legs | str:
        """A plan that may be carried out now, or why there won't be one.

        With both arms at work it may have to wait until the other one is out of the way. If that one stands still, there is
        no point in waiting: then it looks for a way around it.
        """
        arm, traffic, gives_up = self.arms[name], self.traffic, self.data.time + LONGEST_WAIT
        wanted, around_it = None, False
        try:
            while True:
                arm.solver.see(self.eyes.data, target, around_it)
                try:
                    legs = plan(arm.planner, self.data.qpos[arm.qpos].copy())
                    if traffic is None or traffic.may_go(name, legs, around_it):
                        return legs
                except NoPath:
                    if not around_it:
                        raise
                if around_it:
                    traffic.no_way_round.add(name)
                else:
                    wanted = traffic.outlines[name].sweep(legs)
                if name not in traffic.waiting:
                    traffic.waiting.append(name)
                while True:
                    for _ in range(LOOK_AGAIN):
                        self.tick()
                        if self._stops != stops:
                            return "stopped before setting off for"
                    around_it = False
                    if traffic.clear(name, [wanted], LEAST):
                        break  # and then plan again: things may have moved
                    if around_it := traffic.standing(name) and name not in traffic.no_way_round:
                        break
                    if traffic.jammed(name) or self.data.time > gives_up:
                        return "the arms are in each other's way on the way to"
        finally:
            if traffic is not None:
                traffic.no_way_round.discard(name)
                if name in traffic.waiting:
                    traffic.waiting.remove(name)

    def grip(
        self,
        name: str,
        shut: bool,
        on_tick: Callable[[], None] | None = None,
        apart: float = FINGERS_OPEN,
    ) -> Result:
        """Close or open the fingers and wait until they stop moving.

        `apart` is how far each of them opens. Normally that is as far as they can.
        """
        arm, began, stops = self.arms[name], self.data.time, self._stops
        if self.stopped:
            return Result(False, "stopped: the arms are frozen until someone resumes them")
        if not shut:
            arm.load = None
        self.data.ctrl[arm.finger_motor] = FINGERS_SHUT if shut else apart
        still_for = 0
        while still_for < 3 and self.data.time - began < GRIP_TIME:
            self.tick()
            if on_tick:
                on_tick()
            if self._stops != stops:
                return Result(False, f"stopped while {'closing' if shut else 'opening'} the fingers")
            still_for = still_for + 1 if np.abs(self.data.qvel[arm.finger_dofs]).max() < 0.005 else 0
        return Result(True, "fingers shut" if shut else "fingers open", seconds=self.data.time - began)

    def hold_up(self, name: str, thing: str) -> None:
        """Allow for an object's weight from now until the fingers open. Without this the hand sags."""
        self.arms[name].load = self.model.body(thing).id

    def lean_on(self, name: str, thing: str | None, direction=(0.0, 0.0, 0.0)) -> None:
        """Push along this direction hard enough to slide an object over the table, or stop doing so with None.

        Without this, the wrist gives way near the arm's own base. It allows for a little less than the real
        friction, so that the arm never shoves anything by itself.
        """
        weight = 0.0 if thing is None else -self.model.opt.gravity[2] * self.model.body(thing).mass[0]
        self.arms[name].pushing = 0.9 * weight * np.asarray(direction, float)

    def press(self, name: str, newtons: float) -> None:
        """Push straight down this hard from now on. 0 stops that."""
        self.arms[name].pushing = np.array([0.0, 0.0, -newtons])

    def pinching(self, name: str) -> set[str]:
        """Names of the loose objects that both fingers are touching right now."""
        one, other = self._fingers_on(name)
        return one & other

    def fingering(self, name: str) -> set[str]:
        """Names of the loose objects that at least one finger is touching right now."""
        one, other = self._fingers_on(name)
        return one | other

    def _fingers_on(self, name: str) -> list[set[str]]:
        arm, touched = self.arms[name], [set(), set()]
        for contact in self.data.contact[: self.data.ncon]:
            pair = int(contact.geom1), int(contact.geom2)
            for geom, other in (pair, pair[::-1]):
                for finger, body in enumerate(arm.finger_bodies):
                    if arm.solver.owner[geom] == body and arm.solver.loose[other]:
                        touched[finger].add(str(arm.solver.owner[other]))
        return touched

    def start(self, name: str, legs: Legs) -> None:
        """Begin following some legs without waiting for them to finish."""
        arm = self.arms[name]
        arm.legs = [_Leg(leg) for leg in legs]
        arm.leg_started, arm.behind_since, arm.trouble = self.data.time, None, None

    def start_together(self, paths: dict[str, np.ndarray]) -> None:
        """Begin one leg with several arms that pass each of their poses at the same moment.

        Left to themselves they would only begin and end together. Carrying one thing between them, their hands were 4 cm
        too far apart halfway, and dropped it.
        """
        gaps = np.max([_gaps(path) for path in paths.values()], axis=0)
        legs = {name: _Leg(path, gaps) for name, path in paths.items()}
        for name, leg in legs.items():
            self.start(name, [])
            leg.duration = max(leg.duration, *(other.duration for other in legs.values()))
            self.arms[name].legs = [leg]

    def hand(self, name: str) -> np.ndarray:
        """Where a hand really is, measured from the table centre."""
        return self.data.site_xpos[self.arms[name].solver.site] - (0, 0, L.TABLE_HEIGHT)

    def hand_velocity(self, name: str) -> np.ndarray:
        arm, jac = self.arms[name], np.zeros((3, self.model.nv))
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, jac, None, arm.solver.site)
        return jac @ self.data.qvel

    def tick(self) -> None:
        """Let 20 ms pass."""
        if wait := self.turns.get(threading.get_ident()):
            return wait()
        for _ in range(STEPS_PER_TICK):
            self._obey_stop()  # checked before every single physics step
            carefully(mujoco.mj_step1, self.model, self.data)
            mujoco.mj_fullM(self.model, self._mass, self.data.qM)
            for arm in self.arms.values():
                self._drive(arm)
            mujoco.mj_step2(self.model, self.data)
        mujoco.mj_kinematics(self.model, self.data)
        self.env.react()

    def _drive(self, arm: _Arm) -> None:
        angles, speeds = self.data.qpos[arm.qpos], self.data.qvel[arm.dofs]
        plan, plan_speed, plan_acceleration = self._plan_now(arm)
        self._check_blocked(arm, np.abs(plan - angles).max())
        wanted = plan_acceleration + STIFFNESS * (plan - angles) + DAMPING * (plan_speed - speeds)
        inertia = self._mass[np.ix_(arm.dofs, arm.dofs)]
        carry = self.data.qfrc_bias[arm.dofs] - self.data.qfrc_passive[arm.dofs]  # gravity, spin, joint drag
        if arm.load is not None:
            carry = carry + self._weight_of(arm)
        if arm.pushing.any():
            jac = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jac, None, arm.solver.site)
            carry = carry + jac[:, arm.dofs].T @ arm.pushing
        self.data.ctrl[arm.motors] = np.clip(inertia @ wanted + carry, -arm.limits, arm.limits)

    def _weight_of(self, arm: _Arm) -> np.ndarray:
        """The torque each joint needs to hold up what is in the hand."""
        jac = np.zeros((3, self.model.nv))
        hand = self.model.site_bodyid[arm.solver.site]
        mujoco.mj_jac(self.model, self.data, jac, None, self.data.xipos[arm.load], hand)
        return jac[:, arm.dofs].T @ (-self.model.opt.gravity * self.model.body_mass[arm.load])

    def _plan_now(self, arm: _Arm):
        while arm.legs:
            leg, elapsed = arm.legs[0], self.data.time - arm.leg_started
            if elapsed < leg.duration:
                return leg.at(elapsed)
            arm.hold = leg.poses[-1].copy()
            arm.legs.pop(0)
            arm.leg_started += leg.duration
        return arm.hold, np.zeros(7), np.zeros(7)

    def _check_blocked(self, arm: _Arm, behind: float) -> None:
        if not arm.legs or behind < BLOCKED_ERROR:
            arm.behind_since = None
            return
        arm.behind_since = self.data.time if arm.behind_since is None else arm.behind_since
        if self.data.time - arm.behind_since >= BLOCKED_TIME:
            touching = self.bumps(arm.name)
            arm.trouble = (
                f"the {arm.name} arm was blocked by {', '.join(touching)}"
                if touching
                else f"the {arm.name} arm fell behind its plan without touching anything"
            )
            arm.legs = []
            arm.hold = self.data.qpos[arm.qpos].copy()

    def landed_on(self, name: str, thing: str) -> bool:
        """Has the hand come down on top of this, instead of going down beside it?"""
        owner = self.arms[name].solver.owner
        hand = self.arms[name].solver.hand_geoms
        for contact in self.data.contact[: self.data.ncon]:
            a, b = int(contact.geom1), int(contact.geom2)
            touching = hand[a] and owner[b] == thing or hand[b] and owner[a] == thing
            if (
                touching and contact.dist < 0 and abs(contact.frame[2]) > 0.5
            ):  # pushes up or down, not sideways
                return True
        return False

    def came_down_on(self, name: str, thing: str) -> bool:
        """Does something push up against what the hand holds? The hand feels that.

        The table doesn't count. Its height is known exactly, so a push that comes before that is from something else.
        Neither do the pens in a cup that is held: they came along with it.
        """
        owner = self.arms[name].solver.owner
        hand = self.arms[name].solver.hand_geoms
        for contact in self.data.contact[: self.data.ncon]:
            a, b = int(contact.geom1), int(contact.geom2)
            if (
                (owner[a] == thing) != (owner[b] == thing)
                and contact.dist < 0
                and abs(contact.frame[2]) > 0.5
            ):
                other = b if owner[a] == thing else a
                along = self.arms[name].solver.inside.get(str(owner[other])) == thing
                if not hand[other] and owner[other] != "table" and not along:
                    return True
        return False

    def bumps(self, name: str) -> list[str]:
        """Names of the things an arm is touching right now, other than itself."""
        mine, found = self.arms[name].solver.arm_geoms, set()
        for contact in self.data.contact[: self.data.ncon]:
            a, b = int(contact.geom1), int(contact.geom2)
            if mine[a] != mine[b] and contact.dist < 0:
                other = b if mine[a] else a
                found.add(str(self.arms[name].solver.owner[other]))
        return sorted(found)

    def presses_on(self, part: str, thing: str) -> bool:
        """Does this part of something that is held touch that thing? The hand that holds it feels that."""
        for contact in self.data.contact[: self.data.ncon]:
            pair = {self.model.body(self.model.geom_bodyid[g]).name for g in (contact.geom1, contact.geom2)}
            if pair == {part, thing} and contact.dist < 0:
                return True
        return False
