"""Checks that run in seconds:  uv run pytest"""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from ancilla import layout as L
from ancilla.arms import Arms
from ancilla.flat import SQUARE
from ancilla.mover import Mover
from ancilla.objects import FIRST_FIVE, OBJECTS, STICKS_OUT, is_book
from ancilla.reach import ANGLE_TOLERANCE, POSITION_TOLERANCE, ArmSolver, hand_pointing, reach_spot
from ancilla.scene import (
    FILM_DESK,
    HOME,
    LOOSE,
    RUBBISH,
    TableScene,
    film_desk,
    left_lying,
    lived_in_desk,
    messy_desk,
    random_start,
    room_to_start,
)

GRIPPER_OPENING = 0.08


@pytest.fixture(scope="module")
def env():
    scene = TableScene(FIRST_FIVE, seed=0)
    scene.reset()
    return scene


@pytest.fixture(scope="module")
def solvers(env):
    model, _ = env.mj
    return {arm: ArmSolver(model, arm) for arm in L.ARMS}


def test_every_object_is_somewhere():
    assert set(LOOSE) | set(L.HOMES) == set(OBJECTS) and not set(LOOSE) & set(L.HOMES)
    desk = lived_in_desk(np.random.default_rng(0))
    assert set(L.HOMES) < set(desk) and len(desk) == len(L.HOMES) + 7


# Together these five hold every object there is, a few loose ones at a time.
@pytest.mark.parametrize("loose", [FIRST_FIVE, *(LOOSE[i::4] for i in range(4))], ids=lambda names: names[0])
def test_objects_stand_still(loose):
    """Left alone for 2 seconds, nothing tips, slides, sinks or jumps."""
    env = TableScene((*loose, *L.HOMES), seed=0)
    for _ in range(2):
        env.reset()
        arms = Arms(env)  # they hold themselves up while time passes
        before = {name: env.object_pose(name)[0].copy() for name in env.object_names}
        turned = {name: env.rotation(name).copy() for name in env.object_names}
        for _ in range(100):
            arms.tick()
        for name in env.object_names:
            position, lean = env.object_pose(name)
            if is_book(name) and name not in L.HOMES:
                lean = OBJECTS[name].lies.misses(env.rotation(name))[0]
            if OBJECTS[name].flat:  # cutlery and pens lean in their cups, and there they stay
                lean = np.degrees(np.arccos(min(env.rotation(name)[:, 2] @ turned[name][:, 2], 1)))
            assert lean < 1, f"{name} leans {lean:.1f} degrees"
            assert np.linalg.norm(position - before[name]) < 0.004, f"{name} moved"


@pytest.mark.parametrize("name", OBJECTS)
def test_every_object_says_how_it_should_sit(name):
    """Its two directions are at right angles, and the pose they describe passes its own check, but only that one."""
    for rest in filter(None, (OBJECTS[name].stands, OBJECTS[name].lies)):
        assert rest.misses(rest.rotation()) == pytest.approx((0, 0), abs=1e-6)
        if rest.away:
            assert np.dot(rest.up, rest.away) == 0
            for turn in rest.headings:
                assert rest.misses(rest.rotation(turn))[1] < rest.within
            for turn in (-60, 60):  # further off than any object allows
                assert rest.misses(rest.rotation(np.radians(turn)))[1] > rest.within


def test_things_with_a_home_face_the_right_way_there():
    env = TableScene(seed=0)
    for name in L.HOMES:
        kind = OBJECTS[name]
        rest = kind.stands
        if name in ("ipad", "notebook"):  # as the rack faces
            rest = replace(rest, angled=np.degrees(L.RACK_TURN))
        lean, turned = rest.misses(env.rotation(name))
        leans = np.degrees(L.LEANS_IN_CUP) if kind.kept_in else 0  # against the rim of its cup
        assert abs(lean - leans) < 1 and turned < 1, name


def test_too_far_only_rules_out_the_impossible(solvers):
    solver, down = solvers["left"], hand_pointing((0, 0, -1))
    x, y = L.ARM_BASE["left"]
    solver.ignored[:] = True
    for height in (0.05, 0.25, 0.40):
        answers = []
        for distance in np.arange(0.66, 0.90, 0.02):
            place = (x, y + distance, height)
            answers.append(solver.too_far(place))
            if answers[-1]:
                assert next(solver.solutions(place, down), None) is None
        assert True in answers
        assert False in answers


def test_placing_an_object_updates_its_pose_at_once(env):
    env.reset()
    env.place("textbook", (0.3, -0.2, 0.0), 0.7)
    assert np.allclose(env.object_pose("textbook")[0], (0.3, -0.2, 0.0))
    assert np.isclose(env.object_turn("textbook"), 0.7)


@pytest.mark.parametrize("name", OBJECTS)
def test_sizes_are_what_they_say(name):
    """The size written down for each object is used to place things, so it has to match the real shape."""
    env = TableScene((name,), seed=0)
    model, data = env.mj
    env.place(name, (0, 0, 0))
    body, corners = model.body(name).id, []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == body and model.geom_contype[g]:
            unit = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:  # round, so its box has no real corners
                angles = np.linspace(0, 2 * np.pi, 32)
                unit = np.array([(np.cos(a), np.sin(a), z) for a in angles for z in (-1, 1)])
            box = model.geom_aabb[g]
            local = (box[:3] + unit * box[3:]) @ data.geom_xmat[g].reshape(3, 3).T
            corners.append(data.geom_xpos[g] + local - (0, 0, L.TABLE_HEIGHT))
    corners, kind = np.concatenate(corners), OBJECTS[name]
    assert np.hypot(*corners[:, :2].T).max() < kind.radius + 0.002
    assert abs(corners[:, 2].min()) < 0.001
    tall = (
        kind.height - STICKS_OUT if name in ("utensil_cup", "pencil_cup") else kind.height
    )  # what is in it sticks out
    assert abs(corners[:, 2].max() - tall) < 0.008
    assert 0.004 < model.body_mass[body] < 1.0


def test_hollow_things_are_hollow(env):
    """A small ball dropped into each container must end up inside it, not sitting on an invisible lid."""
    model, _ = env.mj
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)  # collision shapes only
    for name, height in {
        "mug": 0.095,
        "bowl": 0.06,
        "dish_tub": L.TUB_SIZE[2],
        "trash_bin": L.BIN_HEIGHT,
    }.items():
        body = model.body(name).id
        data.qpos[:] = env.mj[1].qpos
        mujoco.mj_forward(model, data)
        above = data.xpos[body] + (0, 0, height + 0.02)
        hit = np.array([-1], dtype=np.int32)
        distance = mujoco.mj_ray(model, data, above, np.array([0, 0, -1.0]), group, 1, -1, hit)
        assert model.geom_bodyid[hit[0]] == body
        assert distance > height, f"{name} is closed at the top"


def test_random_starts_do_not_overlap_and_repeat():
    for seed in range(50):
        desk = lived_in_desk(np.random.default_rng(seed))
        placed = random_start(desk, np.random.default_rng(seed))
        assert placed == random_start(desk, np.random.default_rng(seed))
        assert set(placed) == set(desk) - set(L.HOMES)
        names = list(placed)
        for name, (x, y, _) in placed.items():
            assert all(place.distance(x, y) > room_to_start(name) for place in L.TAKEN)
            assert x - room_to_start(name) > L.CONTAINERS_FRONT, f"{name} starts against the tub or bin"
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                gap = np.hypot(placed[a][0] - placed[b][0], placed[a][1] - placed[b][1])
                assert gap > room_to_start(a) + room_to_start(b)


def test_the_desk_of_the_film_stays_as_it_was_set_out():
    env = film_desk()
    arms = Arms(env)
    before = {name: env.middle(name).copy() for name in env.object_names}
    for _ in range(50):
        arms.tick()
    for name in FILM_DESK:
        assert np.linalg.norm(env.middle(name) - before[name]) < 0.004, name
    mover = Mover(env)
    assert mover.stacking.below("calculus") == ("physics", "linear_algebra")


def test_a_messy_desk_is_lived_in_but_nothing_touches():
    assert set(L.USUALLY) == set(LOOSE)  # nothing was added without saying where people leave it
    near = []
    for seed in range(6):
        desk = messy_desk(np.random.default_rng(seed))
        placed = left_lying(desk, np.random.default_rng(seed))
        assert set(placed) == set(desk) - set(L.HOMES) and len(placed) >= 9
        assert sum(name in RUBBISH for name in desk) == 2 and 1 <= sum(is_book(name) for name in placed) <= 2
        near += [
            np.hypot(x - L.USUALLY[name][0], y - L.USUALLY[name][1]) < 0.15
            for name, (x, y, _) in placed.items()
        ]
        env = TableScene(seed=seed)
        loose = [name for name in env.object_names if name not in L.HOMES]
        touching = [
            {env.model.body(env.model.geom_bodyid[g]).name for g in contact.geom} & set(loose)
            for contact in env.data.contact
        ]
        assert max(map(len, touching), default=0) < 2, "two loose things touch"
    assert np.mean(near) > 0.6


def test_fingers_open_sideways(env, solvers):
    """Guards against turning the hand the wrong way round, which once made a good layout look impossible."""
    solver = solvers["left"]
    next(solver.solutions((0.30, -0.10, 0.20), hand_pointing((0, 0, -1))))
    fingers = [solver.data.body(f"left/{side}_finger").xpos for side in ("left", "right")]
    apart = np.abs(fingers[0] - fingers[1])
    assert np.isclose(apart[1], GRIPPER_OPENING, atol=0.002) and apart[0] < 0.002 and apart[2] < 0.002


def test_home_pose_is_clear(solvers):
    for solver in solvers.values():
        solver.data.qpos[solver.qpos] = HOME
        mujoco.mj_forward(solver.model, solver.data)
        assert not solver.touching()


@pytest.mark.parametrize(("spot", "arm"), [(s.name, a) for s in L.SPOTS.values() for a in s.arms])
def test_needed_spots_are_reachable(solvers, spot, arm):
    solver = solvers[arm]
    found = reach_spot(solver, L.SPOTS[spot].position)
    assert found, f"{arm} arm cannot reach {spot}"
    # Check the answer with a fresh calculation rather than trusting the solver's own numbers.
    solver.data.qpos[solver.qpos] = found[-1].joints
    mujoco.mj_forward(solver.model, solver.data)
    hand = solver.data.site_xpos[solver.site] - (0, 0, L.TABLE_HEIGHT)
    target = np.array(L.SPOTS[spot].position) + (0, 0, 0.05)
    assert np.linalg.norm(hand - target) <= POSITION_TOLERANCE + 1e-6
    fingers = solver.data.site_xmat[solver.site].reshape(3, 3)[:, 2]
    assert np.arccos(np.clip(-fingers[2], -1, 1)) <= ANGLE_TOLERANCE + 1e-6
    assert not solver.touching()


def test_loose_books_start_flat_and_straight_enough_to_be_pushed():
    seen = 0
    for seed in range(8):
        env = TableScene(seed=seed)
        env.reset()
        for name in filter(is_book, set(env.object_names) - set(L.HOMES)):
            lean, turned = OBJECTS[name].lies.misses(env.rotation(name))
            assert lean < 1 and turned < SQUARE - 3
            seen += 1
    assert seen > 5
