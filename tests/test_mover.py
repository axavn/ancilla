"""Pick up, put down, and notice when it goes wrong. The failures here are caused on purpose."""

import numpy as np
import pytest

from ancilla import layout as L
from ancilla.mover import ON_SPOT, Mover
from ancilla.scene import TableScene

START = (0.30, -0.15, 0.0)
AWAY = (0.30, 0.40, 0.0)


def new_mover(objects=("can",), can=START) -> Mover:
    env = TableScene(objects=objects, seed=0)
    env.reset()
    if can:
        env.place("can", can)
    return Mover(env)


@pytest.fixture
def mover():
    return new_mover()


def when(condition, action):
    """An on_tick function that does something once, as soon as a condition holds."""
    done = []

    def on_tick():
        if not done and condition():
            done.append(True)
            action()

    return on_tick


def carrying(mover, height=0.2):
    return lambda: mover.holding["left"] == "can" and mover.env.object_pose("can")[0][2] > height


@pytest.mark.parametrize("spot", ["back_left", "trash_bin"])
def test_can_ends_up_where_asked(mover, spot):
    result = mover.move("left", "can", spot)
    assert result.ok, result.reason
    for _ in range(50):
        mover.arms.tick()
    position, lean = mover.env.object_pose("can")
    if spot == "trash_bin":
        assert L.is_inside(spot, position)
    else:
        assert np.linalg.norm(position - L.SPOTS[spot].position) < ON_SPOT
        assert lean < 1
    assert mover.holding["left"] is None


def test_same_start_gives_the_same_result():
    ends = []
    for _ in range(2):
        mover = new_mover(can=None)
        arm = "left" if mover.env.object_pose("can")[0][1] < 0 else "right"
        assert mover.move(arm, "can", "table_centre").ok
        ends.append(mover.env.object_pose("can")[0])
    assert np.array_equal(*ends)


def test_other_arm_steps_back_first(mover):
    assert mover.arms.go_to("right", "trash_bin").ok
    assert mover.move("left", "can", "trash_bin").ok


def test_notices_the_can_moving_before_it_is_gripped(mover):
    hand_is_low = lambda: mover.arms.hand("left")[2] < 0.2
    result = mover.move("left", "can", "back_left", when(hand_is_low, lambda: mover.env.place("can", AWAY)))
    assert not result.ok
    assert "knocked away" in result.reason


def test_notices_an_empty_grip(mover):
    closing = lambda: mover.arms.data.ctrl[mover.arms.arms["left"].finger_motors[0]] == 0
    result = mover.move("left", "can", "back_left", when(closing, lambda: mover.env.place("can", AWAY)))
    assert not result.ok
    assert "didn't catch" in result.reason
    assert mover.holding["left"] is None


def test_notices_a_can_slipping_out(mover):
    result = mover.move(
        "left", "can", "back_left", when(carrying(mover), lambda: mover.env.place("can", AWAY))
    )
    assert not result.ok
    assert "slipped out" in result.reason
    assert mover.holding["left"] is None


def test_letting_go_in_mid_air_is_noticed(mover):
    """Nothing is teleported here: the fingers really open and the can really falls."""
    fingers = mover.arms.arms["left"].finger_motors

    def let_go():
        mover.arms.data.ctrl[fingers] = (0.04, -0.04)

    result = mover.move("left", "can", "back_left", when(carrying(mover), let_go))
    assert not result.ok
    assert "slipped out" in result.reason


def test_stop_keeps_hold_and_the_move_can_be_finished_later(mover):
    result = mover.move("left", "can", "back_left", when(carrying(mover), mover.arms.stop))
    assert not result.ok
    assert "stopped" in result.reason
    assert "still holding the can" in result.reason
    for _ in range(100):
        mover.arms.tick()
    assert mover.env.object_pose("can")[0][2] > 0.15
    assert "frozen" in mover.move("left", "can", "back_left").reason
    mover.arms.resume()
    result = mover.move("left", "can", "back_left")
    assert result.ok, result.reason


def test_can_moved_after_landing_is_not_called_a_success(mover):
    let_go = lambda: mover.env.object_pose("can")[0][0] < -0.3 and not mover.holding["left"]
    beside = (-0.32, -0.14, 0.0)
    result = mover.move("left", "can", "back_left", when(let_go, lambda: mover.env.place("can", beside)))
    assert not result.ok
    assert "12.0 cm away from back_left" in result.reason


def test_fallen_can_is_refused(mover):
    x, y, _ = START
    mover.env.sim.data.set_joint_qpos("can_joint", [x, y, L.TABLE_HEIGHT + 0.033, 0.7071, 0.7071, 0, 0])
    for _ in range(25):
        mover.arms.tick()
    result = mover.move("left", "can", "back_left")
    assert not result.ok
    assert "fallen over" in result.reason


def test_taken_spot_is_refused():
    mover = new_mover(("can", "mug"))
    mover.env.place("mug", L.SPOTS["back_left"].position)
    result = mover.move("left", "can", "back_left")
    assert not result.ok
    assert result.reason == "back_left is already taken by the mug"


def test_neighbour_in_the_way_is_named():
    """The can is boxed in by a book on each side, so there is no room for the hand."""
    mover = new_mover(("can", "textbook", "mug", "bowl"))
    x, y, _ = START
    mover.env.place("textbook", (x, y + 0.057, 0.0))
    mover.env.place("mug", (x + 0.075, y - 0.01, 0.0))
    mover.env.place("bowl", (x - 0.03, y - 0.113, 0.0))
    result = mover.move("left", "can", "back_left")
    assert not result.ok
    assert "because of the" in result.reason


@pytest.mark.parametrize(
    ("arm", "thing", "spot", "words"),
    [
        ("left", "can", "back_right", "can't reach back_right"),
        ("right", "can", "back_right", "can't reach the can"),
        ("left", "can", "the_moon", "no spot called"),
        ("left", "mug", "back_left", "don't know how to pick up the mug"),
        ("left", "teapot", "back_left", "no teapot"),
        ("middle", "can", "back_left", "no middle arm"),
    ],
)
def test_impossible_requests_are_refused_without_touching_the_can(arm, thing, spot, words):
    mover = new_mover(("can", "mug"), can=(0.36, -0.36, 0.0))
    mover.env.place("mug", (0.15, 0.25, 0.0))
    result = mover.move(arm, thing, spot)
    assert not result.ok
    assert words in result.reason
    assert np.linalg.norm(mover.env.object_pose("can")[0] - (0.36, -0.36, 0.0)) < 0.002
