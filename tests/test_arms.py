"""Moving for real: the motors bring the hand to the spot, and Stop stops it."""

import threading
from itertools import pairwise

import numpy as np
import pytest

from ancilla import layout as L
from ancilla.arms import ARRIVED, Arms
from ancilla.reach import hand_down
from ancilla.scene import TableScene


def new_arms(objects=()) -> tuple[TableScene, Arms]:
    env = TableScene(objects=objects, seed=0)
    env.reset()
    return env, Arms(env)


@pytest.fixture
def arms():
    return new_arms()[1]


def stop_after(arms: Arms, seconds: float, then=lambda: None):
    """An on_tick function that presses Stop once, `seconds` from now."""
    end, pressed = arms.data.time + seconds, []

    def on_tick():
        if arms.data.time >= end and not pressed:
            pressed.append(True)
            arms.stop()
            then()

    return on_tick


def test_arms_hold_still(arms):
    before = {arm: arms.hand(arm).copy() for arm in arms.arms}
    for _ in range(100):
        arms.tick()
    for arm, place in before.items():
        assert np.linalg.norm(arms.hand(arm) - place) < 0.001


@pytest.mark.parametrize(("arm", "spots"), [("left", ("table_left", "back_left")), ("right", ("trash_bin",))])
def test_hand_arrives_without_bumping(arms, arm, spots):
    """table_left then back_left is the trip that stalled when MuJoCo's air drag was on."""
    bumps = set()
    for spot in spots:
        result = arms.go_to(arm, spot, lambda: bumps.update(arms.bumps(arm)))
        assert result.ok, result.reason
        assert result.error < ARRIVED
    assert not bumps


def test_hand_stays_high_while_crossing(arms):
    """Anywhere but right over the start or the end, the hand must clear the tallest object (17 cm)."""
    arms.go_to("left", "table_centre")
    start, heights = arms.hand("left").copy(), []

    def watch():
        hand = arms.hand("left")
        end = np.array(L.SPOTS["back_left_corner"].position)
        if min(np.linalg.norm((hand - start)[:2]), np.linalg.norm((hand - end)[:2])) > 0.02:
            heights.append(hand[2])

    assert arms.go_to("left", "back_left_corner", watch).ok
    assert min(heights) > 0.25


def test_air_drag_is_off(arms):
    assert arms.model.opt.density == 0


def test_stop_freezes_until_resumed(arms):
    result = arms.go_to("left", "dish_tub", stop_after(arms, 1.5))
    assert not result.ok
    assert "stopped" in result.reason
    where = arms.hand("left").copy()
    for _ in range(50):
        arms.tick()
        assert np.linalg.norm(arms.hand("left") - where) < 0.03
    refused = arms.go_to("left", "table_left")
    assert not refused.ok
    assert "frozen" in refused.reason
    arms.resume()
    assert arms.go_to("left", "dish_tub").ok


def test_quick_resume_does_not_revive_a_stopped_move(arms):
    result = arms.go_to("left", "dish_tub", stop_after(arms, 1.5, then=arms.resume))
    assert not result.ok
    assert "stopped" in result.reason
    for _ in range(50):
        arms.tick()
    assert np.linalg.norm(arms.hand_velocity("left")) < 0.001


def test_new_move_right_after_resuming_is_not_lost(arms):
    assert not arms.go_to("left", "dish_tub", stop_after(arms, 1.0)).ok
    arms.resume()
    result = arms.go_to("left", "table_left")
    assert result.ok, result.reason


def test_stop_while_still_planning(arms):
    planner = arms.arms["left"].planner
    plan = planner.to_place

    def stopped_in_the_middle(*args):
        legs = plan(*args)
        arms.stop()
        arms.resume()
        return legs

    planner.to_place = stopped_in_the_middle
    before = arms.hand("left").copy()
    result = arms.go_to("left", "dish_tub")
    assert not result.ok
    assert np.linalg.norm(arms.hand("left") - before) < 0.001


def test_stop_from_another_thread(arms):
    timer = threading.Timer(0.05, arms.stop)
    timer.start()
    results = []
    for spot in ("back_left", "back_left_corner", "table_centre", "dish_tub", "table_left"):
        results.append(arms.go_to("left", spot))
        if not results[-1].ok:
            break
    timer.join()
    assert "stopped" in results[-1].reason


def test_object_on_the_spot_is_seen_before_setting_off():
    env, arms = new_arms(("textbook",))
    env.place("textbook", L.SPOTS["table_left"].position)
    result = arms.go_to("left", "table_left")
    assert not result.ok
    assert result.reason == "the left arm can't get to table_left because of the textbook"


def test_blocked_arm_says_what_is_in_the_way():
    """The book appears after the path was planned, so the hand really does run into it."""
    env, arms = new_arms(("textbook",))
    env.place("textbook", L.SPOTS["back_right"].position)
    dof = env.model.body("textbook").dofadr[0]
    env.model.dof_damping[dof : dof + 6] = 1e6  # hold it fast, so that it can't just be pushed over
    appeared = []

    def on_tick():
        if not appeared:
            appeared.append(True)
            env.place("textbook", L.SPOTS["table_left"].position)

    result = arms.go_to("left", "table_left", on_tick)
    assert not result.ok
    assert "blocked by" in result.reason
    assert "textbook" in result.reason


@pytest.mark.parametrize(
    ("arm", "spot", "words"),
    [
        ("left", "right_side", "can't reach"),
        ("left", "the_moon", "no spot called"),
        ("middle", "trash_bin", "no middle arm"),
    ],
)
def test_impossible_requests_are_refused(arms, arm, spot, words):
    result = arms.go_to(arm, spot)
    assert not result.ok
    assert words in result.reason


def test_the_way_across_goes_round_what_is_in_between():
    """A bottle stands between two places low above the table. The straight way hits it, and A* finds one round it."""
    env = TableScene(objects=("water_bottle",), seed=0)
    env.reset()
    env.place("water_bottle", (0.28, -0.20, 0.0))
    arm = Arms(env).arms["left"]
    solver, planner = arm.solver, arm.planner
    solver.see(env.mj[1])
    begin, end = (next(solver.solutions((0.28, y, 0.12), hand_down(np.pi / 2))).joints for y in (-0.42, 0.02))
    assert not planner._hop_is_clear(begin, end)
    legs = planner._around(begin, end)
    assert legs and len(legs) > 1
    assert np.allclose(legs[0][0], begin) and np.allclose(legs[-1][-1], end)
    for leg in legs:
        for a, b in pairwise(leg):
            assert planner._hop_is_clear(a, b)
