"""Seeing things slightly wrong, and getting it right in the end."""

import numpy as np
import pytest

from ancilla import layout as L
from ancilla.arms import Result
from ancilla.eyes import OFF, TURNED, Eyes
from ancilla.mover import Mover
from ancilla.scene import TableScene, messy_desk

START = (0.30, -0.15, 0.0)


@pytest.fixture
def env():
    env = TableScene(("can", "textbook"), seed=0)
    env.place("can", START)
    env.place("textbook", (0.30, 0.25, 0.0), 0.4)
    return env


class WrongAtFirst(Eyes):
    """Sees the can far from where it is in the first few looks at everything, and exactly right after that."""

    def __init__(self, env, shift, looks=1):
        super().__init__(env)
        self.shift, self.wrong_looks, self.looked = np.array(shift), looks, 0

    def look(self, *things, but=()):
        if not things and hasattr(self, "looked"):
            self.looked += 1
            self._mistake("can", self.shift if self.looked <= self.wrong_looks else np.zeros(3), 0.0)


def test_eyes_without_errors_see_the_scene_itself(env):
    assert Eyes(env).data is env.data


def test_errors_are_as_large_as_asked_for(env):
    eyes, off, turned = Eyes(env, 0.004, 2.0, seed=1), [], []
    for _ in range(500):
        eyes.look()
        off.append(eyes.middle("textbook") - env.middle("textbook"))
        turned.append(np.degrees(eyes.object_turn("textbook") - env.object_turn("textbook")))
    off = np.array(off)
    assert np.allclose(off[:, :2].std(axis=0), 0.004, atol=0.0005) and np.abs(off[:, 2]).max() < 1e-9
    assert np.std(turned) == pytest.approx(2.0, abs=0.2)
    assert np.abs(off.mean(axis=0)).max() < 0.0007


def test_the_same_desk_gives_the_same_errors_again():
    seen = [Eyes(TableScene(("can",), seed=4), 0.004, 2.0).middle("can") for _ in range(2)]
    assert np.array_equal(*seen)


def test_an_error_stays_until_the_next_look_and_moves_along(env):
    eyes = Eyes(env, 0.004, 2.0, seed=2)
    before = eyes.mistake("can")
    env.place("can", (0.20, 0.10, 0.2), 1.0)
    assert eyes.mistake("can") == pytest.approx(before)
    eyes.look(but=("can", None))
    assert eyes.mistake("can") == pytest.approx(before)
    eyes.look("can")
    assert eyes.mistake("can") != pytest.approx(before)


def test_touch_tells_where_something_is_between_the_fingers_and_how_it_is_turned(env):
    eyes, across = Eyes(env, 0.004, 2.0, seed=3), np.array([0.6, 0.8, 0.0])
    along = np.array([-0.8, 0.6, 0.0])
    before = (eyes.middle("textbook") - env.middle("textbook")) @ along
    eyes.felt("textbook", across)
    off = eyes.middle("textbook") - env.middle("textbook")
    assert abs(off @ across) < 1e-9 and off @ along == pytest.approx(before)
    assert np.allclose(eyes.rotation("textbook"), env.rotation("textbook"))


def test_the_arms_plan_with_what_they_see(env):
    mover = Mover(env, WrongAtFirst(env, (0.0, 0.06, 0.0)))
    result = mover.put("can", "back_left")
    assert not result.ok  # it reached beside the can


@pytest.mark.parametrize("shift", [(0.0, 0.10, 0.0), (0.05, 0.0, 0.0)])
def test_a_new_look_makes_up_for_a_wrong_one(env, shift):
    eyes = WrongAtFirst(env, shift)
    result = Mover(env, eyes, tries=3).put("can", "back_left")
    assert result.ok, result.reason
    assert L.off_by("back_left", env.middle("can"), 0.04) < 0.01
    assert eyes.looked == 2


def test_it_gives_up_after_the_last_try(env):
    eyes = WrongAtFirst(env, (0.0, 0.10, 0.0), looks=99)
    assert not Mover(env, eyes, tries=3).put("can", "back_left").ok
    assert eyes.looked == 3


def test_what_is_refused_before_starting_is_not_tried_again(env):
    env.place("textbook", L.SPOTS["table_centre"].position)
    eyes = WrongAtFirst(env, (0.0, 0.0, 0.0))
    assert "because of the textbook" in Mover(env, eyes, tries=3).put("can", "table_centre").reason
    assert eyes.looked == 1


def test_a_stop_is_not_tried_again(env):
    mover = Mover(env, Eyes(env), tries=3)

    def stop_once():
        if mover.arms.reached_for and not mover.arms.stopped:
            mover.arms.stop()
            mover.arms.resume()

    result = mover.put("can", "back_left", stop_once)
    assert "stopped" in result.reason and mover.arms.reached_for == 1


def test_a_grip_that_leads_nowhere_is_let_go_of_and_taken_again(monkeypatch):
    """Gripped a little off its middle, a thing sometimes can't be carried on. It is still standing on the table then."""
    env = TableScene(("mug",), seed=0)
    env.place("mug", START)
    mover, held = Mover(env, Eyes(env, 0.004, 2.0, seed=35), tries=3), []
    really = mover._carry_over

    def first_time_no_way(arm, thing, *rest):
        held.append(mover.holding[arm])
        return Result(False, "no way on") if len(held) == 1 else really(arm, thing, *rest)

    monkeypatch.setattr(mover, "_carry_over", first_time_no_way)
    result = mover.put("mug", "left_side")
    assert result.ok, result.reason
    assert held == ["mug", "mug"]
    assert not any(mover.holding.values())


@pytest.mark.parametrize("shift", [(0.006, 0.006, 0.0), (-0.007, 0.0, 0.0), (0.0, 0.008, 0.0)])
def test_a_finger_on_the_rim_does_not_knock_the_mug_over(shift):
    """The mug is 7.2 cm wide and the fingers open 8, so a small mistake puts one down on its rim."""
    env = TableScene(("mug", "can"), seed=0)
    env.place("mug", START)
    env.place("can", (0.30, 0.35, 0.0))
    leaned = []
    mover = Mover(env, WrongAtFirstForMug(env, shift), tries=3)
    result = mover.put("mug", "back_left", lambda: leaned.append(env.object_pose("mug")[1]))
    assert result.ok, result.reason
    assert max(leaned) < 25


class WrongAtFirstForMug(WrongAtFirst):
    def _mistake(self, name, shift, turn):
        super()._mistake("mug", shift, turn)


def test_after_landing_on_something_the_hand_gets_out_of_its_way():
    env = TableScene(("mug",), seed=0)
    env.place("mug", START)
    eyes = WrongAtFirst(env, (0.0, 0.0, 0.0))
    eyes._mistake("mug", np.array([0.010, 0.010, 0.0]), 0.0)
    eyes.look = lambda *things, but=(): None  # and it goes on seeing it there
    mover = Mover(env, eyes)
    result = mover.put("mug", "back_left")
    assert "came down on top of the mug" in result.reason
    assert env.object_pose("mug")[1] < 2 and mover.arms.hand("left")[2] > 0.2


@pytest.mark.parametrize("thing", ["ipad", "notebook"])
def test_what_stands_in_the_rack_is_seen_in_line_with_its_slot(thing):
    """Seen a few millimetres to the side it would seem to be stuck in the wood, and could never be taken out."""
    env = TableScene(("ipad", "notebook"), seed=0)
    eyes, along = Eyes(env, 0.004, 2.0, seed=5), []
    across = np.array([np.cos(L.RACK_TURN), np.sin(L.RACK_TURN)])
    for _ in range(200):
        eyes.look()
        off = (eyes.middle(thing) - L.HOMES[thing][:3])[:2]
        assert abs(off @ across) < 1e-6
        askew = eyes.object_turn(thing) - L.HOMES[thing][3]
        assert abs(np.arctan2(np.sin(askew), np.cos(askew))) < 1e-6
        along.append(off @ (-across[1], across[0]))
    assert np.std(along) == pytest.approx(0.004, abs=0.0008)  # that is still a matter of seeing
    env.place(thing, (0.3, 0.1, 0.0))
    spread = []
    for _ in range(200):
        eyes.look()
        spread.append((eyes.middle(thing) - env.middle(thing))[:2] @ across)
    assert np.std(spread) == pytest.approx(
        0.004, abs=0.0008
    )  # out of the rack it is as uncertain as anything


@pytest.mark.parametrize("thing, spot", [("ipad", "table_centre"), ("notebook", "table_left")])
def test_they_come_out_of_the_rack_although_they_are_seen_slightly_wrong(thing, spot):
    env = TableScene(tuple(L.HOMES), seed=1)
    result = Mover(env, Eyes(env, 0.004, 2.0, seed=1), 3).put(thing, spot)
    assert result.ok, result.reason


def test_a_plate_that_hangs_steeper_than_expected_is_still_held():
    """The arm once thought it had slipped, looked again, and gave up on a plate that seemed to have fallen over."""
    names = [name for name in messy_desk(np.random.default_rng(1433)) if name != "plate"]
    env = TableScene((*names, "plate"), seed=1433, as_in_life=True)
    result = Mover(env, Eyes(env, OFF, TURNED, seed=1433), tries=3).put("plate", "back_right")
    assert result.ok, result.reason
