"""Cutlery and pens, handed over in mid-air."""

import numpy as np
import pytest

from ancilla import layout as L
from ancilla.eyes import OFF, TURNED, Eyes
from ancilla.mover import Mover
from ancilla.objects import OBJECTS
from ancilla.scene import TableScene

CUTLERY = ("utensil_cup", "fork", "spoon", "knife")
PENS = ("pencil_cup", "pencil", "blue_pen", "red_pen")


def new_mover(things: tuple[str, ...]) -> Mover:
    env = TableScene(things, seed=1)
    return Mover(env, Eyes(env, OFF, TURNED, seed=1))


@pytest.mark.parametrize(
    ("things", "thing", "spot"), [(CUTLERY, "knife", "table_right"), (PENS, "red_pen", "table_left")]
)
def test_it_never_touches_the_table_on_the_way(things, thing, spot):
    mover, both, lowest = new_mover(things), [], []
    env = mover.env

    def watch():
        holding = [arm for arm in L.ARMS if thing in mover.arms.pinching(arm)]
        both.append(len(holding) == 2)
        if both.count(True) and not lowest or lowest and len(lowest) < 60:
            lowest.append(env.middle(thing)[2])

    result = mover.put(thing, spot, watch)
    assert result.ok, result.reason
    assert any(both) and min(lowest) > 0.2  # for a moment both hands had it, high up
    assert L.off_by(spot, env.middle(thing), lying=True) < 0.03
    if not OBJECTS[thing].lies.either_edge:
        assert (env.rotation(thing) @ OBJECTS[thing].lies.up)[2] > 0.95  # the right side up


def test_stop_while_both_hands_have_it():
    mover, done = new_mover(CUTLERY), []

    def stop():
        if not done and all("knife" in mover.arms.pinching(arm) for arm in L.ARMS):
            done.append(True)
            mover.arms.stop()

    assert "stopped" in mover.put("knife", "table_right", stop).reason
    before = mover.env.middle("knife").copy()
    for _ in range(25):
        mover.arms.tick()
    assert np.linalg.norm(mover.env.middle("knife") - before) < 0.005
    mover.arms.resume()
    result = mover.put("knife", "table_right")
    assert result.ok, result.reason


def test_if_the_other_hand_misses_it_is_set_down_instead(monkeypatch):
    mover = new_mover(CUTLERY)
    pinching = type(mover.arms).pinching
    monkeypatch.setattr(
        type(mover.arms),
        "pinching",
        lambda arms, arm: set() if arm == mover.passing._reaching else pinching(arms, arm),
    )
    result = mover.put("fork", "table_right")
    assert result.ok, result.reason
