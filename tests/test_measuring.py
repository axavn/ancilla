"""Measuring with the tape measure. The answer has to come off the tape."""

import pytest

from ancilla.desk import FakeDesk
from ancilla.eyes import OFF, TURNED, Eyes
from ancilla.grips import solid_size
from ancilla.measuring import LENGTHWAYS, SIDEWAYS, TOOL
from ancilla.objects import TAPE
from ancilla.scene import TableScene
from ancilla.simdesk import SimDesk


def new_desk(thing: str) -> SimDesk:
    env = TableScene((thing, TOOL), seed=0)
    env.place(thing, (0.28, 0.0, 0.0))
    env.place(TOOL, (0.30, -0.36, 0.0), 0.6)
    return SimDesk(env, eyes=Eyes(env, OFF, TURNED, seed=2))


def test_the_calculator_both_ways():
    desk = new_desk("calculator")
    for direction, axis in ((SIDEWAYS, 1), (LENGTHWAYS, 0)):
        result = desk.mover.measure("calculator", direction)
        assert result.ok, result.reason
        assert abs(result.error - solid_size("calculator")[axis]) < 0.003
        assert f"{result.error * 100:.1f} cm" in result.reason
        assert desk.mover.env.tape_reading < 0.003  # pulled in again


def test_a_tape_that_is_wrong_gives_a_wrong_answer(monkeypatch):
    """The reading is what counts: nothing puts the real size in its place."""
    desk = new_desk("eraser")
    real = type(desk.mover.eyes).tape_reading.fget
    monkeypatch.setattr(type(desk.mover.eyes), "tape_reading", property(lambda eyes: real(eyes) + 0.05))
    result = desk.mover.measure("eraser", SIDEWAYS)
    assert result.ok and abs(result.error - 0.05 - solid_size("eraser")[1]) < 0.003


def test_stop_while_the_tape_is_out():
    desk = new_desk("eraser")
    arms, env, done = desk.mover.arms, desk.mover.env, []

    def stop_when_out():
        if not done and env.data.joint(TAPE).qpos[0] > 0.08:
            done.append(True)
            arms.stop()

    desk.on_tick = stop_when_out
    assert "stopped" in desk.measure("eraser", SIDEWAYS).reason
    before = env.data.joint(TAPE).qpos[0]
    for _ in range(25):
        arms.tick()
    assert abs(env.data.joint(TAPE).qpos[0] - before) < 0.005  # both hands still hold on
    arms.resume()
    result = desk.put(TOOL, "right_side")
    assert result.ok, result.reason
    assert desk.mover.holding == {"left": None, "right": None}


@pytest.mark.parametrize(
    ("thing", "why"), [("can", "straight ends"), (TOOL, "there is no"), ("mug", "there is no")]
)
def test_refused_without_touching_anything(thing, why):
    desk = new_desk("can")
    result = desk.measure(thing, SIDEWAYS)
    assert not result.ok and why in result.reason
    assert desk.mover.arms.reached_for == 0


def test_the_agents_other_desk():
    desk = FakeDesk(("can", TOOL))
    assert "cm" in desk.measure("can", SIDEWAYS).reason
    assert not desk.measure("mug", SIDEWAYS).ok
