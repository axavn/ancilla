"""The charger, plugged into the power strip and pulled out again."""

from ancilla import layout as L
from ancilla.desk import FakeDesk
from ancilla.eyes import OFF, TURNED, Eyes
from ancilla.scene import TableScene
from ancilla.simdesk import SimDesk

THINGS = (L.CHARGER, "can", "gum")


def new_desk() -> SimDesk:
    env = TableScene(THINGS, seed=0)
    env.place("can", (0.30, -0.30, 0.0))
    env.place("gum", (0.30, 0.0, 0.0))
    return SimDesk(env, eyes=Eyes(env, OFF, TURNED, seed=5))


def pins_inside(env: TableScene) -> float:
    return L.PINS - (env.object_pose(L.CHARGER)[0][0] - L.STRIP_FACE - L.PLUG)


def where(desk) -> str:
    return next(thing.where for thing in desk.look() if thing.name == L.CHARGER)


def test_plugged_in_and_pulled_out():
    desk = new_desk()
    env = desk.mover.env
    assert "not plugged in" in where(desk) and not env.plugged_in
    assert desk.put(L.CHARGER, L.POWER).ok
    assert pins_inside(env) > 0.012 and env.plugged_in and "Plugged" in where(desk)
    before = env.data.time
    assert desk.put(L.CHARGER, L.POWER).ok and env.data.time == before  # nothing to do
    assert desk.put(L.CHARGER, "right_side").ok
    assert pins_inside(env) < 0 and not env.plugged_in


def test_stop_on_the_way_into_the_socket():
    desk = new_desk()
    mover, env, done = desk.mover, desk.mover.env, []

    def stop_halfway():
        if not done and pins_inside(env) > 0.004:
            done.append(True)
            mover.arms.stop()

    desk.on_tick = stop_halfway
    assert "stopped" in desk.put(L.CHARGER, L.POWER).reason
    mover.arms.resume()
    result = desk.put(L.CHARGER, "right_side")  # straight up would break the pins
    assert result.ok, result.reason
    assert desk.put(L.CHARGER, L.POWER).ok


def test_only_the_charger_has_a_plug():
    for desk in (new_desk(), FakeDesk(THINGS)):
        assert "no plug" in desk.put("can", L.POWER).reason
    fake = FakeDesk(THINGS)
    assert fake.put(L.CHARGER, L.POWER).ok and "Plugged" in where(fake)
