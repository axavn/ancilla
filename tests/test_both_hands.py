"""The laptop, carried by both arms together."""

import numpy as np
import pytest

from ancilla import layout as L
from ancilla.arms import _Leg
from ancilla.both_hands import PLACED, SIDE, place_on
from ancilla.desk import LAPTOP_SPOTS
from ancilla.mover import Mover
from ancilla.scene import TableScene


def new_mover(objects=()) -> Mover:
    env = TableScene(objects=objects, seed=0)
    env.reset()
    return Mover(env)


def off(mover, spot) -> float:
    here, wanted = mover.both.place(), place_on(spot)
    return float(np.hypot(here.x - wanted.x, here.y - wanted.y))


def test_the_agent_is_told_the_right_spots():
    assert {spot for spot in (*L.SPOTS, L.USUAL_PLACE) if place_on(spot)} == set(LAPTOP_SPOTS)


@pytest.mark.parametrize("spot", ["table_centre", "table_right"])
def test_the_laptop_is_carried_level_and_can_be_put_back(spot):
    """With everything that has a home in its place."""
    mover, tilt, highest = new_mover(tuple(L.HOMES)), [0.0], [0.0]
    before = {name: mover.env.object_pose(name)[0].copy() for name in mover.env.object_names}

    def look():
        tilt[0] = max(tilt[0], mover.env.object_pose("laptop")[1])
        highest[0] = max(highest[0], mover.both.place().z)

    for goal in (spot, L.USUAL_PLACE):
        result = mover.put("laptop", goal, look)
        assert result.ok, result.reason
        assert mover.both.spot() == goal and off(mover, goal) < PLACED / 2
    assert highest[0] > 0.09 and tilt[0] < 3
    assert not any(arm.pushing.any() for arm in mover.arms.arms.values())
    for name, old in before.items():
        assert np.linalg.norm(mover.env.object_pose(name)[0] - old) < 0.005, name


def test_stop_keeps_hold_of_the_laptop_and_it_can_go_on_afterwards():
    mover, done = new_mover(("can",)), []
    mover.env.place("can", (0.30, -0.40, 0.0))

    def look():
        if not done and mover.both.place().z > 0.08:
            done.append(True)
            mover.arms.stop()

    result = mover.put("laptop", "table_centre", look)
    assert not result.ok and "still holding the laptop" in result.reason
    height = mover.both.place().z
    for _ in range(250):
        mover.arms.tick()
    assert abs(mover.both.place().z - height) < 0.01  # five seconds later
    mover.arms.resume()
    assert "still holding the laptop" in mover.put("can", "trash_bin").reason
    result = mover.put("laptop", "table_centre")
    assert result.ok, result.reason


def test_what_is_in_the_way_is_named_before_anything_moves():
    mover = new_mover(("mug",))
    mover.env.place("mug", (0.30, 0.0, 0.0))
    result = mover.put("laptop", "table_centre")
    assert not result.ok and "because of the mug" in result.reason
    assert off(mover, L.USUAL_PLACE) < 0.002
    assert not mover.put("laptop", "dish_tub").ok
    assert "both arms" in mover.move("left", "laptop", "table_right").reason


def test_both_arms_pass_their_poses_at_the_same_moment():
    """They bend by different amounts between the same poses. On clocks of their own they pulled the laptop apart."""
    mover = new_mover()
    slow, quick = np.zeros((4, 7)), np.zeros((4, 7))
    slow[:, 0], quick[:, 0] = (0, 0.05, 0.1, 0.4), (0, 0.2, 0.25, 0.3)
    mover.arms.start_together({"left": slow, "right": quick})
    legs = [mover.arms.arms[arm].legs[0] for arm in SIDE]
    assert legs[0].duration == legs[1].duration
    assert np.allclose(legs[0].curve.x, legs[1].curve.x)
    assert not np.allclose(_Leg(slow).curve.x, _Leg(quick).curve.x)


@pytest.mark.parametrize(
    "thing, spot", [("textbook", "table_centre"), ("candle", "right_side"), ("can", "table_left")]
)
def test_the_fake_desk_knows_what_fits_beside_the_laptop(thing, spot):
    """The same question to both: is there still room for the laptop on table_right?"""
    from ancilla.desk import FakeDesk
    from ancilla.objects import OBJECTS, rest_at

    mover, fake = new_mover((thing,)), FakeDesk((thing,))
    kind = OBJECTS[thing]
    lying = rest_at(thing, spot) is kind.lies
    x, y, _ = L.release_points(spot, kind.radius, lying)[0]
    if lying:
        mover.env.place(thing, (0.30, -0.40, 0.0))
        assert mover.put(thing, spot).ok
    else:
        mover.env.place(thing, (x, y, 0.0))
    fake.on[thing] = spot
    assert mover.put("laptop", "table_right").ok == fake.put("laptop", "table_right").ok
