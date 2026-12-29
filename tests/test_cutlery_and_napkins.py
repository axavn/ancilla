"""Small things: one fork, spoon, knife, pen or pencil out of its cup, and one napkin off the stack."""

import numpy as np
import pytest

from ancilla import layout as L
from ancilla.desk import FakeDesk
from ancilla.eyes import OFF, TURNED, Eyes
from ancilla.mover import ON_SPOT, Mover
from ancilla.objects import NAPKINS, OBJECTS, rest_at
from ancilla.scene import TableScene
from ancilla.simdesk import SimDesk


def tidy(*loose: str, seed: int = 0) -> Mover:
    env = TableScene((*loose, *L.HOMES), seed=seed)
    env.reset()
    return Mover(env)


def is_flat(mover: Mover, thing: str, spot: str) -> None:
    """Really there: flat on the table, near the spot, and the right way round. From the true positions, not the eyes."""
    env, rest = mover.env, rest_at(thing, spot)
    lean, turned = rest.misses(env.rotation(thing))
    assert lean < 2 and turned < rest.within, f"{thing} leans {lean:.0f} and is turned {turned:.0f}"
    assert abs(env.bottom(thing)) < 0.003
    assert L.off_by(spot, env.middle(thing), OBJECTS[thing].radius, True) < ON_SPOT


@pytest.mark.parametrize(
    ("thing", "spot"), [("fork", "table_left"), ("spoon", "left_side"), ("knife", "table_centre")]
)
def test_one_piece_comes_out_of_the_cup_and_the_rest_stays(thing, spot):
    mover = tidy()
    cup = mover.env.middle("utensil_cup").copy()
    result = mover.put(thing, spot)
    assert result.ok, result.reason
    is_flat(mover, thing, spot)
    assert np.linalg.norm(mover.env.middle("utensil_cup") - cup) < 0.005
    for name in {"fork", "spoon", "knife"} - {thing}:  # they lean on each other, so they may shift a little
        assert mover.in_cup(name), f"the {name} came along"


def test_a_spoon_is_passed_across_face_up():
    """Let go of from 4 cm up, it used to roll over in the middle, and then nobody could turn it back."""
    mover = tidy()
    result = mover.put("spoon", "table_right")
    assert result.ok, result.reason
    is_flat(mover, "spoon", "table_right")


def test_a_fork_that_lies_on_the_table_can_be_picked_up_again():
    mover = tidy()
    assert mover.put("fork", "table_left").ok
    result = mover.put("fork", "left_side")
    assert result.ok, result.reason
    is_flat(mover, "fork", "left_side")
    assert mover.put("fork", "dish_tub").ok
    assert L.is_inside("dish_tub", mover.env.middle("fork"))


PENS = {"pencil", "blue_pen", "red_pen"}


@pytest.mark.parametrize(
    ("thing", "spot", "then"),
    [
        ("pencil", "table_right", "table_centre"),
        ("blue_pen", "right_side", "table_right"),
        ("red_pen", "table_centre", "left_side"),  # to the other arm's side
    ],
)
def test_a_pen_comes_out_of_its_cup_and_can_be_picked_up_from_the_table(thing, spot, then):
    mover = tidy()
    for place in (spot, then):
        result = mover.put(thing, place)
        assert result.ok, result.reason
        is_flat(mover, thing, place)
    for name in PENS - {thing}:
        assert mover.in_cup(name), f"the {name} came along"


def test_all_the_pens_can_be_taken_out_one_after_the_other():
    """After the first is gone, the others lean differently."""
    mover = tidy()
    for thing, spot in (("pencil", "table_right"), ("blue_pen", "right_side"), ("red_pen", "table_centre")):
        result = mover.put(thing, spot)
        assert result.ok, f"{thing}: {result.reason}"
        is_flat(mover, thing, spot)


def test_the_cup_takes_its_pens_along():
    mover = tidy()
    result = mover.put("pencil_cup", "right_side")
    assert result.ok, result.reason
    assert all(mover.in_cup(name) for name in PENS)


@pytest.mark.parametrize("piece", ["spoon", "knife"])
def test_other_cutlery_can_be_picked_up_from_the_table_too(piece):
    mover = tidy()
    for spot in ("table_left", "table_centre"):
        result = mover.put(piece, spot)
        assert result.ok, result.reason
        is_flat(mover, piece, spot)


def test_the_cup_takes_its_cutlery_along():
    mover = tidy()
    result = mover.put("utensil_cup", "left_side")
    assert result.ok, result.reason
    for piece in ("fork", "spoon", "knife"):
        assert mover.in_cup(piece), piece


def test_napkins_come_off_the_stack_one_at_a_time():
    mover = tidy()
    refused = mover.put("napkin_2", "table_left")
    assert not refused.ok and "napkin_3 lies on top of the napkin_2" in refused.reason
    before = {name: mover.env.middle(name).copy() for name in ("napkin_1", "napkin_2")}
    result = mover.put("napkin_3", "table_left")
    assert result.ok, result.reason
    is_flat(mover, "napkin_3", "table_left")
    for name, place in before.items():
        assert np.linalg.norm(mover.env.middle(name) - place) < 0.01, f"the {name} came along"
    result = mover.put("napkin_2", "left_side")
    assert result.ok, result.reason
    is_flat(mover, "napkin_2", "left_side")
    is_flat(mover, "napkin_3", "table_left")


@pytest.mark.parametrize(
    ("thing", "spot", "words"),
    [
        ("napkin_3", "table_right", "can't be passed from hand to hand"),
        ("napkin_3", "trash_bin", "too big"),
        ("napkins", "table_left", "don't know how to pick up"),
    ],
)
def test_what_does_not_work_is_refused_before_touching_it(thing, spot, words):
    mover = tidy()
    before = mover.env.middle(thing).copy()
    result = mover.put(thing, spot)
    assert not result.ok and words in result.reason, result.reason
    assert np.linalg.norm(mover.env.middle(thing) - before) < 0.001


def test_a_napkin_needs_a_free_spot():
    mover = tidy("can")
    mover.env.place("can", (0.30, -0.15, 0.0))
    result = mover.put("napkin_3", "table_left")
    assert not result.ok and "because of the can" in result.reason


@pytest.mark.parametrize("thing", ["fork", "napkin_3"])
@pytest.mark.parametrize("height", [0.03, 0.12])
def test_stopped_halfway_and_then_finished(thing, height):
    """Stop while it comes out of the cup, off the stack, or hangs above the table. Afterwards the arm can go on."""
    mover = tidy("can")
    mover.env.place("can", (0.30, 0.30, 0.0))
    start, pressed = mover.env.bottom(thing), []

    def stop():
        if not pressed and mover.holding["left"] == thing and mover.env.bottom(thing) > start + height:
            pressed.append(True)
            mover.arms.stop()

    result = mover.put(thing, "table_left", stop)
    assert pressed and not result.ok and "stopped" in result.reason, result.reason
    mover.arms.resume()
    result = mover.put(thing, "table_left")
    assert result.ok, result.reason
    is_flat(mover, thing, "table_left")
    assert mover.put("can", "trash_bin").ok


@pytest.mark.parametrize(("thing", "spot"), [("fork", "table_left"), ("napkin_3", "table_left")])
def test_it_works_with_eyes_that_are_slightly_wrong(thing, spot):
    env = TableScene(tuple(L.HOMES), seed=1)
    env.reset()
    mover = Mover(env, Eyes(env, OFF, TURNED, seed=1), 3)
    result = mover.put(thing, spot)
    assert result.ok, result.reason
    is_flat(mover, thing, spot)


def test_the_agent_sees_what_is_in_the_cup_and_on_the_stack():
    env = TableScene(tuple(L.HOMES), seed=0)
    env.reset()
    for desk in (SimDesk(env), FakeDesk(tuple(L.HOMES))):
        seen = {thing.name: thing.where for thing in desk.look()}
        assert "in the utensil_cup" in seen["fork"].lower()
        assert "on top" in seen[NAPKINS[-1]] and "under the napkin_3" in seen[NAPKINS[0]]


def test_fake_napkins_follow_the_rules_of_the_real_ones():
    desk = FakeDesk(tuple(L.HOMES))
    assert "napkin_3 lies on top" in desk.put("napkin_2", "table_left").reason
    assert "can't be passed" in desk.put("napkin_3", "table_right").reason
    assert not desk.put("napkin_3", "trash_bin").ok
    assert desk.put("napkin_3", "table_left").ok
    assert "too thin" in desk.put("napkin_3", "left_side").reason
    assert desk.put("napkin_2", "left_side").ok
    assert not desk.put("fork", "left_side").ok  # one flat thing on a spot
    assert desk.put("fork", "table_centre").ok


def test_no_two_napkins_are_exactly_the_same_size():
    """MuJoCo stops with an error when two equal boxes lie exactly on top of each other. The demo would end there."""
    model = TableScene(tuple(L.HOMES), seed=0).model
    sizes = []
    for name in ("napkins", *NAPKINS):
        parts = np.flatnonzero((model.geom_bodyid == model.body(name).id) & (model.geom_contype > 0))
        sizes.append(max(model.geom_size[g][0] for g in parts))
    assert (-np.diff(sizes) > 0.0002).all(), sizes
