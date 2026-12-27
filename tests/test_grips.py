"""Grips that are worked out from an object's shape."""

import numpy as np
import pytest

from ancilla.grips import WIDEST, grips, solid_size
from ancilla.objects import OBJECTS
from ancilla.reach import ArmSolver
from ancilla.scene import TableScene

TOO_WIDE = {"bowl", "napkins"}


@pytest.mark.parametrize("name", OBJECTS)
def test_everything_that_fits_between_the_fingers_gets_a_grip(name):
    assert bool(grips(name)) == (name not in TOO_WIDE)
    for grip in grips(name):
        assert 0 < grip.width <= WIDEST
        assert 0 < grip.height < OBJECTS[name].height


@pytest.mark.parametrize("name", ["textbook", "novel", "cookbook", "notebook", "ipad"])
def test_thin_things_are_held_across_their_thin_side(name):
    best = grips(name)[0]
    assert abs(np.sin(best.across)) > 0.99
    assert best.width == pytest.approx(solid_size(name)[1], abs=0.002)


def test_round_things_can_be_held_from_any_direction():
    assert grips("can")[0].across is None
    assert grips("mug")[0].across is not None  # its handle is in the way of some


def test_the_hand_fits_above_everything_it_holds():
    """The palm is 3.6 cm above the grip point, so nothing may stick up further than that."""
    for name in OBJECTS:
        for grip in grips(name):
            assert OBJECTS[name].height - grip.height < 0.036


@pytest.mark.parametrize("held", [None, "ipad"])
def test_the_planner_sees_the_same_bumps_without_checking_the_whole_desk(held):
    """The planner's copy skips pairs that don't involve its own arm. That must not hide anything."""
    env, rng = TableScene(seed=3), np.random.default_rng(0)
    quick, full = ArmSolver(env.model, "left"), ArmSolver(env.model, "left")
    full._watch = lambda movers: None
    for part in ("geom_contype", "geom_conaffinity", "body_contype", "body_conaffinity"):
        getattr(full.model, part)[:] = getattr(env.model, part)
    for solver in (quick, full):
        solver.see(env.data)
        if held:
            solver.imagine_carrying(held, (0, 0, 0.15), np.diag([1.0, -1.0, -1.0]), 0.006)
    bumps = 0
    for _ in range(300):
        joints = rng.uniform(quick.low, quick.high)
        quick.at(joints), full.at(joints)
        found = [{frozenset(pair) for pair in solver.touching(0.02)} for solver in (quick, full)]
        assert found[0] == found[1]
        bumps += bool(found[0])
    assert bumps > 30
