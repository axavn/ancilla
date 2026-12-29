"""MuJoCo stops when two boxes touch and are exactly parallel. The demo may not end there."""

import mujoco
import numpy as np
import pytest

from ancilla.contacts import carefully, find_contacts


def two_boxes(first, second):
    bodies = "".join(
        f'<body><freejoint/><geom type="box" size="{a} {b} {c}" mass="0.1"/></body>'
        for a, b, c in (first, second)
    )
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><option cone="elliptic"/><worldbody>{bodies}</worldbody></mujoco>'
    )
    return model, mujoco.MjData(model)


def book_in_a_book():
    """Where the planner once imagined the notebook, on a desk with the textbook in the way (start 500)."""
    model, data = two_boxes((0.12, 0.019, 0.085), (0.125, 0.0075, 0.088))
    data.geom_xpos[:] = [
        [0.2581667019296651, -0.07384044226774453, 0.8200000000000001],
        [0.25987903905220017, -0.050485147863138, 0.8085],
    ]
    c, s, tiny, tinier = (
        0.9954943592987424,
        0.09482078150061096,
        3.3415110956003247e-16,
        3.469446951953614e-17,
    )
    data.geom_xmat[0] = [c, 0, -s, s, -tiny, c, -tinier, -1.0000000000000002, -3.3198270521506146e-16]
    c, s = 0.9702957262759964, 0.24192189559966773
    data.geom_xmat[1] = [c, 0, s, -s, 0, c, 0, -1, 0]
    return model, data


def test_the_planner_can_imagine_a_book_lying_exactly_level_in_another():
    """There, and up to a few centimetres beside it. A few of those places stop MuJoCo."""
    model, data = book_in_a_book()
    places, turns = data.geom_xpos.copy(), data.geom_xmat.copy()
    rng, stopped = np.random.default_rng(0), 0
    for _ in range(3000):
        data.geom_xpos[:], data.geom_xmat[:] = places, turns
        data.geom_xpos[1, :2] += rng.normal(0, 0.01, 2)
        there = data.geom_xpos.copy()
        try:
            mujoco.mj_collision(model, data)
        except mujoco.FatalError:
            stopped += 1
            model, data = book_in_a_book()
            data.geom_xpos[:] = there
            find_contacts(model, data)
            assert 0 < data.ncon <= 8
    assert stopped  # or this is no longer needed


def test_exactly_parallel_things_can_lie_on_top_of_each_other():
    """The same two napkins in slightly different positions, some of which stop MuJoCo."""
    napkin = (0.0825, 0.0825, 0.0015)
    model, data = two_boxes(napkin, napkin)
    rng, stopped = np.random.default_rng(1), 0
    for _ in range(3000):
        turn = rng.uniform(-0.3, 0.3) / 2
        place = [0, 0, 0, 1, 0, 0, 0, *rng.normal(0, 0.02, 2), 0.00299, np.cos(turn), 0, 0, np.sin(turn)]
        data.qpos[:] = place
        try:
            mujoco.mj_step1(model, data)
        except mujoco.FatalError:
            stopped += 1
            data = mujoco.MjData(model)
            data.qpos[:] = place
            carefully(mujoco.mj_step1, model, data)
            assert 0 < data.ncon <= 8 and np.allclose(data.qpos, place, atol=1e-4)
    assert stopped


def test_other_errors_are_not_hidden():
    def broken(model, data):
        raise mujoco.FatalError("something else")

    with pytest.raises(mujoco.FatalError, match="something else"):
        carefully(broken, *two_boxes((0.1, 0.1, 0.1), (0.1, 0.1, 0.1)))
