"""Both arms at work at the same time."""

import numpy as np
import pytest

from ancilla import layout as L
from ancilla.eyes import OFF, TURNED, Eyes
from ancilla.mover import Mover
from ancilla.objects import OBJECTS
from ancilla.scene import HOME, TableScene
from ancilla.simdesk import SimDesk
from ancilla.together import Together

FAR_APART = {"candle": (0.30, -0.30), "gum": (0.30, 0.30)}
APART_MOVES = [("candle", "back_left_corner"), ("gum", "back_right_corner")]

FOLDED = [-0.254, 0.723, 1.753, -2.514, -0.882, 2.139, -2.518]


def two_arms(things: dict[str, tuple[float, float]], take_turns: bool = False, **options) -> Together:
    env = TableScene(tuple(things), seed=0)
    for name, (x, y) in things.items():
        env.place(name, (x, y, 0.0))
    return Together(Mover(env, **options), take_turns)


def touching(together: Together) -> bool:
    """Do the arms, or what they hold, touch each other right now?"""
    model, data = together.arms.model, together.arms.data
    sides = [
        {model.body(model.geom_bodyid[g]).name.split("/")[0] for g in (contact.geom1, contact.geom2)}
        for contact in data.contact[: data.ncon]
        if contact.dist < 0
    ]
    return {"left", "right"} in sides


def watched(together: Together, moves) -> list:
    touched = []
    jobs = together.do(moves, lambda: touched.append(touching(together)))
    assert not any(touched)
    return jobs


def test_the_balls_cover_the_whole_arm():
    """Every corner of its real shapes has to lie inside one of them, or a bump could go unnoticed."""
    together = two_arms({"can": (0.3, 0.0)})
    rng, outline = np.random.default_rng(0), together.traffic.outlines["left"]
    solver, model = outline.solver, outline.solver.model
    for joints in (HOME, *rng.uniform(solver.low, solver.high, (5, 7))):
        sweep = outline.sweep([joints[None]])
        solver.at(joints)
        for geom in outline.arm:
            mesh = model.geom_dataid[geom]
            if mesh < 0:
                continue
            first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            corners = model.mesh_vert[first : first + count] @ solver.data.geom_xmat[geom].reshape(3, 3).T
            gaps = np.linalg.norm(
                (corners + solver.data.geom_xpos[geom])[:, None] - sweep.middles[0][None], axis=2
            )
            assert (gaps <= sweep.radii + 1e-6).any(axis=1).all(), solver.owner[geom]


def test_two_arms_at_once_are_faster_than_taking_turns():
    seconds = {}
    for take_turns in (False, True):
        together = two_arms(FAR_APART, take_turns)
        jobs = watched(together, APART_MOVES)
        assert all(job.result.ok for job in jobs), [job.result.reason for job in jobs]
        assert [job.by for job in jobs] == [["left"], ["right"]]
        seconds[take_turns] = max(job.seconds for job in jobs)
        assert (together.both_moving > 3) != take_turns
    assert seconds[False] < 0.7 * seconds[True]


def test_the_same_desk_gives_the_same_result_again():
    ends = []
    for _ in range(2):
        together = two_arms(FAR_APART)
        together.do(APART_MOVES)
        ends.append((together.arms.data.time, together.arms.data.qpos.copy()))
    assert ends[0][0] == ends[1][0] and np.array_equal(ends[0][1], ends[1][1])


def test_an_arm_waits_until_the_other_is_out_of_the_way():
    """Both have to be in the middle of the table, right beside each other."""
    together = two_arms({"candle": (0.30, -0.06), "gum": (0.30, 0.06)})
    jobs = watched(together, [("candle", "back_left"), ("gum", "back_right")])
    assert all(job.result.ok for job in jobs), [job.result.reason for job in jobs]


def test_passes_something_on_while_the_other_arm_is_busy():
    together = two_arms({"eraser": (0.36, -0.40), "candle": (0.30, 0.30)})
    jobs = watched(together, [("eraser", "back_right"), ("candle", "back_right_corner")])
    assert all(job.result.ok for job in jobs), [job.result.reason for job in jobs]
    assert jobs[0].by == ["left", "right"]


def test_what_goes_in_front_waits_until_a_book_is_out_of_the_way():
    """Put down first, the candle would stand where the book needs room."""
    env = TableScene(("novel", "candle", "gum"), seed=0)
    env.lay("novel", (0.30, -0.05, 0.0), OBJECTS["novel"].lies)
    env.place("candle", (0.36, -0.40, 0.0))
    env.place("gum", (0.36, 0.40, 0.0))
    together = Together(Mover(env, tries=3))
    jobs = watched(together, [("novel", "back_left"), ("candle", "table_left"), ("gum", "back_right")])
    assert all(job.result.ok for job in jobs), [job.result.reason for job in jobs]
    novel, candle, gum = (job.seconds for job in jobs)
    assert gum < novel < candle and jobs[0].by == ["both"]


@pytest.mark.parametrize("when", [2.0, 5.0, 8.0])
def test_stop_freezes_both_arms_and_they_can_carry_on_later(when):
    together = two_arms(FAR_APART)
    arms = together.arms

    def stop_then() -> None:
        if arms.data.time >= when and not arms.stopped:
            arms.stop()

    jobs = together.do(APART_MOVES, stop_then)
    assert arms.data.time < when + 0.2  # at once, for both
    assert all("stopped" in job.result.reason for job in jobs if not job.result.ok)
    assert not all(job.result.ok for job in jobs)
    frozen = arms.data.qpos.copy()
    for _ in range(25):
        arms.tick()
    assert np.abs(arms.data.qpos - frozen).max() < 0.02
    arms.resume()
    jobs = watched(together, APART_MOVES)
    assert all(job.result.ok for job in jobs), [job.result.reason for job in jobs]


def test_a_stop_before_it_begins_moves_nothing():
    together = two_arms(FAR_APART)
    together.arms.stop()
    jobs = together.do(APART_MOVES)
    assert all("stopped" in job.result.reason for job in jobs) and together.arms.reached_for == 0


def test_the_desk_answers_for_every_move_in_the_order_they_were_asked():
    env = TableScene(("candle", "gum"), seed=0)
    env.place("candle", (0.30, -0.30, 0.0))
    env.place("gum", (0.30, 0.30, 0.0))
    desk, heard = SimDesk(env, eyes=Eyes(env, OFF, TURNED, seed=1)), []
    moves = [
        ("gum", "usual_place"),
        ("gum", "back_right"),
        ("candle", "nowhere"),
        ("candle", "back_left"),
        ("unicorn", "back_left"),
    ]
    outcomes = desk.put_all(moves, lambda k, outcome: heard.append((k, outcome.ok)))
    assert [outcome.ok for outcome in outcomes] == [False, True, False, True, False]
    assert sorted(heard) == list(enumerate(outcome.ok for outcome in outcomes))
    assert "nowhere" in outcomes[2].reason and "unicorn" in outcomes[4].reason


def test_does_not_wait_forever_for_an_arm_that_stands_still():
    """An arm without a job stays where it is. The other one has to get past it, or say that it can't."""
    together = two_arms({"can": (0.30, -0.50)})
    arms, traffic = together.arms, together.traffic
    assert arms.go_to("left", "table_centre").ok
    together._share(True)
    together._notice_rest()
    traffic.idle = {"left"}
    began = arms.data.time
    blocked = arms.go_to("right", "table_centre")
    assert not blocked.ok and "in each other's way" in blocked.reason
    assert arms.data.time - began < 2
    assert arms.go_to("right", "back_right").ok
    assert not traffic.waiting and not traffic.no_way_round


def test_gets_out_of_the_corner_that_it_came_into():
    """Rising straight up from here folds the arm up so far that there is no way on. Seen on desk 1330."""
    env = TableScene(("candle", "mug", "ipad", "notebook"), seed=0)  # the last two stand in the rack
    env.place("candle", (-0.241, -0.623, 0.0))
    env.place("mug", (-0.385, -0.621, 0.0))
    mover = Mover(env)
    arm = mover.arms.arms["left"]
    arm.solver.see(mover.eyes.data)
    assert arm.planner.home(np.array(FOLDED))


def test_what_is_already_there_stays_there():
    together = two_arms({"candle": L.release_points("back_left", 0.04)[0][:2]})
    jobs = together.do([("candle", "back_left")])
    assert "already" in jobs[0].result.reason and together.arms.reached_for == 0


def test_afterwards_the_arms_plan_with_each_other_in_sight_again():
    together = two_arms(FAR_APART)
    together.do(APART_MOVES)
    assert together.arms.traffic is None and not together.arms.turns
    assert all(together.arms.arms[arm].solver.other_hand is None for arm in L.ARMS)
