"""Books lifted flat between both hands: onto each other, off again, and straight to a place in front."""

import numpy as np
import pytest

from ancilla import layout as L
from ancilla.both_hands import Place
from ancilla.desk import STACK_SPOTS, FakeDesk
from ancilla.eyes import OFF, TURNED, Eyes
from ancilla.mover import Mover
from ancilla.objects import OBJECTS, book_below, is_book
from ancilla.scene import TableScene
from ancilla.simdesk import SimDesk

RIGHT, LEFT = (0.30, 0.19), (0.30, -0.15)


def new_desk(books: dict[str, tuple[float, float]], *others: str) -> SimDesk:
    env = TableScene(tuple(dict.fromkeys((*books, *others, *L.HOMES))), seed=0)
    env.reset()
    for book, (x, y) in books.items():
        env.lay(book, (x, y, 0.0005), OBJECTS[book].lies)
    return SimDesk(env, eyes=Eyes(env, OFF, TURNED, seed=3))


def put_on(env: TableScene, top: str, lower: str) -> None:
    x, y, z = env.middle(lower)
    env.lay(top, (x, y, z + (z - env.bottom(lower)) + 0.0005), OBJECTS[top].lies)


def test_the_places_on_top_of_books():
    assert set(STACK_SPOTS) == {f"on_{name}" for name in OBJECTS if is_book(name)}
    assert book_below("on_novel") == "novel"
    assert book_below("on_mug") is book_below("table_left") is book_below("on_") is None


def test_stacked_and_taken_off_again():
    desk = new_desk({"textbook": RIGHT, "novel": LEFT})
    env, before = desk.mover.env, desk.mover.env.middle("textbook").copy()
    assert desk.put("novel", "on_textbook").ok
    assert abs(env.bottom("novel") - 0.038) < 0.003
    assert np.hypot(*(env.middle("novel") - before)[:2]) < 0.02
    seen = {thing.name: thing for thing in desk.look()}
    assert seen["novel"].spot == "on_textbook" and "on top of the textbook" in seen["novel"].where
    refused = desk.put("textbook", "back_left")
    assert not refused.ok and "the novel is lying on the textbook" in refused.reason
    assert desk.put("novel", "table_left").ok
    assert env.bottom("novel") < 0.002 and np.linalg.norm(env.middle("textbook") - before) < 0.01


def test_from_a_stack_to_the_row():
    desk = new_desk({"textbook": RIGHT, "novel": LEFT})
    put_on(desk.mover.env, "novel", "textbook")
    result = desk.put("novel", "back_left")
    assert result.ok, result.reason


def test_stop_with_a_book_in_both_hands():
    desk = new_desk({"textbook": RIGHT, "novel": LEFT}, "can")
    mover, env = desk.mover, desk.mover.env
    env.place("can", (0.36, -0.46, 0.0))

    def stop_high():
        if mover.stacking.hands.carrying and env.bottom("novel") > 0.08 and not mover.arms.stopped:
            mover.arms.stop()

    desk.on_tick = stop_high
    result = desk.put("novel", "on_textbook")
    assert not result.ok and "still holding the novel" in result.reason
    height = env.bottom("novel")
    for _ in range(250):
        mover.arms.tick()
    assert abs(env.bottom("novel") - height) < 0.01
    desk.on_tick = None
    mover.arms.resume()
    assert {thing.name: thing.where for thing in desk.look()}["novel"] == "In both hands"
    assert "still holding the novel" in desk.put("can", "trash_bin").reason
    assert "still holding the novel" in desk.put("laptop", "table_right").reason
    assert desk.put("novel", "on_textbook").ok


@pytest.mark.parametrize(
    "thing, spot, why",
    [
        ("can", "on_novel", "only books can be stacked"),
        ("novel", "on_novel", "on itself"),
        ("novel", "on_cookbook", "there is no cookbook"),
        ("notebook", "on_novel", "the notebook isn't lying flat"),
        ("novel", "on_notebook", "the notebook isn't lying flat"),
    ],
)
def test_both_desks_refuse_for_the_same_reason(thing, spot, why):
    things = ("textbook", "novel", "can", "notebook")
    desk = new_desk({"textbook": RIGHT, "novel": LEFT}, "can")
    desk.mover.env.place("can", (0.36, -0.46, 0.0))
    for one in (desk, FakeDesk(things)):
        result = one.put(thing, spot)
        assert not result.ok and why in result.reason, result.reason


def test_the_fake_desk_keeps_a_stack_in_order():
    fake = FakeDesk(("textbook", "novel", "cookbook"))
    assert fake.put("novel", "on_textbook").ok and fake.put("cookbook", "on_novel").ok
    assert "already lying" in FakeDesk._no_stack(fake, "textbook", "novel")
    assert "has to be moved first" in fake.put("novel", "table_left").reason
    assert fake.put("cookbook", "back_left").ok and fake.put("novel", "back_left").ok
    assert fake.switch_lamp(True).ok and fake.lamp_on


def test_a_flat_book_goes_straight_to_the_front():
    """It used to be stood up and laid down again, which takes three times as long."""
    env = TableScene(("novel",), seed=0)
    env.lay("novel", (0.22, -0.05, 0.0005), OBJECTS["novel"].lies)
    mover, highest = Mover(env), [0.0]

    def look():
        highest[0] = max(highest[0], abs(float(env.rotation("novel")[0, 2])))

    assert mover.put("novel", "table_left", look).ok
    assert highest[0] < 0.1  # never tipped


def test_stop_on_the_way_from_a_stack_to_the_row():
    """A hand that holds the book isn't in its way: once both hands were stuck with a book for good."""
    desk = new_desk({"textbook": RIGHT, "novel": LEFT})
    mover, env = desk.mover, desk.mover.env
    put_on(env, "novel", "textbook")

    def stop_high():
        if mover.stacking.hands.carrying and env.middle("novel")[1] < 0.05:
            mover.arms.stop()

    desk.on_tick = stop_high
    assert "still holding the novel" in desk.put("novel", "back_left").reason
    desk.on_tick = None
    mover.arms.resume()
    result = desk.put("novel", "back_left")
    assert result.ok, result.reason


def test_a_hand_gets_out_from_between_two_books():
    """It was once stuck there for ten moves, because the other book looked as if it were 6 mm inside the hand."""
    desk = new_desk({"textbook": RIGHT, "novel": LEFT})
    mover, env = desk.mover, desk.mover.env
    put_on(env, "novel", "textbook")
    mover.look()
    hands, arm = mover.stacking.hands, mover.arms.arms["right"]
    hands.step_away = lambda on_tick: None
    assert mover.stacking._carry("novel", Place(0.32, -0.12), ("textbook",), None) is None
    del hands.step_away
    for closer in np.arange(0.0, 0.30, 0.004):  # seen closer and closer to the hand, until it seems to touch
        mover.eyes._mistake("textbook", np.array([0.0, -closer, 0.0]), 0.0)
        arm.solver.see(mover.eyes.data, "novel")
        arm.solver.at(env.data.qpos[arm.qpos])
        if any("textbook" in pair for pair in arm.solver.touching()):
            break
    else:
        pytest.fail("the book never seemed to touch the hand, so this tests nothing")
    assert hands.step_away(None) is None
    assert env.bottom("novel") < 0.002
