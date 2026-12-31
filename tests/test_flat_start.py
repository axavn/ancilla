"""Books that lie about flat and crooked, as they do on the messy desk."""

from dataclasses import replace

import numpy as np
import pytest

from ancilla import layout as L
from ancilla.desk import FakeDesk
from ancilla.eyes import Eyes
from ancilla.flat import Lying, Shove
from ancilla.mover import Mover
from ancilla.objects import OBJECTS
from ancilla.scene import TableScene


def flat(thing: str, x: float, y: float, askew: float, *others: str) -> TableScene:
    env = TableScene(objects=(thing, *others, *L.HOMES), seed=0)
    env.lay(thing, (x, y, 0.001), replace(OBJECTS[thing].lies, angled=askew))
    return env


def test_a_push_that_would_spin_a_crooked_book_further_is_not_used():
    narrow = Lying(0.3, 0.0, np.radians(18), length=0.20, width=0.13, thick=0.02)
    assert not narrow.straightens(0.0, 0.0)  # behind its middle one finger misses the edge
    assert narrow.straightens(-0.03, np.radians(18))
    mirrored = replace(narrow, turn=-narrow.turn)
    assert not mirrored.straightens(0.0, 0.0) and mirrored.straightens(0.03, np.radians(-18))
    assert replace(narrow, turn=0.02).straightens(0.0, 0.0)


@pytest.mark.parametrize(
    ("thing", "x", "y", "askew"),
    [
        ("novel", 0.30, -0.25, 18),
        ("novel", 0.30, -0.25, -18),
        ("textbook", 0.33, 0.0, 0),
        ("textbook", 0.33, 0.04, 12),
    ],
)
def test_a_flat_book_goes_into_the_row(thing, x, y, askew):
    """The textbook near the middle used to end up leaning, and fell over as soon as it was let go of."""
    env = flat(thing, x, y, askew)
    result = Mover(env).put(thing, "back_left")
    assert result.ok, result.reason


def test_what_is_in_the_way_is_named_before_the_book_is_touched():
    others = {
        "gum": (0.234, 0.323, -9),
        "calculator": (0.191, -0.182, -173),
        "camera": (0.202, 0.114, -40),
    }
    env = TableScene(("textbook", "cookbook", *others, *L.HOMES), seed=31)
    for book, x, y, askew in (("textbook", 0.399, -0.482, -7), ("cookbook", 0.399, 0.11, 11.5)):
        env.lay(book, (x, y, 0.001), replace(OBJECTS[book].lies, angled=askew))
    for name, (x, y, turn) in others.items():
        env.place(name, (x, y, 0.001), np.radians(turn))
    before = env.object_pose("textbook")[0].copy()
    result = Mover(env).put("textbook", "back_left")
    assert not result.ok and "because of the calculator" in result.reason, result.reason
    assert np.linalg.norm(env.object_pose("textbook")[0] - before) < 0.002


def test_the_agent_is_told_that_loose_books_lie_flat():
    desk = FakeDesk(("novel", "can"))
    assert "lying flat" in next(thing.where for thing in desk.look() if thing.name == "novel")


@pytest.mark.parametrize(
    ("book", "x", "y", "turn"),
    [
        ("novel", 0.40, 0.17, 10),  # sticks out over the edge already
        ("cookbook", 0.45, -0.30, -6),
        ("textbook", 0.42, 0.17, 9),
        ("novel", 0.31, -0.45, 0),  # out of reach for the other arm
    ],
)
def test_a_flat_book_is_never_pushed_over_the_edge(book, x, y, turn):
    """The hands stand it up on the table. If it lies too close to the edge or too far aside, it is pushed away from there."""
    env = flat(book, x, y, turn)
    mover, fronts = Mover(env), []

    def look():
        if mover._lying(book) and not mover.tilter.carrying:
            fronts.append(mover._lie_of(book).sticks_out)

    result = mover.put(book, "back_left", look)
    assert result.ok, result.reason
    assert max(fronts) < max(fronts[0], 0) + 0.01


@pytest.mark.parametrize("off", [-0.010, 0.010])
def test_the_hands_find_the_hinge_of_a_book_that_was_seen_in_the_wrong_place(off):
    """Going around the wrong point used to lift a light book off the table, and then it stopped turning."""
    env = flat("novel", 0.27, -0.05, 0)
    mover = Mover(env, Eyes(env, 1e-9, 1e-9))
    mover.eyes._mistake("novel", np.array([off, 0, 0]), 0.0)
    height = []
    assert mover.tilter.stand_up("novel", lambda: height.append(env.bottom("novel"))) is None
    assert mover._upright("novel") and max(height) < 0.002


def test_a_book_that_will_not_come_up_straight_is_laid_down_again(monkeypatch):
    env = flat("novel", 0.27, -0.05, 0)
    mover = Mover(env)
    monkeypatch.setattr(mover.tilter, "_straighten", lambda on_tick: None)
    monkeypatch.setattr("ancilla.tilting.STANDS", -1.0)  # nothing is straight enough
    result = mover.put("novel", "back_left")
    assert not result.ok and "laid down again" in result.reason
    assert mover._lying("novel") and not mover.tilter.carrying


def test_the_hands_do_not_slide_off_the_thin_notebook():
    """Leaning far over, a fist only touches the edge of something 15 mm thick, and slides off on the way up."""
    env = TableScene(("notebook",), seed=0)
    env.lay("notebook", (0.31, -0.21, 0.001), OBJECTS["notebook"].lies)
    result = Mover(env).put("notebook", "back_left")
    assert result.ok, result.reason


@pytest.mark.parametrize("askew", [0.12, -0.2])
def test_a_push_does_not_jam_the_thin_notebook(askew):
    """The fingertips lean forwards. Facing even slightly down, they would press it onto the table instead."""
    env = TableScene(("notebook",), seed=0)
    env.lay("notebook", (0.35, 0.41, 0.001), replace(OBJECTS["notebook"].lies, angled=np.degrees(askew)))
    mover = Mover(env)
    assert mover._push("notebook", Shove((0.0, -1.0), -0.09), 0, None) is None
    assert env.middle("notebook")[1] < 0.05
