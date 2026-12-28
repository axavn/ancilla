"""Books that lie about flat and crooked, as they do on the messy desk."""

from dataclasses import replace

import numpy as np
import pytest

from ancilla import layout as L
from ancilla.desk import FakeDesk
from ancilla.flat import EDGE, Lying
from ancilla.grips import solid_size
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
    env = TableScene(seed=9)
    before = env.object_pose("textbook")[0].copy()
    result = Mover(env).put("textbook", "back_left")
    assert not result.ok and "because of the pill_bottle" in result.reason, result.reason
    assert np.linalg.norm(env.object_pose("textbook")[0] - before) < 0.002


def test_the_agent_is_told_that_loose_books_lie_flat():
    desk = FakeDesk(("novel", "can"))
    assert "lying flat" in next(thing.where for thing in desk.look() if thing.name == "novel")


@pytest.mark.parametrize(
    ("book", "y", "turn"),
    [
        ("novel", 0.17, 10),
        ("novel", 0.30, 6),
        ("cookbook", -0.02, -8),
        ("cookbook", -0.30, -6),
        ("textbook", 0.17, 9),
    ],
)
def test_a_crooked_book_at_the_edge_is_stood_up_or_laid_back_but_never_falls_off(book, y, turn):
    """In line with a crooked book, the hand hit the edge of the table. And swung up crooked, books fell off it."""
    length = solid_size(book)[0]
    env = flat(book, EDGE + 0.07 - length / 2, y, turn)
    mover = Mover(env)
    result = mover.put(book, "back_left")
    assert env.middle(book)[2] > 0, "it fell off the table"
    assert result.ok or "so close to the edge" in result.reason, result.reason
    assert not any(mover.holding.values())
