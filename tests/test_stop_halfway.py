"""Stop, pressed at awkward moments. Afterwards nothing may be dropped, and no arm may be stuck."""

import numpy as np
import pytest

from ancilla import layout as L
from ancilla.mover import Mover
from ancilla.objects import OBJECTS
from ancilla.scene import TableScene


class Desk:
    """A desk where Stop is pressed once, as soon as something has happened."""

    def __init__(self, *things: str, **places: tuple[float, float]):
        self.env = TableScene(objects=things, seed=0)
        self.env.reset()
        self.mover = Mover(self.env)
        for thing, (x, y) in places.items():
            self.env.place(thing, (x, y, 0.0))

    def put(self, thing: str, spot: str, stop_when=None, quickly: bool = False):
        pressed = []

        def look():
            if stop_when and not pressed and stop_when():
                pressed.append(True)
                self.mover.arms.stop()
                if quickly:
                    self.mover.arms.resume()

        result = self.mover.put(thing, spot, look)
        assert bool(pressed) == bool(stop_when), f"never got to that point: {result.reason}"
        return result

    def lean(self, thing: str) -> float:
        """How far the length of a book is from level, in degrees."""
        return float(np.degrees(np.arcsin(min(abs(self.env.rotation(thing)[2, 0]), 1.0))))

    def works(self, thing: str, spot: str) -> None:
        result = self.put(thing, spot)
        assert result.ok, result.reason


@pytest.mark.parametrize("lean", [15, 45, 75])
def test_a_book_stopped_while_it_is_turned_upright(lean):
    desk = Desk("cookbook", "can", cookbook=(0.30, -0.18), can=(0.30, 0.30))
    result = desk.put("cookbook", "back_left", lambda: desk.lean("cookbook") > lean)
    assert not result.ok and "stopped" in result.reason
    desk.mover.arms.resume()
    desk.works("can", "trash_bin")  # needs the left arm out of the way
    desk.works("cookbook", "back_left")


def test_a_book_stopped_while_it_is_laid_down_from_the_row():
    desk = Desk("cookbook", "can", cookbook=(0.30, -0.18), can=(0.30, 0.30))
    desk.works("cookbook", "back_left")
    result = desk.put("cookbook", "table_left", lambda: 20 < desk.lean("cookbook") < 60)
    assert not result.ok
    desk.mover.arms.resume()
    desk.works("can", "trash_bin")
    desk.works("cookbook", "table_left")


def test_a_book_stopped_while_it_is_laid_flat():
    desk = Desk("cookbook", "can", cookbook=(0.30, -0.40), can=(0.30, 0.30))

    def half_flat():
        tilt = desk.env.rotation("cookbook")[2, 2]
        return desk.mover.holding["left"] and abs(tilt) < 0.75

    assert not desk.put("cookbook", "table_left", half_flat).ok
    desk.mover.arms.resume()
    desk.works("can", "trash_bin")
    desk.works("cookbook", "table_left")


@pytest.mark.parametrize("lean", [3, 40, 80])
def test_a_flat_book_stopped_while_both_hands_stand_it_up(lean):
    desk = Desk("cookbook", "can", can=(0.30, 0.30))
    desk.env.lay("cookbook", (0.28, -0.12, 0.001), OBJECTS["cookbook"].lies)
    tilter = desk.mover.tilter
    result = desk.put("cookbook", "back_left", lambda: tilter.carrying and desk.lean("cookbook") > lean)
    assert not result.ok and "stopped" in result.reason
    before = desk.lean("cookbook")
    for _ in range(100):  # both hands keep it exactly where it is
        desk.mover.arms.tick()
    assert abs(desk.lean("cookbook") - before) < 3
    desk.mover.arms.resume()
    desk.works("can", "trash_bin")  # needs both hands empty, so the book is laid down again first
    assert desk.lean("cookbook") < 2 and not tilter.carrying
    desk.works("cookbook", "back_left")


def test_a_book_already_held_by_its_middle_can_go_into_the_row():
    desk = Desk("cookbook", cookbook=(0.30, -0.40))
    high = lambda: desk.mover.holding["left"] and desk.env.bottom("cookbook") > 0.08
    desk.put("cookbook", "table_left", high)
    desk.mover.arms.resume()
    lowest = []
    result = desk.mover.put("cookbook", "back_left", lambda: lowest.append(desk.lean("cookbook")))
    assert result.ok, result.reason


def test_the_laptop_is_not_put_down_on_something():
    desk = Desk("can", can=(0.30, 0.30))
    desk.put("laptop", "table_centre", lambda: desk.mover.both.place().z > 0.08)
    desk.mover.arms.resume()
    result = desk.put("laptop", "table_right")
    assert not result.ok and "because of the can" in result.reason
    assert desk.mover.both.carrying and desk.mover.both.place().z > 0.05  # and it isn't dropped either
    desk.works("laptop", "table_centre")


def test_a_quick_resume_does_not_revive_the_laptop_move():
    desk = Desk()
    result = desk.put("laptop", "table_centre", lambda: desk.mover.both.place().z > 0.08, quickly=True)
    assert not result.ok and "stopped" in result.reason
    assert desk.mover.both.carrying
    desk.works("laptop", L.USUAL_PLACE)


def test_going_on_at_once_after_a_stop_does_not_drop_the_laptop():
    """Without a single tick between the stop and the next command."""
    desk = Desk()
    desk.put("laptop", "table_centre", lambda: desk.mover.both.place().z > 0.02)
    desk.mover.arms.resume()
    desk.works("laptop", "table_centre")


@pytest.mark.parametrize("closing", [True, False])
def test_stopped_with_the_hands_beside_the_laptop(closing):
    desk = Desk("can", can=(0.30, 0.42))
    both = desk.mover.both

    def beside():
        near = all(desk.mover.arms.hand(arm)[2] < 0.012 for arm in L.ARMS) and not both.carrying
        there = both.place().x > 0.2
        return near and (min(both._gaps.values()) < 0.02 if closing else there)

    assert not desk.put("laptop", "table_centre", beside).ok
    desk.mover.arms.resume()
    desk.works("can", "trash_bin")
