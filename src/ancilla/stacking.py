"""Books that lie flat, moved without turning them over: onto another book, off one again, or to a place in front.

Both hands carry the book between them (`BookInHands`). It can go wherever both arms reach and the hands have room beside
it, as long as the side that is up now may stay up. For anywhere else, such as the row at the back, a book that lies on
another one is first put down on the table. From there Mover knows other ways.
"""

from collections import Counter
from itertools import product

import numpy as np

from . import layout as L
from .arms import Result
from .both_hands import LAPTOP, SLIPPING, BookInHands, OnTick, Place
from .grips import solid_size
from .objects import OBJECTS, book_below, is_book, rest_at
from .paths import NoPath

RESTS = 0.006  # the underside of a book on another is this close to the top of that one
OFF_THE_TABLE = 0.010  # lower than this, it lies on the table
CENTRED = 0.03  # a book counts as stacked if its middle is this close to the middle of the one below
MOST_TURN = 45.0  # degrees: the hands can't turn a book much further
APART = 0.06  # places on the table to put a book down for a moment are looked for this far apart
PLACES_TRIED = 2  # from the first one on, pushing it along the table is tried as well


def _most_in_the_way(problems: list[NoPath]) -> NoPath:
    """The reason that helps most: it names what blocks the most places, and the laptop only if there is nothing else to name."""
    names = Counter(frozenset(problem.blockers) for problem in problems if problem.blockers)
    return max(
        problems, key=lambda p: (bool(p.blockers) and LAPTOP not in p.blockers, names[frozenset(p.blockers)])
    )


class Stacking:
    """Mover asks this first whenever a book has to go somewhere."""

    def __init__(self, mover):
        self.mover, self.eyes = mover, mover.eyes
        self.hands = BookInHands(mover.arms)
        self._heading: tuple[str, str, Place] | None = (
            None  # the last book put aside, for which spot, and where
        )

    # --- looking --------------------------------------------------------------------------------

    def lies_on(self, thing: str) -> str | None:
        """The book that this book lies on, if any."""
        if not is_book(thing) or not self.mover._lying(thing) or self.eyes.bottom(thing) < OFF_THE_TABLE:
            return None
        here, bottom = self.eyes.middle(thing)[:2], self.eyes.bottom(thing)
        for other in self.eyes.object_names:
            if other == thing or not is_book(other) or not self.mover._lying(other):
                continue
            top = self.eyes.bottom(other) + solid_size(other)[1]
            if abs(bottom - top) < RESTS and np.hypot(*(here - self.eyes.middle(other)[:2])) < 0.12:
                return other
        return None

    def below(self, thing: str) -> tuple[str, ...]:
        """Everything under it, from the top down."""
        found = []
        while (thing := self.lies_on(thing)) and thing not in found:
            found.append(thing)
        return tuple(found)

    def above(self, thing: str) -> str | None:
        """The book that lies on this one, if any."""
        return next((name for name in self.eyes.object_names if self.lies_on(name) == thing), None)

    def check(self, thing: str, lower: str) -> Result:
        """Does it really lie on that book now?"""
        off = float(np.hypot(*(self.eyes.middle(thing) - self.eyes.middle(lower))[:2]))
        if self.lies_on(thing) == lower and off < CENTRED:
            return Result(True, f"the {thing} is on top of the {lower}", off)
        return Result(False, f"the {thing} didn't end up on top of the {lower}", off)

    # --- planning -------------------------------------------------------------------------------

    def _as_it_lies(self, thing: str, spot: str) -> list[Place]:
        """Where it would go on this spot, if it may stay as it is: right side up, and the right way round."""
        if spot not in L.SPOTS or rest_at(thing, spot) is not OBJECTS[thing].lies:
            return []
        lean, turned = OBJECTS[thing].lies.misses(self.eyes.rotation(thing))
        if lean > 10 or turned > MOST_TURN:
            return []
        return [Place(x, y) for x, y, _ in L.release_points(spot, OBJECTS[thing].radius, lying=True)]

    def _aside(self, thing: str, spot: str) -> Place:
        """The nearest place on the table to put a book from a stack, from where it can go on. Raises NoPath."""
        here, under = self.hands.place_of(thing), self.below(thing)
        xs, ys = np.arange(0.20, 0.37, APART), np.arange(-0.24, 0.25, APART)
        places = sorted(
            (Place(float(x), float(y)) for x, y in product(xs, ys)),
            key=lambda to: np.hypot(to.x - here.x, to.y - here.y),
        )
        problems, tried = [], 0
        for place in places:
            if tried == PLACES_TRIED:
                break
            try:
                self.hands.plan(thing, place, under)
                tried += 1
                with self.eyes.imagine(thing, *self.hands._pose(place)):
                    self.mover._nudge_before_standing(thing, spot)
                return place
            except NoPath as no_way:
                problems.append(no_way)
        problem = _most_in_the_way(problems)
        raise NoPath(
            f"there is no free place on the table to put the {thing} down first: {problem}", problem.blockers
        )

    # --- doing ----------------------------------------------------------------------------------

    def move(self, thing: str, spot: str, on_tick: OnTick = None) -> Result | None:
        """Do what only both hands together can, or do best. None if the rest is for the usual ways."""
        lower = book_below(spot)
        if lower is None and (
            spot not in L.SPOTS or thing not in self.eyes.object_names or not is_book(thing)
        ):
            return None
        if problem := self._refusal(thing, lower):
            return problem
        if not self.mover._lying(thing):
            return None
        if lower:
            if self.lies_on(thing) == lower:
                return self.check(thing, lower)
            on, top = self.hands.place_of(lower), self.eyes.bottom(lower) + solid_size(lower)[1]
            ends, under = [Place(on.x, on.y, float(top), on.turn)], (lower, *self.below(lower))
        else:
            if self.hands.carrying is False and self.mover._check(thing, spot).ok:
                return None
            ends, under = self._as_it_lies(thing, spot), ()
        under = (*under, *(name for name in self.below(thing) if name not in under))
        from_stack = bool(self.below(thing)) or self.hands.carrying
        if not ends and not from_stack:
            return None
        if lower is None and from_stack and not self.hands.carrying:  # before it is taken off for nothing
            arm = L.SPOTS[spot].arms[0]
            if problem := self.mover._refusal(arm, thing, spot) or self.mover._no_room_to_lie(thing, spot):
                return problem
        if problem := self._free_hands(on_tick):
            return problem
        problem = None
        for end in ends:
            try:
                self.hands.plan(thing, end, under)
            except NoPath as no_way:
                problem = problem or Result(False, f"{no_way}{self.hands._still()}")
                continue
            return self._carry(thing, end, under, on_tick) or (
                self.check(thing, lower) if lower else self.mover._check(thing, spot)
            )
        if lower:
            return problem
        if not from_stack:
            return None  # it lies on the table, and there are other ways to move it from there
        try:
            aside = self._heading_for(thing, spot, under) or self._aside(thing, spot)
        except NoPath as no_way:
            return problem or Result(False, f"{no_way}{self.hands._still()}")
        self._heading = (thing, spot, aside)
        return self._carry(thing, aside, under, on_tick)

    def _heading_for(self, thing: str, spot: str, under: tuple[str, ...]) -> Place | None:
        """The place worked out before the carry was interrupted, if it can still be reached. It was checked with free hands."""
        if not self.hands.carrying or self._heading is None or self._heading[:2] != (thing, spot):
            return None
        try:
            self.hands.plan(thing, self._heading[2], under)
        except NoPath:
            return None
        return self._heading[2]

    def _refusal(self, thing: str, lower: str | None) -> Result | None:
        """What is wrong with the request itself, found before anything moves."""
        names = self.eyes.object_names
        if thing not in names or lower and lower not in names:
            return Result(False, f"there is no {thing if thing not in names else lower} on the table")
        if lower and not is_book(thing):
            return Result(False, f"only books can be stacked, and the {thing} isn't one")
        if thing == lower:
            return Result(False, f"the {thing} can't lie on itself")
        if self.mover.arms.stopped:
            return Result(False, "stopped: the arms are frozen until someone resumes them")
        if on_it := self.above(thing):
            return Result(False, f"the {on_it} is lying on the {thing} and has to be moved first")
        if lower is None:
            return None
        for book in (thing, lower):
            if not self.mover._lying(book):
                return Result(
                    False,
                    f"the {book} isn't lying flat. Books are stacked lying flat, so it has to be laid down "
                    "in front of the person first",
                )
        on_it = self.above(lower)
        if on_it and on_it != thing:
            return Result(False, f"the {on_it} is already lying on the {lower}")
        return None

    def _free_hands(self, on_tick: OnTick) -> Result | None:
        """Both hands empty, open and at rest, unless they hold the book already. None once they are."""
        if self.hands.carrying:
            return None
        for arm, held in self.mover.holding.items():
            if held:
                return Result(False, f"the {arm} hand is still holding the {held}, and this takes both")
        return self.mover.both_ready(on_tick)

    def _carry(self, thing: str, end: Place, under: tuple[str, ...], on_tick: OnTick) -> Result | None:
        problem = self.hands.move_to(thing, end, under, on_tick)
        if problem:
            return problem
        if not self.mover._wait_until_still(thing, on_tick):
            return Result(False, f"the {thing} was let go of, but it is still moving")
        if not self.mover._lying(thing) or self.eyes.bottom(thing) < -SLIPPING:
            return Result(False, f"the {thing} fell")
        return None
