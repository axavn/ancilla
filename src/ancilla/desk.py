"""The desk as the agent knows it: what is on it, where, and one command to move something.

The agent works with anything that has `look`, `put` and `stop`. `FakeDesk` is here: it moves things at once, by the
same rules as the real one, so the agent can be tried without waiting for a simulation. The simulated arms are in
simdesk.py. Nothing in this file needs the simulator.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol

from . import layout as L
from .objects import NAPKINS, OBJECTS, is_book, lies_there, rest_at

# What there is to know about each object besides its name. Only facts: where it belongs is for the agent to work out.
FACTS = {
    "mug": "a mug, half full of coffee",
    "textbook": "a thick textbook, 24 cm tall",
    "bowl": "a clean, empty bowl",
    "pill_bottle": "a bottle of pills",
    "can": "an empty drink can",
    "novel": "a novel, 20 cm tall",
    "cookbook": "a cookbook, 23 cm tall",
    "mouse": "the computer mouse for the laptop",
    "water_bottle": "a full water bottle",
    "gum": "a pack of gum",
    "eraser": "an eraser",
    "calculator": "a calculator",
    "candle": "a candle, not lit",
    "camera": "a digital camera",
    "chip_bag": "a bag of chips, still full",
    "tape_measure": "a tape measure",
    "ipad": "an iPad",
    "notebook": "a notebook, 25 cm tall",
    "pencil_cup": "a cup to keep the pencil and pens in",
    "utensil_cup": "a cup to keep the clean fork, spoon and knife in",
    "napkins": "the rest of the stack of clean napkins",
    "charger": "a phone charger, not plugged in",
    "fork": "a clean fork",
    "spoon": "a clean spoon",
    "knife": "a clean table knife",
    "pencil": "a sharp pencil",
    "blue_pen": "a blue pen",
    "red_pen": "a red pen",
} | dict.fromkeys(NAPKINS, "one clean paper napkin")
LAPTOP = "laptop"  # not in OBJECTS: no single hand can hold it
LAPTOP_FACT = "a laptop, open. It takes both arms, and only fits on table_centre, table_right or usual_place"
LAPTOP_SPOTS = (L.USUAL_PLACE, "table_centre", "table_right")
FIXED_FACTS = {"lamp": "in the back left corner"}

HOME_PLACES = {
    "ipad": "in the rack",
    "notebook": "in the rack",
    "utensil_cup": "at the front left edge",
    "napkins": "at the front left edge",
    "pencil_cup": "in the back right corner",
    "charger": "at the front right edge",
    "fork": "in the utensil_cup",
    "spoon": "in the utensil_cup",
    "knife": "in the utensil_cup",
    "pencil": "in the pencil_cup",
    "blue_pen": "in the pencil_cup",
    "red_pen": "in the pencil_cup",
} | dict.fromkeys(NAPKINS, "on the stack of napkins")


@dataclass(frozen=True)
class Outcome:
    """What came of a command. `reason` is a plain sentence, written for the agent to act on."""

    ok: bool
    reason: str


@dataclass(frozen=True)
class Seen:
    """One object, as the agent is told about it."""

    name: str
    where: str
    spot: str | None = None  # the named spot it is properly on, if any
    can_be_moved: bool = True


class Desk(Protocol):
    def look(self) -> list[Seen]: ...

    def put(self, thing: str, spot: str) -> Outcome: ...

    def stop(self) -> None:
        """Freeze at once. May be called while `put` is still busy."""

    def resume(self) -> None: ...

    @property
    def stopped(self) -> bool: ...


def is_small(thing: str) -> bool:
    return thing != LAPTOP and OBJECTS[thing].radius <= L.SMALL


def on_the_stack(thing: str, top: str | None) -> str:
    """Where a napkin is that nobody has taken yet. `top` is the one that lies on top of it, if any."""
    return f"In its usual place, {HOME_PLACES[thing]}, {f'under the {top}' if top else 'on top'}"


def in_words(seen: list[Seen]) -> str:
    """What is on the desk, as text for the agent."""
    lines = []
    for thing in seen:
        size = "" if is_small(thing.name) else " Big."
        if thing.name != LAPTOP and OBJECTS[thing.name].flat:
            size = " Always lies flat, and needs a spot of its own."
        stuck = "" if thing.can_be_moved else " The arms can't pick this up."
        lines.append(
            f"- {thing.name}: {LAPTOP_FACT if thing.name == LAPTOP else FACTS[thing.name]}. {thing.where}.{size}{stuck}"
        )
    lines += [f"- {name}: {where}. Always stays there." for name, where in FIXED_FACTS.items()]
    return "\n".join(lines)


def spots_in_words() -> str:
    """The spots the agent may choose from, as text."""
    lines = []
    for spot in L.SPOTS.values():
        room = "" if spot.is_container else " Room for one thing."
        if spot.pair:
            room = " Room for one big thing or two small ones."
        if spot.row:
            room = f" The place for books that are put away, up to {len(spot.row)} side by side. Or else{room[9:].lower()}"
        lines.append(f"- {spot.name}: {spot.description}.{room}")
    back = sorted((s for s in L.SPOTS.values() if s.put_away or s.is_container), key=lambda s: s.position[1])
    lines.append(
        f"Along the back, from left to right: {', '.join(spot.name for spot in back)}. Only neighbours in this row are "
        "next to each other."
    )
    return "\n".join(lines)


def _free_beside(laptop_spot: str | None, thing: str, spot: str) -> list[bool]:
    """For each place on a spot: does the thing fit there beside the laptop? That is wider than the spot it is on."""
    kind, rest = OBJECTS[thing], rest_at(thing, spot)
    lying, upright = lies_there(thing, spot), rest is not None and rest is kind.upright
    places = L.release_points(spot, kind.radius, lying, upright)
    if (
        lying
    ):  # the second place in the centre is only for the left arm, which can't reach round the laptop there
        places = places[:1]
    if laptop_spot in (None, L.USUAL_PLACE):
        return [True] * len(places)
    base = L.Footprint(*L.SPOTS[laptop_spot].position[:2], *L.LAPTOP_SIZE[:2])
    half = (
        kind.height / 2 if lying else kind.radius
    )  # from side to side; a book lies with its top towards the wall
    return [base.distance(x, y) > half for x, y, _ in places]


class FakeDesk:
    """Arms that never miss, unless told to: `trouble` lists what goes wrong the first times something is moved."""

    CANNOT_LIFT = ("napkins",)
    HOLDS = MappingProxyType({"dish_tub": 4, "trash_bin": 2})

    def __init__(self, things: tuple[str, ...], trouble: Mapping[str, tuple[str, ...]] | None = None):
        self.on: dict[str, str | None] = dict.fromkeys(things)  # which spot each is on. None: not on any
        self.on[LAPTOP] = L.USUAL_PLACE
        self.moved: set[str] = set()
        self.trouble = {thing: list(reasons) for thing, reasons in (trouble or {}).items()}
        self.stopped = False

    def look(self) -> list[Seen]:
        return [
            Seen(thing, self._where(thing, spot), spot, thing not in self.CANNOT_LIFT)
            for thing, spot in self.on.items()
        ]

    def _where(self, thing: str, spot: str | None) -> str:
        if thing == LAPTOP:
            return "In its usual place, towards the right" if spot == L.USUAL_PLACE else f"On {spot}"
        if spot:
            kind, rest = OBJECTS[thing], rest_at(thing, spot)
            if not kind.lies or rest is None:
                return f"On {spot}"
            if kind.flat:
                return f"On {spot}, lying flat"
            how = {id(kind.lies): "lying flat", id(kind.upright): "standing upright"}
            return f"On {spot}, {how.get(id(rest), 'standing on its edge')}"
        if thing in NAPKINS and thing not in self.moved:
            return on_the_stack(thing, self._on_top_of(thing))
        if thing in L.HOMES and thing not in self.moved:
            return f"In its usual place, {HOME_PLACES[thing]}"
        if is_book(thing) and thing not in self.moved:
            return "Loose on the table, lying flat"
        return "Loose on the table, standing on its edge" if OBJECTS[thing].lies else "Loose on the table"

    def _on_top_of(self, thing: str) -> str | None:
        """The napkin on top of the stack, if that isn't this one."""
        top = max(name for name in NAPKINS if name in self.on and name not in self.moved)
        return None if top == thing else top

    def put(self, thing: str, spot: str) -> Outcome:
        if self.stopped:
            return Outcome(False, "stopped: the arms are frozen until someone resumes them")
        if problem := self._problem(thing, spot):
            return Outcome(False, problem)
        self.moved.add(thing)
        if self.trouble.get(thing):
            self.on[thing] = None
            return Outcome(False, self.trouble[thing].pop(0))
        self.on[thing] = spot
        if spot == L.USUAL_PLACE:
            return Outcome(True, f"the {thing} is in its usual place")
        return Outcome(True, f"the {thing} is {'in the' if L.SPOTS[spot].is_container else 'on'} {spot}")

    def _problem(self, thing: str, spot: str) -> str | None:
        if thing == LAPTOP:
            if spot not in LAPTOP_SPOTS:
                return "the laptop only fits on table_centre, table_right or usual_place"
            others = [
                other
                for other, place in self.on.items()
                if other != thing and place and (place == spot or not _free_beside(spot, other, place)[0])
            ]
            if others:
                return (
                    f"there is no room for the laptop there because of the {' and the '.join(sorted(others))}"
                )
            return None
        if spot == L.USUAL_PLACE:
            return "only the laptop can be put back in its usual place"
        if spot not in L.SPOTS:
            return f"there is no spot called {spot}"
        if thing in L.FIXED:
            return f"the {thing} has a fixed place and can't be moved"
        if thing not in self.on:
            return f"there is no {thing} on the table"
        if thing in self.CANNOT_LIFT:
            return f"I don't know how to pick up the {thing} yet"
        if thing in NAPKINS and self.on[thing] != spot:
            if thing in self.moved:
                return f"the {thing} lies flat on the table, and is too thin to get hold of again"
            if top := self._on_top_of(thing):
                return f"the {top} lies on top of the {thing}, so that one has to be taken first"
            if L.SPOTS[spot].arms == ("right",) and not L.SPOTS[spot].is_container:
                return f"the left arm can't reach {spot}, and a napkin can't be passed from hand to hand"
        others = [other for other, place in self.on.items() if place == spot and other != thing]
        beside_laptop = _free_beside(self.on[LAPTOP], thing, spot)
        if not any(beside_laptop):
            return f"there is no room for the {thing} on {spot} because of the laptop"
        if L.SPOTS[spot].is_container:
            if OBJECTS[thing].radius > L.opening(spot):
                return f"the {thing} is too big for the {spot}"
            if len(others) >= self.HOLDS[spot]:
                return f"there is no room left in the {spot} for the {thing}"
            return None
        if is_book(thing) and L.SPOTS[spot].put_away:
            if not L.SPOTS[spot].row:
                return "books are put away standing side by side, and only back_left has room for that"
            if len(others) < len(L.SPOTS[spot].row):
                return None
        shared = L.SPOTS[spot].pair and is_small(thing) and all(map(is_small, others))
        if len(others) >= (sum(beside_laptop) if shared else 1):
            return f"{spot} is already taken by the {' and the '.join(sorted(others))}"
        return None

    def stop(self) -> None:
        self.stopped = True

    def resume(self) -> None:
        self.stopped = False
