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
from .objects import OBJECTS

# What there is to know about each object besides its name. Only facts: where it belongs is for the agent to work out.
FACTS = {
    "mug": "a mug, half full of coffee",
    "textbook": "a thick textbook",
    "bowl": "a clean, empty bowl",
    "pill_bottle": "a bottle of pills",
    "can": "an empty drink can",
    "novel": "a novel",
    "cookbook": "a cookbook",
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
    "notebook": "a notebook",
    "pencil_cup": "a cup of pencils and pens",
    "utensil_cup": "a cup with a clean fork, spoon and knife",
    "napkins": "a stack of clean napkins",
    "charger": "a phone charger, not plugged in",
}
FIXED_FACTS = {"laptop": "open, towards the right", "lamp": "in the back left corner"}

HOME_PLACES = {
    "ipad": "in the rack",
    "notebook": "in the rack",
    "utensil_cup": "at the front left edge",
    "napkins": "at the front left edge",
    "pencil_cup": "in the back right corner",
    "charger": "at the front right edge",
}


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
    return OBJECTS[thing].radius <= L.SMALL


def in_words(seen: list[Seen]) -> str:
    """What is on the desk, as text for the agent."""
    lines = []
    for thing in seen:
        size = "" if is_small(thing.name) else " Big."
        stuck = "" if thing.can_be_moved else " The arms can't pick this up."
        lines.append(f"- {thing.name}: {FACTS[thing.name]}. {thing.where}.{size}{stuck}")
    lines += [f"- {name}: {where}. Always stays there." for name, where in FIXED_FACTS.items()]
    return "\n".join(lines)


def spots_in_words() -> str:
    """The spots the agent may choose from, as text."""
    lines = []
    for spot in L.SPOTS.values():
        room = "" if spot.is_container else " Room for one thing."
        if spot.pair:
            room = " Room for one big thing or two small ones."
        lines.append(f"- {spot.name}: {spot.description}.{room}")
    return "\n".join(lines)


class FakeDesk:
    """Arms that never miss, unless told to: `trouble` lists what goes wrong the first times something is moved."""

    CANNOT_LIFT = ("bowl", "napkins")
    HOLDS = MappingProxyType({"dish_tub": 4, "trash_bin": 2})

    def __init__(self, things: tuple[str, ...], trouble: Mapping[str, tuple[str, ...]] | None = None):
        self.on: dict[str, str | None] = dict.fromkeys(things)  # which spot each is on. None: not on any
        self.moved: set[str] = set()
        self.trouble = {thing: list(reasons) for thing, reasons in (trouble or {}).items()}
        self.stopped = False

    def look(self) -> list[Seen]:
        return [
            Seen(thing, self._where(thing, spot), spot, thing not in self.CANNOT_LIFT)
            for thing, spot in self.on.items()
        ]

    def _where(self, thing: str, spot: str | None) -> str:
        if spot:
            return f"On {spot}"
        if thing in L.HOMES and thing not in self.moved:
            return f"In its usual place, {HOME_PLACES[thing]}"
        return "Loose on the table, standing on its edge" if OBJECTS[thing].lies else "Loose on the table"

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
        return Outcome(True, f"the {thing} is {'in the' if L.SPOTS[spot].is_container else 'on'} {spot}")

    def _problem(self, thing: str, spot: str) -> str | None:
        if spot not in L.SPOTS:
            return f"there is no spot called {spot}"
        if thing in L.FIXED:
            return f"the {thing} has a fixed place and can't be moved"
        if thing not in self.on:
            return f"there is no {thing} on the table"
        if thing in self.CANNOT_LIFT:
            return f"I don't know how to pick up the {thing} yet"
        others = [other for other, place in self.on.items() if place == spot and other != thing]
        if L.SPOTS[spot].is_container:
            if OBJECTS[thing].radius > L.opening(spot):
                return f"the {thing} is too big for the {spot}"
            if len(others) >= self.HOLDS[spot]:
                return f"there is no room left in the {spot} for the {thing}"
            return None
        shared = L.SPOTS[spot].pair and is_small(thing) and all(map(is_small, others))
        if len(others) >= (2 if shared else 1):
            return f"{spot} is already taken by the {' and the '.join(sorted(others))}"
        return None

    def stop(self) -> None:
        self.stopped = True

    def resume(self) -> None:
        self.stopped = False
