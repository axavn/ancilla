"""The desk with the two simulated arms, for the agent."""

from math import hypot

from . import layout as L
from .desk import HOME_PLACES, LAPTOP, Outcome, Seen, on_the_stack
from .eyes import OFF, TURNED, Eyes
from .grips import grips
from .mover import Mover, OnTick
from .napkins import on_stack, on_top_of
from .objects import OBJECTS
from .scene import TableScene

TRIES = 3  # how often to go for something before telling the agent that it didn't work
AT_HOME = 0.03  # something this close to where it lives hasn't been moved


class SimDesk:
    def __init__(self, env: TableScene, on_tick: OnTick = None, eyes: Eyes | None = None):
        """Without `eyes` of your own, it sees everything slightly wrong, as a real robot does."""
        self.mover, self.on_tick = Mover(env, eyes or Eyes(env, OFF, TURNED), TRIES), on_tick

    def look(self) -> list[Seen]:
        self.mover.look()
        return [*(self._see(thing) for thing in self.mover.eyes.object_names), self._see_laptop()]

    def _see_laptop(self) -> Seen:
        both = self.mover.both
        if both.carrying:
            return Seen(LAPTOP, "In both hands")
        spot = both.spot()
        if spot == L.USUAL_PLACE:
            return Seen(LAPTOP, "In its usual place, towards the right", spot)
        here = both.place()
        nearest = min(L.SPOTS, key=lambda name: L.off_by(name, (here.x, here.y)))
        return Seen(LAPTOP, f"On {spot}" if spot else f"Loose on the table, near {nearest}", spot)

    def _see(self, thing: str) -> Seen:
        spot = self.mover.spot_of(thing)
        return Seen(thing, self._where(thing, spot), spot, bool(grips(thing)))

    def _where(self, thing: str, spot: str | None) -> str:
        for arm, held in self.mover.holding.items():
            if held == thing:
                return f"In the {arm} hand"
        eyes = self.mover.eyes
        if on_stack(eyes, thing):
            return on_the_stack(thing, on_top_of(eyes, thing))
        if self.mover.in_cup(thing):
            return f"In the {OBJECTS[thing].kept_in}"
        posture = self.mover.posture(thing)
        resting = f", {posture}" if posture else ""
        if spot:
            return f"On {spot}{resting}"
        x, y, z = eyes.middle(thing)
        if z < -0.05:
            return "On the floor, out of reach"
        if thing in L.HOMES and hypot(x - L.HOMES[thing][0], y - L.HOMES[thing][1]) < AT_HOME:
            return f"In its usual place, {HOME_PLACES[thing]}"
        away, nearest = min((L.off_by(name, (x, y)), name) for name in L.SPOTS)
        return f"Loose on the table{resting}, {away * 100:.0f} cm from {nearest}"

    def put(self, thing: str, spot: str) -> Outcome:
        result = self.mover.put(thing, spot, self.on_tick)
        return Outcome(result.ok, result.reason)

    def stop(self) -> None:
        self.mover.arms.stop()

    def resume(self) -> None:
        self.mover.arms.resume()

    @property
    def stopped(self) -> bool:
        return self.mover.arms.stopped
