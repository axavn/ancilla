"""The desk with the two simulated arms, for the agent."""

from math import hypot

from . import layout as L
from .desk import HOME_PLACES, Outcome, Seen
from .grips import grips
from .mover import Mover, OnTick
from .scene import TableScene

AT_HOME = 0.03  # something this close to where it lives hasn't been moved


class SimDesk:
    def __init__(self, env: TableScene, on_tick: OnTick = None):
        self.mover, self.on_tick = Mover(env), on_tick

    def look(self) -> list[Seen]:
        return [self._see(thing) for thing in self.mover.env.object_names]

    def _see(self, thing: str) -> Seen:
        spot = self.mover.spot_of(thing)
        return Seen(thing, self._where(thing, spot), spot, bool(grips(thing)))

    def _where(self, thing: str, spot: str | None) -> str:
        for arm, held in self.mover.holding.items():
            if held == thing:
                return f"In the {arm} hand"
        if spot:
            return f"On {spot}"
        x, y, z = self.mover.env.middle(thing)
        if z < -0.05:
            return "On the floor, out of reach"
        if thing in L.HOMES and hypot(x - L.HOMES[thing][0], y - L.HOMES[thing][1]) < AT_HOME:
            return f"In its usual place, {HOME_PLACES[thing]}"
        away, nearest = min((L.off_by(name, (x, y)), name) for name in L.SPOTS)
        posture = self.mover.posture(thing)
        return f"Loose on the table{f', {posture}' if posture else ''}, {away * 100:.0f} cm from {nearest}"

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
