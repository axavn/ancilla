"""Small things: a fork, spoon or knife out of its cup, a pen or pencil out of its cup, and one napkin off the stack.

uv run python scripts/check_cutlery.py                 8 desks, about a minute
uv run python scripts/check_cutlery.py --tries 60 --first 100   more of them, and others

With all seven loose things out there is seldom a free spot, so here it is three. On each desk, one piece of cutlery has to
go to a random free spot. Then it lies on the table, and has to be picked up from there and go to another one. The same on
a copy of that desk with a pen or pencil, and on a third with the top napkin, which can't be picked up again. The arms see everything slightly wrong, and may
try three times. The real positions decide what counts. The pieces left in the cup lean on each other, so they shift when
one is taken out. That isn't bumping, as long as they stay in the cup.
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from check_pick import DISTURBED, WORKERS, judge

from ancilla import layout as L
from ancilla.eyes import OFF, TURNED, Eyes
from ancilla.mover import Mover
from ancilla.objects import NAPKINS, OBJECTS
from ancilla.scene import TableScene, lived_in_desk
from ancilla.simdesk import TRIES

KEPT_IN = {"cutlery": "utensil_cup", "pen": "pencil_cup"}
IN_USE = tuple(name for name, spot in L.SPOTS.items() if not spot.put_away and not spot.is_container)
KINDS = ("cutlery", "pen", "napkin")


def attempt(job: tuple[str, int]) -> list[dict]:
    """One thing on one desk: first from where it is kept, and then, unless it is a napkin, from the table."""
    kind, seed = job
    desk = lived_in_desk(np.random.default_rng(seed), loose=3)
    env, rng = TableScene(desk, seed=seed), np.random.default_rng([11, KINDS.index(kind), seed])
    pieces = [name for name, what in OBJECTS.items() if what.kept_in and what.kept_in == KEPT_IN.get(kind)]
    thing = str(rng.choice(pieces)) if pieces else NAPKINS[-1]
    mover, runs = Mover(env, Eyes(env, OFF, TURNED, seed=seed), TRIES), []
    for again in (False, True) if pieces else (False,):
        runs.append({"kind": f"{kind}, from the table" if again else kind, "seed": seed})
        runs[-1] |= one_move(env, mover, thing, free_spot(env, thing, rng))
        if not runs[-1]["there"]:
            break
    return runs


def free_spot(env: TableScene, thing: str, rng: np.random.Generator) -> str:
    """A spot with room to lay something long down, and not where the thing itself lies now."""
    spots = [spot for spot in IN_USE if thing not in NAPKINS or "left" in L.SPOTS[spot].arms]
    gaps = {
        spot: min(
            L.off_by(spot, env.middle(o), lying=True) - OBJECTS[o].radius
            for o in env.object_names
            if o != thing or not is_kept(env, o)
        )
        for spot in spots
    }
    free = [spot for spot, gap in gaps.items() if gap > 0.09]
    return str(rng.choice(free or [max(gaps, key=gaps.get)]))


def is_kept(env: TableScene, thing: str) -> bool:
    """Is it still where it is kept: in its cup, or on the stack?"""
    return env.bottom(thing) > 0.004


def one_move(env: TableScene, mover: Mover, thing: str, spot: str) -> dict:
    before, reached = {name: env.middle(name).copy() for name in env.object_names}, mover.arms.reached_for
    result = mover.put(thing, spot)
    for _ in range(50):
        mover.arms.tick()
    there, error, turned = judge(env, thing, spot)
    bumped = [
        name
        for name, old in before.items()
        if name != thing and np.linalg.norm(env.middle(name) - old) > DISTURBED and not mover.in_cup(name)
    ]
    return {
        "what": f"{thing} to {spot}",
        "there": there,
        "said": result.ok,
        "why": result.reason,
        "refused": mover.arms.reached_for == reached,
        "error": error,
        "turned": turned,
        "bumped": bumped,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tries", type=int, default=8, help="how many desks")
    parser.add_argument("--first", type=int, default=0, help="the first random start")
    args = parser.parse_args()
    began, fine = time.perf_counter(), True
    jobs = [(kind, seed) for seed in range(args.first, args.first + args.tries) for kind in KINDS]
    with ProcessPoolExecutor(WORKERS) as pool:
        runs = [run for both in pool.map(attempt, jobs) for run in both]
    for run in runs:
        wrong = run["said"] and not run["there"]
        if run["there"] and run["said"] and not run["bumped"]:
            continue
        what = "refused" if run["refused"] else "got there" if run["there"] else "failed"
        extra = ", WRONG CLAIM" if wrong else ""
        extra += f", bumped {' and '.join(run['bumped'])}" if run["bumped"] else ""
        print(f"  start {run['seed']}, {run['what']}: {what}{extra}: {run['why']}")
    for kind in dict.fromkeys(run["kind"] for run in runs):
        mine = [run for run in runs if run["kind"] == kind]
        tried = [run for run in mine if not run["refused"]]
        done = [run for run in tried if run["there"]]
        if not tried:
            continue
        fine = fine and len(done) >= 0.9 * len(tried) and not any(run["bumped"] for run in mine)
        line = f"{kind}: {len(done)} of {len(tried)} got there, {len(mine) - len(tried)} refused before touching it"
        if done:
            line += f"; {np.median([run['error'] for run in done]) * 1000:.0f} mm off typically"
            line += f", {max(run['error'] for run in done) * 1000:.0f} at most, turned up to {max(run['turned'] for run in done):.0f} degrees"
        print(line)
    wrong = sum(run["said"] and not run["there"] for run in runs)
    print(
        f"said it was there and it wasn't: {wrong}; something else bumped: {sum(bool(run['bumped']) for run in runs)}"
    )
    print(f"took {time.perf_counter() - began:.0f} s")
    print("CUTLERY OK" if fine and not wrong else "CUTLERY NOT OK")
    return 0 if fine and not wrong else 1


if __name__ == "__main__":
    sys.exit(main())
