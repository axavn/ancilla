"""Step 7: the arms see things slightly wrong. Does it still work, and does looking again and trying again help?

uv run python scripts/check_eyes.py                 50 messy desks with the usual errors, 3 minutes
uv run python scripts/check_eyes.py --off 8 --turned 4   larger errors: millimetres and degrees
uv run python scripts/check_eyes.py --tries 10 --first 100   fewer desks, and others

On each desk, one random loose thing has to go to a random free spot. Every run is judged twice by the real positions:
after the first attempt, and after at most three. So both come from the same desks and the same first look.
"""

import argparse
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from check_grips import OPEN_SPOTS
from check_pick import DISTURBED, WORKERS, judge, makes_sense

from ancilla import layout as L
from ancilla.eyes import OFF, TURNED, Eyes
from ancilla.mover import Mover
from ancilla.objects import OBJECTS
from ancilla.scene import TableScene
from ancilla.simdesk import TRIES


def attempt(job) -> dict:
    seed, off, turned = job
    env, rng = TableScene(seed=seed), np.random.default_rng([7, seed])
    thing = str(rng.choice([name for name in env.object_names if name not in L.HOMES]))
    before = {name: env.object_pose(name)[0].copy() for name in (*env.object_names, "laptop")}
    gaps = {
        spot: min(L.off_by(spot, at, OBJECTS[thing].radius) for o, at in before.items() if o != thing)
        for spot in OPEN_SPOTS
        if makes_sense(thing, spot)
    }
    free = [spot for spot, gap in gaps.items() if gap > OBJECTS[thing].radius + 0.04]
    spot = str(rng.choice(free or [max(gaps, key=gaps.get)]))
    mover = Mover(env, Eyes(env, off, turned, seed=seed), TRIES)
    after: list[dict] = []

    def look_first(look=mover.look) -> None:
        if after or mover.arms.reached_for:
            after.append(state())
        look()

    def state() -> dict:
        moved = [
            name
            for name, old in before.items()
            if name != thing and np.linalg.norm(env.object_pose(name)[0] - old) > DISTURBED
        ]
        return {"there": judge(env, thing, spot)[0], "bumped": moved}

    mover.look = look_first
    result = mover.put(thing, spot)
    for _ in range(50):
        mover.arms.tick()
    after.append({**state(), "error": judge(env, thing, spot)[1]})
    return {
        "seed": seed,
        "thing": thing,
        "spot": spot,
        "said": result.ok,
        "why": result.reason,
        "refused": not mover.arms.reached_for,
        "after": after,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--off", type=float, default=OFF * 1000, help="typical error in millimetres")
    parser.add_argument("--turned", type=float, default=TURNED, help="typical error in degrees")
    parser.add_argument("--tries", type=int, default=50, help="how many desks")
    parser.add_argument("--first", type=int, default=0, help="the first random start")
    args = parser.parse_args()
    began = time.perf_counter()
    jobs = [(seed, args.off / 1000, args.turned) for seed in range(args.first, args.first + args.tries)]
    with ProcessPoolExecutor(WORKERS) as pool:
        runs = list(pool.map(attempt, jobs))

    refused = [run for run in runs if run["refused"]]
    went = [run for run in runs if not run["refused"]]
    once, finally_ = (sum(run["after"][k]["there"] for run in went) for k in (0, -1))
    wrong = [run for run in runs if run["said"] and not run["after"][-1]["there"]]
    modest = [run for run in runs if run["after"][-1]["there"] and not run["said"]]
    bumped = [run for run in runs if run["after"][-1]["bumped"]]
    print(f"errors of about {args.off:g} mm (each way) and {args.turned:g} degrees")
    for run in runs:
        there, count = run["after"][-1]["there"], len(run["after"])
        if there and count == 1 and run not in modest + bumped:
            continue
        print(
            f"  start {run['seed']}, {run['thing']} to {run['spot']}: "
            f"{'refused' if run['refused'] else 'got there' if there else 'failed'}"
            f"{'' if run['refused'] else f' after {count}'}"
            f"{', WRONG CLAIM' if run in wrong else ''}"
            f"{', but said it was not' if run in modest else ''}"
            f"{', bumped ' + ' and '.join(run['after'][-1]['bumped']) if run in bumped else ''}: {run['why']}"
        )
    errors = [run["after"][-1]["error"] * 1000 for run in went if run["after"][-1]["there"]]
    print(f"\n{len(runs)} moves: {len(refused)} refused before anything was touched, {len(went)} tried")
    print(f"  worked at the first attempt: {once} of {len(went)}")
    print(f"  worked within {TRIES}, with a new look each time: {finally_} of {len(went)}")
    print(f"  attempts needed: {dict(sorted(Counter(len(run['after']) for run in went).items()))}")
    if errors:
        print(f"  distance from the spot: {np.median(errors):.0f} mm typical, {max(errors):.0f} mm worst")
    print(
        f"  said it was there and it wasn't: {len(wrong)}; the other way round: {len(modest)}; something else bumped: {len(bumped)}"
    )
    print(f"took {time.perf_counter() - began:.0f} s")
    ok = finally_ >= once and not wrong
    print("STEP 7 OK" if ok else "STEP 7 NOT OK")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
