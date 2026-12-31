"""Step 8: things measured with the tape measure, by both arms.

uv run python scripts/check_measuring.py            12 things on their own desks (about a minute)
    --others 3           how many other loose things are on the desk
    --off 8 --turned 4   how wrong the arms see things (mm and degrees); normally 4 and 2
    --first 100          number of the first desk, to use ones that nothing was tuned on

The answer comes off the tape. It is compared here with the real size, which the arms never use as an answer.
"""

import argparse
import multiprocessing
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

THINGS = ("textbook", "calculator", "eraser", "gum", "novel", "cookbook")
GOOD = 0.003  # metres


def one_thing(job: tuple[int, int, float, float]) -> dict:
    from ancilla import layout as L
    from ancilla.eyes import Eyes
    from ancilla.grips import solid_size
    from ancilla.measuring import LENGTHWAYS, SIDEWAYS, TOOL
    from ancilla.objects import FOR_THE_FILM, OBJECTS
    from ancilla.scene import TableScene
    from ancilla.simdesk import SimDesk

    seed, others, off, turned = job
    rng, thing = np.random.default_rng(seed), THINGS[seed % len(THINGS)]
    rest = [
        name
        for name in OBJECTS
        if name not in (thing, TOOL, "laptop", *L.HOMES, *FOR_THE_FILM) and not OBJECTS[name].kept_in
    ]
    names = (thing, TOOL, *map(str, rng.choice(rest, others, replace=False)))
    env = TableScene(names, seed=seed)
    direction = (SIDEWAYS, LENGTHWAYS)[seed // len(THINGS) % 2]
    desk = SimDesk(env, eyes=Eyes(env, off / 1000, turned))
    before, clock, reached = env.middle(thing)[:2].copy(), time.perf_counter(), desk.mover.arms.reached_for
    outcome = desk.measure(thing, direction)
    if not outcome.ok and "table_centre" in outcome.reason and desk.put(thing, "table_centre").ok:
        before = env.middle(thing)[:2].copy()  # what the agent does when it is told so
        outcome = desk.measure(thing, direction)
    rotation, size = env.rotation(thing), solid_size(thing)
    axis = int(np.argmax(np.abs(rotation[1 if direction == SIDEWAYS else 0])))
    read = re.search(r"is ([\d.]+) cm", outcome.reason)
    return {
        "ok": outcome.ok,
        "off": abs(float(read[1]) / 100 - size[axis]) if outcome.ok and read else float("nan"),
        "moved": float(np.hypot(*(env.middle(thing)[:2] - before))),
        "refused": desk.mover.arms.reached_for == reached,
        "why": f"{seed} {thing} {direction} (really {size[axis] * 100:.1f} cm): {outcome.reason}",
        "seconds": env.data.time,
        "clock": time.perf_counter() - clock,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tries", type=int, default=6)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--others", type=int, default=0)
    parser.add_argument("--off", type=float, default=4.0)
    parser.add_argument("--turned", type=float, default=2.0)
    args = parser.parse_args()
    jobs = [(seed, args.others, args.off, args.turned) for seed in range(args.first, args.first + args.tries)]
    with ProcessPoolExecutor(6, mp_context=multiprocessing.get_context("spawn")) as pool:
        runs = list(pool.map(one_thing, jobs))
    refused = [run for run in runs if not run["ok"] and run["refused"]]
    tried = [run for run in runs if run not in refused]
    read = [run for run in tried if run["ok"]]
    good = [run for run in read if run["off"] <= GOOD]
    for run in runs:
        print(f"   {run['why']}; moved it {run['moved'] * 1000:.0f} mm")
    print(
        f"measured {len(good)} of {len(tried)} right within {GOOD * 1000:.0f} mm, {len(refused)} refused before touching anything, "
        f"{len(read) - len(good)} wrong readings"
    )
    if read:
        print(
            f"off by {np.mean([r['off'] for r in read]) * 1000:.1f} mm on average, {max(r['off'] for r in read) * 1000:.1f} at most; "
            f"{np.mean([r['seconds'] for r in read]):.0f} s of moving, {np.mean([r['clock'] for r in read]):.0f} s on the clock"
        )
    print(
        "MEASURING OK"
        if good and len(good) == len(read) and len(good) >= 0.8 * len(tried)
        else "MEASURING NOT OK"
    )


if __name__ == "__main__":
    main()
