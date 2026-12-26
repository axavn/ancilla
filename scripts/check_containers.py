"""Can the tub and the bin hold several things?   uv run python scripts/check_containers.py [--tries 2]

Every try starts from a random table with all the objects out, then puts the mug, pill bottle and can into
the same container one after another, in every possible order. Afterwards the script looks for itself.
The tub has to hold all three. The bin is narrow, so things pile up and it may truthfully say it is full.
"""

import argparse
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations

import numpy as np
from check_pick import WORKERS, fresh_table

from ancilla import layout as L
from ancilla.mover import Mover
from ancilla.objects import OBJECTS
from ancilla.scene import random_start

THINGS = ("mug", "pill_bottle", "can")


def fill(job) -> dict:
    container, order, seed = job
    env = fresh_table(tuple(OBJECTS))
    for name, (x, y, turn) in random_start(env.object_names, np.random.default_rng(seed)).items():
        env.place(name, (x, y, 0.001), turn)
    mover, said = Mover(env), []
    for thing in order:
        said.append(mover.put(thing, container))
    for _ in range(50):
        mover.arms.tick()
    inside = [L.is_inside(container, env.object_pose(thing)[0]) for thing in order]
    lean = [env.object_pose(thing)[1] for thing in order]
    return {
        "container": container,
        "order": order,
        "seed": seed,
        "said": [result.ok for result in said],
        "inside": inside,
        "standing": sum(bool(i and tilt < 10) for i, tilt in zip(inside, lean, strict=True)),
        "reasons": [result.reason for result in said if not result.ok],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tries", type=int, default=2, help="random tables for each order")
    args = parser.parse_args()
    began = time.perf_counter()
    jobs = [
        (container, order, 10 * i + k)
        for container in ("dish_tub", "trash_bin")
        for i, order in enumerate(permutations(THINGS))
        for k in range(args.tries)
    ]
    with ProcessPoolExecutor(WORKERS) as pool:
        runs = list(pool.map(fill, jobs))
    for container in ("dish_tub", "trash_bin"):
        mine = [run for run in runs if run["container"] == container]
        full = sum(all(run["inside"]) for run in mine)
        print(f"\n{container}: all three went in {full} of {len(mine)} times")
        print(
            f"  in the end {sum(run['standing'] for run in mine)} of {3 * len(mine)} were still standing up"
        )
        for reason, count in Counter(r for run in mine for r in run["reasons"]).most_common():
            print(f"  {count} x {reason}")
    wrong = [run for run in runs if run["said"] != run["inside"]]
    for run in wrong:
        print(f"  LOOK AT {run}")
    print(f"\ntook {time.perf_counter() - began:.0f} s")
    full = [reason for run in runs for reason in run["reasons"] if "no room left in the trash_bin" in reason]
    ok = not wrong and sum(map(len, (run["reasons"] for run in runs))) == len(full)
    print("CONTAINERS OK" if ok else "CONTAINERS NOT OK")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
