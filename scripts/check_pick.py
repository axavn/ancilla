"""Step 3: how often does one arm really move the can to where it was asked to?

uv run python scripts/check_pick.py

Every try starts from a different random table, with the can on the working arm's half and not already on
the spot. Afterwards the script waits another second and judges the result for itself, without trusting
what the arm said.
"""

import gc
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ancilla import layout as L
from ancilla.mover import ON_SPOT, UPRIGHT, Mover
from ancilla.objects import OBJECTS
from ancilla.scene import TableScene, random_start

WORKERS = 6
TRIES = 4  # for each arm, spot and kind of table
DISTURBED = 0.01  # another object that moves this far was bumped


def attempt(job) -> dict:
    gc.collect()  # robosuite scenes refer to themselves, so Python doesn't free the last one by itself
    arm, spot, seed, crowded = job
    env = TableScene(objects=tuple(OBJECTS) if crowded else ("can",), seed=seed)
    env.reset()
    goal, rng = np.array(L.SPOTS[spot].position), np.random.default_rng(seed)
    while True:
        start = random_start(env.object_names, rng)
        x, y, _ = start["can"]
        if (y < 0) == (arm == "left") and np.linalg.norm((x, y) - goal[:2]) > 0.05:
            break
    for name, (x, y, turn) in start.items():
        env.place(name, (x, y, 0.001), turn)
    mover = Mover(env)
    before = {name: env.object_pose(name)[0].copy() for name in env.object_names}
    result = mover.move(arm, "can", spot)

    for _ in range(50):
        mover.arms.tick()
    position, lean = env.object_pose("can")
    if L.SPOTS[spot].is_container:
        there = L.is_inside(spot, position)
    else:
        there = np.linalg.norm(position - goal) < ON_SPOT and lean < UPRIGHT
    bumped = [
        name
        for name, start in before.items()
        if name != "can" and np.linalg.norm(env.object_pose(name)[0] - start) > DISTURBED
    ]
    return {
        "arm": arm,
        "spot": spot,
        "seed": seed,
        "said": result.ok,
        "there": bool(there),
        "reason": result.reason,
        "error": float(np.linalg.norm((position - goal)[:2])),
        "seconds": result.seconds,
        "touched": bool(np.linalg.norm(position - before["can"]) > DISTURBED),
        "bumped": bumped,
    }


def report(title: str, runs: list[dict]) -> None:
    good = [run for run in runs if run["there"]]
    set_down = [run["error"] * 1000 for run in good if not L.SPOTS[run["spot"]].is_container]
    print(f"\n{title}: {len(good)} of {len(runs)} cans ended up where asked")
    print(f"  distance from the spot: {np.median(set_down):.1f} mm typical, {max(set_down):.1f} mm worst")
    print(
        f"  time: {np.median([r['seconds'] for r in good]):.0f} s typical, {max(r['seconds'] for r in good):.0f} s worst"
    )
    print(f"  arm's own verdict was wrong: {sum(r['said'] != r['there'] for r in runs)} times")
    print(f"  other objects bumped: {sum(bool(r['bumped']) for r in runs)} times")
    refused = Counter(r["reason"] for r in runs if not r["there"] and not r["touched"])
    if refused:
        print(f"  refused without touching the can: {sum(refused.values())}")
        for reason, count in refused.most_common():
            print(f"    {count} x {reason}")
    for run in runs:
        if (not run["there"] and run["touched"]) or run["said"] != run["there"] or run["bumped"]:
            print(
                f"  LOOK AT seed {run['seed']}: {run['arm']} arm, {run['spot']}: {run['reason']}; bumped {run['bumped']}"
            )


def main() -> int:
    began = time.perf_counter()
    pairs = [(arm, spot.name) for spot in L.SPOTS.values() for arm in spot.arms]
    jobs = [
        (arm, spot, 100 * i + k, crowded)
        for crowded in (False, True)
        for i, (arm, spot) in enumerate(pairs)
        for k in range(TRIES)
    ]
    with ProcessPoolExecutor(WORKERS) as pool:
        runs = list(pool.map(attempt, jobs))
    alone, crowded = runs[: len(runs) // 2], runs[len(runs) // 2 :]
    print(f"{len(pairs)} pairs of arm and spot, {TRIES} tries each")
    report("Can alone on the table", alone)
    report("With the other four objects around", crowded)
    print(f"\ntook {time.perf_counter() - began:.0f} s")
    honest = all(run["said"] == run["there"] for run in runs)
    ok = all(run["there"] for run in alone) and honest
    print("STEP 3 OK" if ok else "STEP 3 NOT OK")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
