"""Step 9: cutlery and pens handed from one arm to the other in mid-air.

uv run python scripts/check_passing.py            12 desks (about a minute)
    --first 100          number of the first desk, to use ones that nothing was tuned on

On each desk, with three other loose things, one piece of cutlery or a pen has to go from its cup to a free spot that only
the other arm can reach. If it can't be handed over in the air, it is set down in the middle and picked up again, which
counts here as not handed over. The arms get one try. The real positions decide what counts.
"""

import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

CUPS = ("utensil_cup", "pencil_cup")


def one_desk(seed: int) -> dict:
    from check_cutlery import free_spot
    from check_pick import judge

    from ancilla import layout as L
    from ancilla.eyes import OFF, TURNED, Eyes
    from ancilla.mover import Mover
    from ancilla.objects import OBJECTS
    from ancilla.scene import TableScene, lived_in_desk

    rng, cup = np.random.default_rng([13, seed]), CUPS[seed % 2]
    env = TableScene(lived_in_desk(np.random.default_rng(seed), loose=3), seed=seed)
    thing = str(rng.choice([name for name, kind in OBJECTS.items() if kind.kept_in == cup]))
    side = np.sign(env.middle(cup)[1])
    spots = [
        name
        for name, spot in L.SPOTS.items()
        if not spot.put_away and not spot.is_container and spot.position[1] * side < -0.1
    ]
    mover = Mover(env, Eyes(env, OFF, TURNED, seed=seed), 1)
    handed, pass_on = [], mover.passing.pass_on

    def watched(*args):
        handed.append(pass_on(*args))
        return handed[-1]

    mover.passing.pass_on = watched
    spot, clock = free_spot(env, thing, rng, spots), time.perf_counter()
    result = mover.put(thing, spot)
    for _ in range(50):
        mover.arms.tick()
    there, error, _ = judge(env, thing, spot)
    return {
        "handed": bool(handed) and handed[-1] is None,
        "tried": bool(handed),
        "there": there,
        "claimed": result.ok,
        "why": f"{seed} {thing} to {spot}: {result.reason}"
        + (f" (in the air: {handed[-1].reason})" if handed and handed[-1] else "")
        + ("" if there else f" (really {error * 1000:.0f} mm off)"),
        "refused": mover.arms.reached_for == 0,
        "seconds": env.data.time,
        "clock": time.perf_counter() - clock,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tries", type=int, default=12)
    parser.add_argument("--first", type=int, default=0)
    args = parser.parse_args()
    with ProcessPoolExecutor(6, mp_context=multiprocessing.get_context("spawn")) as pool:
        runs = list(pool.map(one_desk, range(args.first, args.first + args.tries)))
    tried = [run for run in runs if run["tried"]]
    good = [run for run in tried if run["handed"] and run["there"]]
    wrong = [run for run in runs if run["claimed"] and not run["there"]]
    print(
        f"handed over in the air and put in place: {len(good)} of {len(tried)}; "
        f"{sum(run['refused'] for run in runs)} refused before touching anything, {len(wrong)} wrong claims"
    )
    if good:
        print(
            f"{np.mean([r['seconds'] for r in good]):.0f} s of moving, {np.mean([r['clock'] for r in good]):.0f} s on the clock"
        )
    for run in runs:
        if run not in good:
            print(f"   {run['why']}")
    print("PASSING OK" if tried and len(good) >= 0.8 * len(tried) and not wrong else "PASSING NOT OK")


if __name__ == "__main__":
    main()
