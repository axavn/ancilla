"""Step 9: both arms at work at the same time. Do they stay clear of each other, and is it any faster?

uv run python scripts/check_together.py             3 messy desks, each tidied twice, about 4 minutes
uv run python scripts/check_together.py --tries 20 --first 100   more desks, and others

Every loose thing has to be put away, on a full desk that the arms see a few millimetres wrong. Each desk is done once with
the arms taking turns and once with both at the same time, with the same list. No language model is involved. What was moved is
judged by the real positions. The arms may never touch each other: that is looked at 50 times a second.
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from check_pick import WORKERS, judge

from ancilla import layout as L
from ancilla import together as T
from ancilla.eyes import OFF, TURNED, Eyes
from ancilla.mover import Mover
from ancilla.objects import OBJECTS, is_book
from ancilla.scene import TableScene
from ancilla.simdesk import TRIES
from ancilla.traffic import Traffic

PUT_AWAY = ("back_right_corner", "back_left_corner", "back_right", "left_side", "right_side")
ON_THE_FLOOR = -0.05
NEAR = 0.20  # metres. Further apart than this doesn't matter


def tidy(env: TableScene, seed: int) -> list[tuple[str, str]]:
    """A place for each loose thing: the can in the bin, books in the row, and the rest wherever there is room."""
    rng, moves = np.random.default_rng([9, seed]), []
    room = {spot: 2.0 for spot in PUT_AWAY}
    for thing in rng.permutation([name for name in env.object_names if name not in L.HOMES]):
        thing = str(thing)
        if thing == "can" or is_book(thing):
            moves.append((thing, "trash_bin" if thing == "can" else "back_left"))
            continue
        needs = 1 if OBJECTS[thing].radius <= L.SMALL else 2
        spots = [spot for spot, left in room.items() if left >= needs]
        if spots:
            moves.append((thing, str(rng.choice(spots))))
            room[moves[-1][1]] -= needs
    return moves


def apart(traffic: Traffic) -> float:
    """How far apart the arms are at least, load included: the distance between the balls that cover them.

    MuJoCo has a function for this, but for two meshes that are 5 cm apart it now and then answers 0.
    """
    left, right = (traffic.outlines[arm].sweep([traffic.where(arm)[None]]) for arm in L.ARMS)
    gaps = np.linalg.norm(left.middles[0][:, None] - right.middles[0][None], axis=2)
    return float((gaps - left.radii[:, None] - right.radii[None]).min())


def attempt(job: tuple[int, bool]) -> dict:
    seed, take_turns = job
    env = TableScene(seed=seed)
    moves = tidy(env, seed)
    mover = Mover(env, Eyes(env, OFF, TURNED, seed=seed), TRIES)
    together, touched = T.Together(mover, take_turns), []
    model, data = mover.arms.model, mover.arms.data
    side = np.array([model.body(b).name.split("/")[0] for b in model.geom_bodyid])
    closest = NEAR

    def watch() -> None:
        nonlocal closest
        if mover.arms.traffic is None:  # carrying something between them, they may touch
            return
        whose = {
            thing: arm for arm, thing in mover.holding.items() if thing
        }  # what a hand holds counts as that arm
        for contact in data.contact[: data.ncon]:
            sides = {whose.get(side[g], side[g]) for g in (contact.geom1, contact.geom2)}
            if contact.dist < 0 and sides == {"left", "right"}:
                touched.append(round(data.time, 2))
        if round(data.time * 50) % 5 == 0:
            closest = min(closest, apart(together.traffic))

    began = time.perf_counter()
    jobs = together.do(moves, watch)
    for _ in range(50):
        mover.arms.tick()
    return {
        "seed": seed,
        "moves": len(moves),
        "there": sum(judge(env, thing, spot)[0] for thing, spot in moves),
        "wrong": [job.thing for job in jobs if job.result.ok and not judge(env, job.thing, job.spot)[0]],
        "fell": [name for name in env.object_names if env.object_pose(name)[0][2] < ON_THE_FLOOR],
        "why": {f"{job.thing} to {job.spot}": job.result.reason for job in jobs if not job.result.ok},
        "seconds": max((job.seconds for job in jobs), default=0.0),
        "both": together.both_moving,
        "touched": touched,
        "closest": closest,
        "clock": time.perf_counter() - began,
    }


def show(a: dict, b: dict) -> None:
    """One desk: taking turns, and both at once."""
    print(
        f"desk {a['seed']}: taking turns {a['seconds']:.0f} s, {a['there']} of {a['moves']} moved;"
        f" both at once {b['seconds']:.0f} s, {b['there']} of {b['moves']}",
        flush=True,
    )
    for name, run in (("taking turns", a), ("both at once", b)):
        for move, why in run["why"].items():
            print(f"    {name}, {move}: {why}")
        for thing in run["wrong"]:
            print(f"    {name}: WRONG CLAIM about the {thing}")
        for thing in run["fell"]:
            print(f"    {name}: the {thing} fell off the table")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tries", type=int, default=3, help="how many desks")
    parser.add_argument("--first", type=int, default=0, help="the first random start")
    args = parser.parse_args()
    began = time.perf_counter()
    jobs = [(seed, turns) for seed in range(args.first, args.first + args.tries) for turns in (True, False)]
    runs = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for run in pool.map(attempt, jobs):
            runs.append(run)
            if len(runs) % 2 == 0:
                show(*runs[-2:])
    turns, both = runs[::2], runs[1::2]
    for name, group in (("taking turns", turns), ("both at once", both)):
        print(
            f"{name}: {sum(r['there'] for r in group)} of {sum(r['moves'] for r in group)} moved in"
            f" {sum(r['seconds'] for r in group):.0f} s"
        )
    touched, wrong = [r["seed"] for r in both if r["touched"]], sum(len(r["wrong"]) for r in runs)
    print(
        f"both arms moving: {sum(r['both'] for r in both):.0f} s. Desks where they touched: {touched or 'none'}."
        f" They stayed at least {min(r['closest'] for r in both) * 100:.1f} cm apart"
    )
    print(f"wrong claims: {wrong}, fell off the table: {sum(len(r['fell']) for r in runs)}")
    print(f"took {time.perf_counter() - began:.0f} s")
    ok = not touched and not wrong and sum(r["there"] for r in both) >= 0.9 * sum(r["there"] for r in turns)
    print("STEP 9 OK" if ok else "STEP 9 NOT OK")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
