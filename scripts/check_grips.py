"""Step 5: do the grips that were worked out from the shapes really work?

uv run python scripts/check_grips.py          both arms lift every object and hold it up for 5 seconds
uv run python scripts/check_grips.py --desk   every object, moved on a full, lived-in desk
uv run python scripts/check_grips.py --flat   books that lie flat are stood up and put somewhere else
uv run python scripts/check_grips.py mouse    only these objects; works with --desk and --flat too

Each takes about a minute. --tries does more of them, from other random starts. As in step 3, the real positions
are judged one second later, without trusting what the arm said.
"""

import argparse
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from check_pick import DISTURBED, WORKERS, judge, makes_sense

from ancilla import layout as L
from ancilla.flat import SQUARE
from ancilla.grips import grips
from ancilla.mover import THINNEST, Mover
from ancilla.objects import OBJECTS, is_book
from ancilla.scene import TableScene, lived_in_desk

HOLD = 5.0  # seconds
SLID = 0.005  # further than this in the fingers while it is held up counts as slipping
# Cutlery and napkins aren't taken from above like the rest: see check_cutlery.py.
KNOWN = tuple(name for name, kind in OBJECTS.items() if grips(name) and not kind.flat)
BOOKS = tuple(name for name in KNOWN if OBJECTS[name].lies and OBJECTS[name].core > THINNEST / 2)
OPEN_SPOTS = tuple(name for name, spot in L.SPOTS.items() if not spot.is_container)


def reaches(thing: str) -> tuple[str, ...]:
    """The arms that can get to it where it starts: only the nearer one if it has a home."""
    if thing not in L.HOMES or thing == "charger":
        return L.ARMS
    return ("left",) if L.HOMES[thing][1] < 0 else ("right",)


def hold(job) -> dict:
    """Lift it, wait 5 seconds, and see how far it has slid or swung in the fingers."""
    thing, arm, seed = job
    env, rng = TableScene((thing,), seed=seed), np.random.default_rng(seed)
    side = -1 if arm == "left" else 1
    while (
        thing not in L.HOMES or thing == "charger"
    ):  # the rest is held from its home: the iPad can't stand alone
        x, y = rng.uniform(0.05, 0.40), side * rng.uniform(0.15, 0.45)
        if L.can_start_at(x, y, OBJECTS[thing].radius):
            env.place(thing, (x, y, 0.001), rng.uniform(-np.pi, np.pi))
            break
    mover = Mover(env)
    refused = mover._refused(arm, thing, f"{arm}_side", None) or mover._pick(arm, thing, None)
    if refused:
        return {"thing": thing, "ok": False, "why": f"{arm} arm: {refused.reason}"}
    raised = mover.arms.follow(arm, "up", lambda planner, q: planner.up(q))
    solver, data = mover.arms.arms[arm].solver, env.data

    def in_hand() -> np.ndarray:
        hand = data.site_xmat[solver.site].reshape(3, 3)
        middle = env.middle(thing) + (0, 0, L.TABLE_HEIGHT)
        return np.append(hand.T @ (middle - data.site_xpos[solver.site]), hand.T @ env.rotation(thing))

    before, end = in_hand(), data.time + HOLD
    while data.time < end:
        mover.arms.tick()
    after = in_hand()
    slid = float(np.linalg.norm(after[:3] - before[:3]))
    cosine = (np.trace(before[3:].reshape(3, 3).T @ after[3:].reshape(3, 3)) - 1) / 2
    swung = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    height = env.bottom(thing)
    ok = raised.ok and slid < SLID and height > 0.05
    why = f"{arm} arm: slid {slid * 1000:.1f} mm, {height * 100:.0f} cm up, {raised.reason}"
    return {"thing": thing, "ok": ok, "why": why, "slid": slid, "swung": swung}


def carry_out(env: TableScene, thing: str, spot: str) -> dict:
    """Give the command and judge what really happened."""
    before = {name: env.object_pose(name)[0].copy() for name in (*env.object_names, "laptop")}
    mover = Mover(env)
    result = mover.put(thing, spot)
    for _ in range(50):
        mover.arms.tick()
    there, error, turned = judge(env, thing, spot)
    bumped = [
        name
        for name, old in before.items()
        if name != thing
        and np.linalg.norm(env.object_pose(name)[0] - old) > DISTURBED
        and not (OBJECTS[name].kept_in == thing and mover.in_cup(name))  # it goes along with its cup
    ]
    touched = bool(np.linalg.norm(env.object_pose(thing)[0] - before[thing]) > DISTURBED)
    touched = touched or thing in mover.holding.values()  # stuck in a hand is no refusal, even barely lifted
    return {
        "thing": thing,
        "spot": spot,
        "said": result.ok,
        "there": there,
        "why": result.reason,
        "error": error,
        "turned": turned,
        "touched": touched,
        "on_edge": is_book(thing)
        and mover.posture(thing) in ("standing on its edge", "standing upright")
        and thing not in mover.holding.values(),
        "bumped": bumped,
        "seconds": result.seconds,
    }


def on_a_desk(job) -> dict:
    """A full desk that happens to have this object on it, and a spot where nothing is yet."""
    thing, number = job
    seeds = (seed for seed in range(10_000) if thing in lived_in_desk(np.random.default_rng(seed)))
    seed = next(seed for i, seed in enumerate(seeds) if i == number)
    env, rng = TableScene(seed=seed), np.random.default_rng([KNOWN.index(thing), number])
    others = [env.object_pose(name)[0] for name in env.object_names if name != thing]
    gaps = {
        spot: min(L.off_by(spot, other, OBJECTS[thing].radius) for other in others) for spot in OPEN_SPOTS
    }
    gaps = {spot: gap for spot, gap in gaps.items() if makes_sense(thing, spot)}
    free = [spot for spot, gap in gaps.items() if gap > OBJECTS[thing].radius + 0.04]
    spot = str(rng.choice(free or [max(gaps, key=gaps.get)]))
    return {**carry_out(env, thing, spot), "seed": seed}


def from_flat(job) -> dict:
    """A book lying in use, a little askew, that has to go somewhere else."""
    thing, lies_on, spot, seed = job
    env, rng = TableScene((thing,), seed=seed), np.random.default_rng(seed)
    (x, y, _), lies = L.release_points(lies_on, OBJECTS[thing].radius, True)[0], OBJECTS[thing].lies
    env.lay(thing, (x + rng.uniform(-0.01, 0.01), y + rng.uniform(-0.01, 0.01), 0.001), lies)
    askew = np.radians(rng.uniform(-0.4, 0.4) * SQUARE)
    joint = env.data.joint(f"{thing}_joint")
    w, x, y, z = joint.qpos[3:]
    c, s = np.cos(askew / 2), np.sin(askew / 2)
    env.set_pose(thing, [*joint.qpos[:3], c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w])
    return {**carry_out(env, thing, spot), "seed": seed, "from": lies_on}


def show_moves(runs: list[dict]) -> bool:
    fine = True
    for thing in dict.fromkeys(run["thing"] for run in runs):
        mine = [run for run in runs if run["thing"] == thing]
        done = [run for run in mine if run["there"]]
        refused = [run for run in mine if not run["there"] and not run["said"] and not run["touched"]]
        line = f"{thing:13} {len(done)} of {len(mine)} moved, {len(refused)} refused before touching it"
        if done:
            line += f"; at most {max(run['error'] for run in done) * 1000:.0f} mm off"
            line += f" and turned {max(run['turned'] for run in done):.0f} degrees"
        print(line)
        for run in mine:
            # A flat book that was stood up and then turned out to have no way on is no mistake, if it says so.
            halfway = run["touched"] and not run["there"] and not run["said"] and run["on_edge"]
            wrong = run["said"] != run["there"] or run["bumped"]
            wrong = wrong or run["touched"] and not run["there"] and not halfway
            fine = fine and not wrong
            if wrong or not run["there"]:
                start = f"from {run['from']} " if "from" in run else ""
                print(
                    f"    {'WRONG' if wrong else 'stood up, then refused' if halfway else 'refused'}: seed {run['seed']}, {start}to {run['spot']}: "
                    f"{run['why']}" + (f"; bumped {run['bumped']}" if run["bumped"] else "")
                )
    moved = sum(run["there"] for run in runs)
    print(
        f"\n{moved} of {len(runs)} moved. {Counter(run['said'] != run['there'] for run in runs)[True]} wrong claims,"
    )
    print(f"{sum(bool(run['bumped']) for run in runs)} times something else was bumped")
    return fine


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("objects", nargs="*", help=f"any of {', '.join(KNOWN)}")
    parser.add_argument("--desk", action="store_true", help="on lived-in desks")
    parser.add_argument("--flat", action="store_true", help="books that lie flat")
    parser.add_argument("--tries", type=int, help="how many of each")
    args = parser.parse_args()
    things = args.objects or (BOOKS if args.flat else KNOWN)
    if unknown := set(things) - set(BOOKS if args.flat else KNOWN):
        parser.error(f"can't do that with: {', '.join(sorted(unknown))}")
    began = time.perf_counter()
    if args.flat:
        do = from_flat
        tries = args.tries or 2
        places = ("table_left", "table_centre", "table_right", "left_side", "right_side")
        jobs = [
            (
                thing,
                place,
                str(
                    np.random.default_rng(100 * t + i).choice(
                        [s for s in OPEN_SPOTS if s != place and makes_sense(thing, s)]
                    )
                ),
                t,
            )
            for thing in things
            for i, place in enumerate(places)
            for t in range(tries)
        ]
    elif args.desk:
        do, jobs = on_a_desk, [(thing, t) for thing in things for t in range(args.tries or 1)]
    else:
        do = hold
        jobs = [(thing, arm, t) for thing in things for arm in reaches(thing) for t in range(args.tries or 1)]
    with ProcessPoolExecutor(WORKERS) as pool:
        runs = list(pool.map(do, jobs))
    if do is hold:
        for thing in things:
            mine = [run for run in runs if run["thing"] == thing]
            held = [run for run in mine if "slid" in run]
            most = max((run["slid"] for run in held), default=np.nan) * 1000
            swung = max((run["swung"] for run in held), default=np.nan)
            print(
                f"{thing:13} held {sum(run['ok'] for run in mine)} of {len(mine)}; at most {most:.1f} mm of sliding "
                f"and {swung:.1f} degrees of swinging"
            )
            for run in mine:
                if not run["ok"]:
                    print(f"    {run['why']}")
        ok = all(run["ok"] for run in runs)
    else:
        ok = show_moves(runs)
    print(f"took {time.perf_counter() - began:.0f} s")
    print("GRIPS OK" if ok else "GRIPS NOT OK")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
