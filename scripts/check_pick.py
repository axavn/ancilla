"""Step 3: how often does one arm really move an object to where it was asked to?

uv run python scripts/check_pick.py              about a minute: one try of everything
uv run python scripts/check_pick.py --tries 4    about four times as long, and a better answer
uv run python scripts/check_pick.py mug can      only these objects
uv run python scripts/check_pick.py --pass       objects that start out of reach of the arm beside the spot

Every try starts from a different random table, with the object on the working arm's half and not already
on the spot. A book is never thrown away or washed up, so it isn't tried in the tub or the bin.

With other objects around, some spots are already in use. Those tries are counted apart, and only accepted
if the real positions show something there. Afterwards the script waits another second and judges the result for itself, without trusting
what the arm said.
"""

import argparse
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import mujoco
import numpy as np

from ancilla import layout as L
from ancilla.grips import grips
from ancilla.mover import ON_SPOT, UPRIGHT, Mover
from ancilla.objects import FIRST_FIVE, OBJECTS, is_book, rest_at
from ancilla.scene import TableScene, random_start

WORKERS = 6
DISTURBED = 0.01  # another object that moves this far was bumped
ROOM = 0.01  # with this much space to spare around it, a spot has no excuse for being refused
FAR = 0.15  # beyond this much past the middle, the arm on the other side can't pick things up
KNOWN = tuple(name for name in FIRST_FIVE if grips(name))  # check_grips.py does the rest


@cache
def scene(objects: tuple[str, ...]) -> tuple[TableScene, np.ndarray]:
    """Building a scene takes a second, so each worker keeps one of each kind and its starting pose."""
    env = TableScene(objects=objects, seed=0)
    env.reset()
    return env, env.mj[1].qpos.copy()


def fresh_table(objects: tuple[str, ...]) -> TableScene:
    """The same scene with every trace of the last try wiped: positions, speeds, motors, clock and solver."""
    env, pose = scene(objects)
    model, data = env.mj
    mujoco.mj_resetData(model, data)
    data.qpos[:] = pose
    return env


def makes_sense(thing: str, spot: str) -> bool:
    """Books don't go in the tub or the bin, and are only put away where there is a row for them. Nor is a bowl rubbish."""
    place = L.SPOTS[spot]
    if (thing, spot) == ("bowl", "trash_bin"):  # nor does a hand that holds it by the rim fit in there
        return False
    return not (is_book(thing) and (place.is_container or place.put_away and not place.row))


def space_at(spot: str, thing: str, start: dict) -> float:
    """Table left between the object, if it stood on the spot, and its nearest neighbour. Below 0: overlap."""
    lying = rest_at(thing, spot) is OBJECTS[thing].lies and not L.PLACES[spot].is_container
    x, y, _ = L.release_points(spot, lying=True)[0] if lying else L.PLACES[spot].position
    return min(
        (
            np.hypot(ox - x, oy - y) - OBJECTS[other].radius - OBJECTS[thing].radius
            for other, (ox, oy, _) in start.items()
            if other != thing
        ),
        default=np.inf,
    )


def judge(env: TableScene, thing: str, spot: str) -> tuple[bool, float, float]:
    """Is it really there, how far off, and how many degrees it is turned from the ideal."""
    rest = rest_at(thing, spot)
    lying = rest is not None and rest is OBJECTS[thing].lies
    upright = rest is not None and rest is OBJECTS[thing].upright
    error = L.off_by(spot, env.middle(thing), OBJECTS[thing].radius, lying, upright)
    if rest is None:
        return L.is_inside(spot, env.object_pose(thing)[0]), error, 0.0
    lean, turned = rest.misses(env.rotation(thing))
    on_it = max(error, abs(env.bottom(thing))) < ON_SPOT
    return bool(on_it and lean < UPRIGHT and turned <= rest.within), error, turned


def attempt(job) -> dict:
    """With an arm, that arm does it. Without one, the object starts on the far side and the arms sort it out."""
    thing, arm, spot, seed, crowded = job
    env = fresh_table(FIRST_FIVE if crowded else (thing,))
    goal, rng = np.array(L.SPOTS[spot].position), np.random.default_rng(seed)
    while True:
        start = random_start(env.object_names, rng)
        x, y, _ = start[thing]
        if arm:
            right_side = (y < 0) == (arm == "left")
        else:
            right_side = abs(y) > FAR and (y < 0) != (L.SPOTS[spot].arms == ("left",))
        if right_side and np.linalg.norm((x, y) - goal[:2]) > 0.05:
            break
    for name, (x, y, turn) in start.items():
        env.place(name, (x, y, 0.001), turn)
    mover = Mover(env)
    before = {name: env.object_pose(name)[0].copy() for name in (*env.object_names, "laptop")}
    result = mover.move(arm, thing, spot) if arm else mover.put(thing, spot)

    for _ in range(50):
        mover.arms.tick()
    position = env.object_pose(thing)[0]
    there, error, turned = judge(env, thing, spot)
    bumped = [
        name
        for name, old in before.items()
        if name != thing and np.linalg.norm(env.object_pose(name)[0] - old) > DISTURBED
    ]
    return {
        "thing": thing,
        "arm": arm,
        "spot": spot,
        "seed": seed,
        "crowded": crowded,
        "said": result.ok,
        "there": bool(there),
        "reason": result.reason,
        "error": error,
        "turned": turned,
        "seconds": result.seconds,
        "space": float(
            min(
                space_at(spot, thing, start),
                np.inf if arm else max(space_at(place, thing, start) for place in L.PASSING),
                # a book is turned upright in a clear patch before it goes into the row
                max(space_at(place.name, thing, start) for place in L.CLEARINGS)
                if L.SPOTS[spot].row and is_book(thing)
                else np.inf,
            )
        ),
        "touched": bool(np.linalg.norm(position - before[thing]) > DISTURBED),
        "bumped": bumped,
    }


def in_use(run: dict) -> bool:
    """Was it refused, with nothing moved, because something really was on the spot or crowding it?"""
    return not run["said"] and not run["touched"] and run["space"] < ROOM


def went_wrong(run: dict) -> bool:
    """Anything but a success or a refusal of a spot that really was in use."""
    return run["said"] != run["there"] or bool(run["bumped"]) or not (run["there"] or in_use(run))


def report(title: str, runs: list[dict]) -> None:
    good = [run for run in runs if run["there"]]
    set_down = [run["error"] * 1000 for run in good if not L.SPOTS[run["spot"]].is_container]
    seconds = [run["seconds"] for run in good]
    blocked = [run for run in runs if in_use(run)]
    print(f"\n{title}: {len(good)} of {len(runs) - len(blocked)} worked where the spot was free")
    if set_down:
        print(f"  distance from the spot: {np.median(set_down):.1f} mm typical, {max(set_down):.1f} mm worst")
        turned = [run["turned"] for run in good if not L.SPOTS[run["spot"]].is_container]
        print(
            f"  turned away from the ideal: {np.median(turned):.0f} degrees typical, {max(turned):.0f} worst"
        )
    if seconds:
        print(f"  time: {np.median(seconds):.0f} s typical, {max(seconds):.0f} s worst")
    if blocked:
        print(f"  {len(blocked)} more refused because the spot was in use:")
    for reason, count in Counter(run["reason"] for run in blocked).most_common():
        print(f"    {count} x {reason}")
    for run in filter(went_wrong, runs):
        print(
            f"  LOOK AT seed {run['seed']}: {run['arm'] or 'either'} arm, {run['spot']}: said {run['said']}, "
            f"{run['reason']}; bumped {run['bumped']}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("objects", nargs="*", help=f"any of {', '.join(KNOWN)}")
    parser.add_argument("--tries", type=int, default=1, help="for each object, arm, spot and kind of table")
    parser.add_argument("--pass", dest="passing", action="store_true", help="test passing things across")
    args = parser.parse_args()
    things = args.objects or KNOWN
    if unknown := set(things) - set(KNOWN):
        parser.error(f"can't pick up: {', '.join(sorted(unknown))}")

    began = time.perf_counter()
    if args.passing:
        pairs = [(None, spot.name) for spot in L.SPOTS.values() if len(spot.arms) == 1]
    else:
        pairs = [(arm, spot.name) for spot in L.SPOTS.values() for arm in spot.arms]

    def worker(thing: str, arm: str | None, spot: str) -> str | None:
        """Only the right arm can lay a book down in the centre, so the left one has to pass it across."""
        return None if OBJECTS[thing].lies and (arm, spot) == ("left", "table_centre") else arm

    jobs = [
        (thing, worker(thing, arm, spot), spot, 100 * i + k, crowded)
        for crowded in (False, True)
        for thing in things
        for i, (arm, spot) in enumerate(pairs)
        if makes_sense(thing, spot)
        for k in range(args.tries)
    ]
    with ProcessPoolExecutor(WORKERS) as pool:
        runs = list(pool.map(attempt, jobs))

    print(
        f"{len(pairs)} {'spots across the table' if args.passing else 'pairs of arm and spot'}, {args.tries} tries each"
    )
    for thing in things:
        mine = [run for run in runs if run["thing"] == thing]
        report(f"{thing}, alone on the table", [run for run in mine if not run["crowded"]])
        report(f"{thing}, with the other objects around", [run for run in mine if run["crowded"]])
    used = sum(map(in_use, runs))
    print(f"\n{len(runs)} tries: {sum(run['there'] for run in runs)} worked, {used} refused: spot in use")
    print(f"  arm's own verdict was wrong: {sum(run['said'] != run['there'] for run in runs)} times")
    print(f"  other objects bumped: {sum(bool(run['bumped']) for run in runs)} times")
    print(f"  took {time.perf_counter() - began:.0f} s")
    ok = not any(map(went_wrong, runs))
    print("STEP 3 OK" if ok else "STEP 3 NOT OK")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
