"""Can the arms get to everything they need to?

uv run python scripts/check_reach.py            step 1: each arm to its spots, on a bare desk (about a minute)
uv run python scripts/check_reach.py --desk     step 4: a hand to every object on 24 lived-in desks (a minute)

--desk only asks whether a hand can come straight down on an object without touching anything else, not whether
it can hold it. The fingers go either side of the thin way through, near the top. The napkins are too
wide for that, so there the open hand only has to get just above them. The bowl is taken by its rim, on any side.
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ancilla import layout as L
from ancilla.napkins import STACK

WORKERS = 6
_solvers = {}


def _get_ready() -> None:
    """Each worker process builds the scene once."""
    from ancilla.reach import ArmSolver
    from ancilla.scene import TableScene

    model, _ = TableScene(objects=(), seed=0).mj
    _solvers.update({arm: ArmSolver(model, arm) for arm in L.ARMS})


def _spare(job: tuple[str, L.Spot]) -> float | None:
    """Degrees of joint room left at the tightest moment, or None if the arm can't do it."""
    from ancilla.reach import reach_spot

    arm, spot = job
    found = reach_spot(_solvers[arm], spot.position)
    return float(np.degrees(min(pose.margin for pose in found))) if found else None


def _reach_switch() -> bool:
    _get_ready()
    x, y, top = L.LAMP_SWITCH
    return _spare(("left", L.Spot("", (x, y, top), (), ""))) is not None


TOO_WIDE = "napkins"
DESKS = 24


def _hand_to_everything(seed: int | None) -> dict[str, dict[str, str | None]]:
    """For each object on one lived-in desk: why each arm can't get to it, or None if it can.

    Without a seed, only the things that have a home are out.
    """
    from ancilla.arms import Arms
    from ancilla.grips import grips
    from ancilla.objects import OBJECTS, is_book
    from ancilla.paths import NoPath
    from ancilla.scene import TableScene

    env = TableScene(tuple(L.HOMES) if seed is None else None, seed=seed)
    arms, answers = Arms(env), {}
    for name in env.object_names:
        if is_book(name) and name not in L.HOMES:
            continue  # it lies flat, and no hand gets hold of that from above. check_grips.py --desk covers those
        if OBJECTS[name].flat or name == STACK:
            continue  # the same goes for napkins, and cutlery stands in a cup. See check_cutlery.py
        kind, turn, answers[name] = OBJECTS[name], env.object_turn(name), {}
        place = env.object_pose(name)[0]
        height = kind.height + 0.01 if name == TOO_WIDE else max(kind.height - 0.02, 0.008)
        is_round = name == TOO_WIDE or kind.radius - kind.core < 0.002
        closing = None if is_round else (float(np.pi / 2 + turn),)  # every object is thinnest across its y
        ways = [(place, height, closing)]
        if name == "bowl":
            c, s = np.cos(turn), np.sin(turn)
            ways = [
                (place + (c * x - s * y, s * x + c * y, 0), grip.height, (grip.across + turn,))
                for grip in grips(name)
                for x, y in [grip.offset]
            ]
        for side in sorted(L.ARMS, key=lambda side: abs(L.ARM_BASE[side][1] - place[1])):
            arm = arms.arms[side]
            arm.solver.see(env.mj[1], target=name)
            for at, high, across in ways:
                try:
                    arm.planner.way_down(at, f"the {name}", high, closing=across)
                    answers[name][side] = None
                    break
                except NoPath as no_way:
                    answers[name][side] = str(no_way)
            if answers[name][side] is None:
                break  # one arm is enough
    return answers


def check_desks() -> int:
    from collections import Counter

    started = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        tidy, *desks = pool.map(_hand_to_everything, [None, *range(DESKS)])
    out, reached, never, crowded = Counter(), Counter(), [], Counter()
    for seed, desk in enumerate(desks):
        for name, why in desk.items():
            out[name] += 1
            if None in why.values():
                reached[name] += 1
            elif any("because of" in reason for reason in why.values()):
                crowded[next(r for r in why.values() if "because of" in r)] += 1
            else:
                never.append(f"desk {seed}: {'; '.join(why.values())}")
    print(f"a hand could get to each object, on {DESKS} random lived-in desks")
    for name in sorted(out, key=lambda n: (n not in L.HOMES, n)):
        print(f"  {name:14}{reached[name]:3} of {out[name]:2}{'   (has a home)' if name in L.HOMES else ''}")
    print(f"blocked by a neighbour: {crowded.total()} of {out.total()}")
    for reason, count in crowded.most_common():
        print(f"  {count} x {reason}")
    print(f"out of reach whatever is around it: {len(never)}")
    for line in never:
        print(f"  {line}")
    in_the_way = [name for name, why in tidy.items() if None not in why.values()]
    print(f"with nothing loose about, things in their homes that can't be reached: {in_the_way or 'none'}")
    ok = not in_the_way and not never
    print(f"took {time.time() - started:.0f} s")
    print("STEP 4 OK" if ok else "STEP 4 NOT OK")
    return 0 if ok else 1


def main() -> int:
    from ancilla.scene import lived_in_desk, random_start

    started, failures = time.time(), []
    spots = list(L.SPOTS.values())
    xs, ys = np.linspace(*L.START_AREA[0], 5), np.linspace(*L.START_AREA[1], 11)
    grid = [L.Spot("", (x, y, 0.0), (), "") for x in xs for y in ys]

    def desk(seed: int) -> dict:
        rng = np.random.default_rng(seed)
        return random_start(lived_in_desk(rng), rng)

    starts = [
        L.Spot(f"{name} (start {seed})", (x, y, 0.0), (), "")
        for seed in range(10)
        for name, (x, y, _) in desk(seed).items()
    ]
    jobs = [(arm, spot) for spot in spots + grid + starts for arm in L.ARMS]
    with ProcessPoolExecutor(WORKERS, initializer=_get_ready) as pool:
        answers = list(pool.map(_spare, jobs, chunksize=4))
    pairs = list(zip(answers[::2], answers[1::2], strict=True))

    print(f"{'spot':18}{'left arm':>24}{'right arm':>24}      (* = needed)")
    for spot, spare in zip(spots, pairs, strict=False):
        row = f"{spot.name:18}"
        for arm, room in zip(L.ARMS, spare, strict=True):
            needed = arm in spot.arms
            text = "no" if room is None else f"yes, {room:.0f} deg spare"
            row += f"{text + (' *' if needed else '  '):>24}"
            if needed and room is None:
                failures.append(f"{arm} arm to {spot.name}")
        print(row)

    switch = _reach_switch()
    print(f"\nlamp switch: {'the left arm can reach it' if switch else 'OUT OF REACH'}")
    if not switch:
        failures.append("the lamp switch")

    print("\nPicking up from the table, seen from above with the user at the bottom")
    print("B = both arms, L or R = one arm, . = neither, brackets = objects never start here")
    print("    y " + "".join(f"{y:>6.2f}" for y in ys))
    for i, x in enumerate(xs):
        row = pairs[len(spots) + i * len(ys) :][: len(ys)]
        marks = ["B" if a and b else "L" if a else "R" if b else "." for a, b in row]
        cells = [m if L.can_start_at(x, y) else f"({m})" for m, y in zip(marks, ys, strict=True)]
        print(f"x {x:.2f}" + "".join(f"{c:>6}" for c in cells))
        failures += [
            f"table x={x:.2f} y={y:.2f}"
            for m, y in zip(marks, ys, strict=True)
            if m == "." and L.can_start_at(x, y)
        ]

    missed = [
        s.name for s, p in zip(starts, pairs[len(spots) + len(grid) :], strict=True) if p == (None, None)
    ]
    print(f"\nobjects reachable in 10 random starts: {len(starts) - len(missed)} of {len(starts)}")
    failures += missed
    print(f"took {time.time() - started:.0f} s")
    print("STEP 1 OK" if not failures else f"CANNOT REACH: {failures}")
    return bool(failures)


if __name__ == "__main__":
    sys.exit(check_desks() if "--desk" in sys.argv[1:] else main())
