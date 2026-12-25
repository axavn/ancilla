"""Step 1: can each arm reach the places it needs to?   uv run python scripts/check_reach.py"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ancilla import layout as L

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
    found = reach_spot(_solvers[arm], spot)
    return float(np.degrees(min(pose.margin for pose in found))) if found else None


def main() -> int:
    from ancilla.objects import OBJECTS
    from ancilla.scene import random_start

    started, failures = time.time(), []
    spots = list(L.SPOTS.values())
    xs, ys = np.linspace(*L.START_AREA[0], 5), np.linspace(*L.START_AREA[1], 9)
    grid = [L.Spot("", (x, y, 0.0), "above", (), "") for x in xs for y in ys]
    starts = [
        L.Spot(f"{name} (start {seed})", (x, y, 0.0), "above", (), "")
        for seed in range(10)
        for name, (x, y, _) in random_start(tuple(OBJECTS), np.random.default_rng(seed)).items()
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
    sys.exit(main())
