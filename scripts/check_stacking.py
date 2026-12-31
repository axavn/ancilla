"""Step 8: books stacked on each other and taken off again, on desks with a few other things about.

uv run python scripts/check_stacking.py              6 desks (a bit over a minute)
    --tries 24   how many desks
    --others 2   how many other loose things there are
    --first 100  number of the first desk, to use ones that nothing was tuned on

Each desk: two books lie loose, at a random place and up to 15 degrees askew. One is stacked on the other, and then it goes
to the row at the back or in front of the person. The arms see everything slightly wrong. The checks look at the real scene.
"""

import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

BOOKS = ("textbook", "novel", "cookbook")
SMALL = ("mug", "can", "pill_bottle", "mouse", "gum", "eraser", "candle", "calculator")


def one_desk(job: tuple[int, int]) -> list[dict]:
    import mujoco

    from ancilla import layout as L
    from ancilla.grips import solid_size
    from ancilla.objects import OBJECTS
    from ancilla.scene import TableScene
    from ancilla.simdesk import SimDesk

    seed, others = job
    rng = np.random.default_rng(seed)
    top, lower = (str(name) for name in rng.permutation(BOOKS)[:2])
    loose = tuple(str(name) for name in rng.permutation(SMALL)[:others])
    env = TableScene((*loose, top, lower, *L.HOMES), seed=seed)
    env.reset()
    left, right = (rng.uniform((0.24, -0.26), (0.34, -0.12)), rng.uniform((0.26, 0.12), (0.34, 0.24)))
    for book, (x, y) in zip((top, lower) if rng.random() < 0.5 else (lower, top), (left, right), strict=True):
        env.lay(book, (x, y, 0.0005), OBJECTS[book].lies)
        joint, turn = env.data.joint(f"{book}_joint"), np.radians(rng.uniform(-15, 15)) / 2
        pose = joint.qpos.copy()
        mujoco.mju_mulQuat(pose[3:], np.array([np.cos(turn), 0, 0, np.sin(turn)]), joint.qpos[3:].copy())
        env.set_pose(book, pose)
        middle = env.middle(book)
        env.set_pose(book, [*(pose[:2] + (x, y) - middle[:2]), *pose[2:]])
    for name in loose:  # not on or right beside a book: the hands need room there
        for _ in range(200):
            x, y = rng.uniform((-0.02, -0.55), (0.40, 0.55))
            near = [np.hypot(*(env.middle(o)[:2] - (x, y))) for o in env.object_names if o != name]
            books = [np.hypot(*(env.middle(o)[:2] - (x, y))) for o in (top, lower)]
            if (
                min(near) > 0.12
                and min(books) > 0.20
                and not (0.0 < y < 0.4 and x < 0.2)
                and not (abs(y) > 0.42 and x < 0.25)
            ):
                break
        env.place(name, (x, y, 0.0))
    desk, found = SimDesk(env), []
    before = {name: env.middle(name).copy() for name in env.object_names}
    free = "table_left" if env.middle(lower)[1] > 0 else "table_right"
    target = str(rng.choice(["back_left", free]))
    for spot in (f"on_{lower}", target):
        began, clock, reached = env.data.time, time.perf_counter(), desk.mover.arms.reached_for
        outcome = desk.put(top, spot)
        for _ in range(50):
            desk.mover.arms.tick()
        off = float(np.hypot(*(env.middle(top) - env.middle(lower))[:2]))
        if spot != target:
            real = abs(env.bottom(top) - env.bottom(lower) - solid_size(lower)[1]) < 0.004 and off < 0.03
        else:
            real = env.bottom(top) < 0.01 and off > 0.08
        moved = [n for n, at in before.items() if n != top and np.linalg.norm(env.middle(n) - at) > 0.01]
        found.append(
            {
                "what": f"{seed}: {top} to {spot}",
                "ok": outcome.ok,
                "real": bool(real),
                "refused": desk.mover.arms.reached_for == reached,
                "why": outcome.reason,
                "off": off * 1000 if spot != target else None,
                "seconds": env.data.time - began,
                "clock": time.perf_counter() - clock,
                "moved": moved,
            }
        )
        if not outcome.ok:
            break
    return found


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tries", type=int, default=6)
    parser.add_argument("--others", type=int, default=2)
    parser.add_argument("--first", type=int, default=0)
    args = parser.parse_args()
    jobs = [(seed, args.others) for seed in range(args.first, args.first + args.tries)]
    with ProcessPoolExecutor(6, mp_context=multiprocessing.get_context("spawn")) as pool:
        desks = list(pool.map(one_desk, jobs))
    all_ok = True
    for name, runs in (
        ("stacked", [desk[0] for desk in desks]),
        ("taken off", [desk[1] for desk in desks if len(desk) > 1]),
    ):
        refused = [run for run in runs if not run["ok"] and run["refused"]]
        tried = [run for run in runs if run not in refused]
        good = [run for run in tried if run["ok"] and run["real"]]
        wrong = [run for run in runs if run["ok"] and not run["real"]]
        bumped = [run for run in tried if run["moved"]]
        off = [run["off"] for run in good if run["off"] is not None]
        print(
            f"{name}: {len(good)} of {len(tried)} tried, {len(refused)} refused before touching anything, "
            f"{len(wrong)} wrong claims, {len(bumped)} bumped something"
            + (f", at most {max(off):.0f} mm off the middle" if off else "")
        )
        print(
            f"   {np.mean([r['seconds'] for r in tried]):.0f} s of moving and "
            f"{np.mean([r['clock'] for r in tried]):.0f} s on the clock each"
        )
        for run in runs:
            if not run["ok"] or not run["real"] or run["moved"]:
                print(f"   {run['what']}: {run['why']} {run['moved'] or ''}")
        all_ok &= len(good) >= 0.9 * len(tried) and not wrong
    print("STACKING OK" if all_ok else "STACKING NOT OK")


if __name__ == "__main__":
    main()
