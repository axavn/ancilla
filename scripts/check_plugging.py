"""Step 8: the charger plugged into the power strip, pulled out again, and the lamp switched on and off.

uv run python scripts/check_plugging.py              6 desks (a minute)
    --off 8 --turned 4   how wrong the arms see things (mm and degrees); normally 4 and 2
    --first 100          number of the first desk, to use ones that nothing was tuned on

Each desk is a full one. The charger starts where it lives, or on every other desk somewhere else on the right side.
Whether it is plugged in is judged by how deep the pins really are in the socket.
"""

import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

DEEP = 0.012  # metres of pin that have to be inside


def one_desk(job: tuple[int, float, float]) -> list[dict]:
    from ancilla import layout as L
    from ancilla.eyes import Eyes
    from ancilla.scene import TableScene
    from ancilla.simdesk import SimDesk

    seed, off, turned = job
    env, rng = TableScene(seed=seed), np.random.default_rng(seed)
    if seed % 2:
        others = [n for n in env.object_names if n != L.CHARGER]
        for _ in range(300):
            x, y = rng.uniform((0.10, 0.30), (0.42, 0.62))
            clear = min(np.hypot(*(env.middle(o)[:2] - (x, y))) for o in others) > 0.15
            if clear and np.hypot(x - L.ARM_BASE["right"][0], y - L.ARM_BASE["right"][1]) > L.TOO_CLOSE:
                env.place(L.CHARGER, (x, y, 0.001), rng.uniform(-np.pi, np.pi))
                break
    desk, found = SimDesk(env, eyes=Eyes(env, off / 1000, turned)), []

    def deep() -> float:
        x, y, z = env.object_pose(L.CHARGER)[0]
        straight = abs(y - L.SOCKET[0]) < 0.004 and z < 0.01
        return L.PINS - (x - L.STRIP_FACE - L.PLUG) if straight else -1.0

    def do(what: str, command, really) -> bool:
        began, clock, reached = env.data.time, time.perf_counter(), desk.mover.arms.reached_for
        outcome = command()
        for _ in range(50):
            desk.mover.arms.tick()
        found.append(
            {
                "what": what,
                "ok": outcome.ok,
                "real": bool(really()),
                "refused": desk.mover.arms.reached_for == reached,
                "why": f"{seed}: {outcome.reason}",
                "seconds": env.data.time - began,
                "clock": time.perf_counter() - clock,
            }
        )
        return outcome.ok

    if do("plugged in", lambda: desk.put(L.CHARGER, L.POWER), lambda: deep() > DEEP):
        do("pulled out", lambda: desk.put(L.CHARGER, "right_side"), lambda: deep() < 0)
    do("lamp on", lambda: desk.switch_lamp(True), lambda: env.lamp_on)
    do("lamp off", lambda: desk.switch_lamp(False), lambda: not env.lamp_on)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tries", type=int, default=6)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--off", type=float, default=4.0)
    parser.add_argument("--turned", type=float, default=2.0)
    args = parser.parse_args()
    jobs = [(seed, args.off, args.turned) for seed in range(args.first, args.first + args.tries)]
    with ProcessPoolExecutor(6, mp_context=multiprocessing.get_context("spawn")) as pool:
        runs = [run for desk in pool.map(one_desk, jobs) for run in desk]
    all_ok = True
    for what in ("plugged in", "pulled out", "lamp on", "lamp off"):
        these = [run for run in runs if run["what"] == what]
        refused = [run for run in these if not run["ok"] and run["refused"]]
        tried = [run for run in these if run not in refused]
        good = [run for run in tried if run["ok"] and run["real"]]
        wrong = [run for run in these if run["ok"] != run["real"] and run["ok"]]
        print(
            f"{what}: {len(good)} of {len(tried)} tried, {len(refused)} refused before touching anything, "
            f"{len(wrong)} wrong claims; {np.mean([r['seconds'] for r in tried] or [0]):.0f} s of moving, "
            f"{np.mean([r['clock'] for r in tried] or [0]):.0f} s on the clock"
        )
        for run in these:
            if run not in good:
                print(f"   {run['why']}")
        all_ok &= bool(good) and len(good) >= 0.9 * len(tried) and not wrong
    print("PLUGGING OK" if all_ok else "PLUGGING NOT OK")


if __name__ == "__main__":
    main()
