"""Step 2: do the motors really bring the hands to the spots, and does Stop really stop them?

uv run python scripts/check_moves.py

Each arm visits every spot it is responsible for, in several random orders, on an empty table. Then each
arm is stopped at random moments in mid-move, and we measure how far the hand still travels.
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ancilla import layout as L
from ancilla.arms import ARRIVED, Arms
from ancilla.scene import TableScene

WORKERS = 6
ORDERS = 6  # random visiting orders for each arm
STOPS = 10  # random stops in each order, so 60 for each arm
MOVING = 0.05  # only count stops that caught the hand going at least this fast, in metres per second


def new_arms() -> Arms:
    env = TableScene(objects=(), seed=0)
    env.reset()
    return Arms(env)


def visit(job) -> dict:
    arm, seed = job
    arms, rng = new_arms(), np.random.default_rng(seed)
    spots = [spot.name for spot in L.SPOTS.values() if arm in spot.arms]
    bumps: set[str] = set()
    moves = []
    for spot in rng.permutation(spots):
        result = arms.go_to(arm, spot, lambda: bumps.update(arms.bumps(arm)))
        moves.append((arm, str(spot), result))
    return {"moves": moves, "bumps": bumps, "stops": [stop_once(arms, arm, spots, rng) for _ in range(STOPS)]}


def stop_once(arms: Arms, arm: str, spots, rng) -> tuple[float, float, float]:
    """Stop at a random moment. Returns speed when stopped, furthest travel after, and time until still."""
    waited, wait, seen = 0.0, rng.uniform(0.3, 2.5), []

    def watch():
        nonlocal waited
        waited += 0.02
        if waited >= wait and not arms.stopped:
            before = arms.hand(arm).copy()
            speed = np.linalg.norm(arms.hand_velocity(arm))
            seen.extend([before, speed])
            arms.stop()

    arms.go_to(arm, str(rng.choice(spots)), watch)
    if not seen:
        arms.stop()
        arms.resume()
        return 0.0, 0.0, 0.0
    where, speed = seen
    travel, still = float(np.linalg.norm(arms.hand(arm) - where)), 0.02
    for tick in range(2, 76):
        arms.tick()
        travel = max(travel, float(np.linalg.norm(arms.hand(arm) - where)))
        if np.linalg.norm(arms.hand_velocity(arm)) > 0.01:
            still = tick * 0.02
    arms.resume()
    return float(speed), travel, still


def main() -> int:
    began = time.perf_counter()
    with ProcessPoolExecutor(WORKERS) as pool:
        runs = list(pool.map(visit, [(arm, seed) for seed in range(ORDERS) for arm in L.ARMS]))
    moves = [move for run in runs for move in run["moves"]]
    bumps = set().union(*(run["bumps"] for run in runs))

    print(f"{'spot':<20}{'arm':<8}{'arrived':<10}{'worst error':<14}slowest")
    for spot in L.SPOTS.values():
        for arm in spot.arms:
            results = [r for a, s, r in moves if (a, s) == (arm, spot.name)]
            good = [r for r in results if r.ok]
            worst = max((r.error for r in results), default=float("nan")) * 1000
            slowest = max((r.seconds for r in results), default=float("nan"))
            print(f"{spot.name:<20}{arm:<8}{len(good)}/{len(results):<8}{worst:<8.2f}mm    {slowest:.1f} s")
    for arm, spot, result in moves:
        if not result.ok:
            print("FAILED", arm, spot, "-", result.reason)
    print("\nthings bumped into:", ", ".join(sorted(bumps)) or "nothing")

    stops = np.array([stop for run in runs for stop in run["stops"] if stop[0] > MOVING])
    print(f"\nStop pressed {len(stops)} times in mid-move (hand going {stops[:, 0].max():.2f} m/s at most)")
    print(
        f"  hand travelled on: {np.median(stops[:, 1]) * 100:.1f} cm typical, {stops[:, 1].max() * 100:.1f} cm worst"
    )
    print(f"  still after:       {np.median(stops[:, 2]):.2f} s typical, {stops[:, 2].max():.2f} s worst")
    print(f"took {time.perf_counter() - began:.0f} s")
    ok = all(r.ok and r.error <= ARRIVED for _, _, r in moves) and not bumps
    print("STEP 2 OK" if ok else "STEP 2 NOT OK")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
