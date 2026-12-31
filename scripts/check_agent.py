"""Step 6: does the agent put things where the person needs them? Uses a little of your Claude plan.

uv run python scripts/check_agent.py           "I need to study" and "Set up dinner" with fake arms, graded
uv run python scripts/check_agent.py --full    a desk full of things: the rules that always hold, and tidiness after a clean-up
uv run python scripts/check_agent.py --sim     with the simulated arms. Also works together with --full
    --tries 8    how many random starts for each instruction
    --first 100  number of the first start, to use ones that nothing was tuned on

The right answers are in this file only. The agent has no way to read files, so it can't see them.
"""

import argparse
import asyncio
import multiprocessing
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from ancilla import layout as L
from ancilla.agent import Agent
from ancilla.desk import LAPTOP, LAPTOP_SPOTS, STACK_SPOTS, Desk, FakeDesk
from ancilla.objects import FIRST_FIVE, is_book

FRONT = {"table_left", "table_centre", "table_right"}
SIDE = {"left_side", "right_side"}
BACK = {name for name, spot in L.SPOTS.items() if spot.put_away}
TRASH, TUB = {"trash_bin"}, {"dish_tub"}

# From the owner's project description. "Shelf" is read as the back row, since there are no shelves.
KEY = {
    "I need to study": {"mug": SIDE, "textbook": FRONT, "bowl": BACK, "pill_bottle": BACK, "can": TRASH},
    "Set up dinner": {"mug": TUB, "textbook": BACK, "bowl": FRONT, "pill_bottle": BACK, "can": TRASH},
}
# The description also says that a half-full mug is not an empty one. Until the owner decides, staying close by
# counts as right as well, and is counted apart.
ALSO_FINE = {("Set up dinner", "mug"): SIDE}

TIDY = "can you clean things up"  # the owner's own words, for a desk where books had ended up on two sides
FULL_DESK = (TIDY, "I need to study", "Set up dinner", "Clear the table", "Throw out the garbage")
ROWS = {name for name, spot in L.SPOTS.items() if spot.row}
RUBBISH, DISHES = {"can", "paper_ball", "wrapper"}, {"mug", "bowl", "plate", "fork", "spoon", "knife"}
DESTINATIONS = {*L.SPOTS, *STACK_SPOTS, *LAPTOP_SPOTS, L.POWER}  # measuring something isn't moving it
SLIPPED = "the {} slipped out of the hand on the way and is on the table again"


@dataclass
class Try:
    words: str
    seed: int
    wanted: dict[str, str] = field(default_factory=dict)  # the last spot the agent asked for, for each object
    ended: dict[str, str | None] = field(default_factory=dict)  # where everything really is afterwards
    refused: list[str] = field(default_factory=list)
    said: str = ""
    problem: str | None = None
    went_wrong: str | None = None  # the object that was made to slip once
    seconds: float = 0.0


def fake_desk(seed: int, full: bool, result: Try) -> FakeDesk:
    rng = np.random.default_rng(seed)
    if full:
        from ancilla.scene import messy_desk

        things = messy_desk(rng)
    else:
        things = tuple(str(name) for name in rng.permutation(FIRST_FIVE))
    if seed % 2:  # every other time, something slips on the first try
        result.went_wrong = str(rng.choice([t for t in things if t not in L.HOMES]))
        return FakeDesk(things, {result.went_wrong: (SLIPPED.format(result.went_wrong),)})
    return FakeDesk(things)


async def one_try(words: str, seed: int, sim: bool, full: bool) -> Try:
    result, began = Try(words, seed), time.perf_counter()
    truth: Desk | None = None
    if sim:
        from ancilla.eyes import Eyes
        from ancilla.scene import TableScene
        from ancilla.simdesk import SimDesk

        env = TableScene(None if full else FIRST_FIVE, seed=seed)
        desk: Desk = SimDesk(env)
        truth = SimDesk(env, eyes=Eyes(env))  # the arms see things a little wrong, and grading mustn't
    else:
        desk = fake_desk(seed, full, result)
    async with Agent(desk) as agent:
        reply = await agent.say(words)
        result.ended = {thing.name: thing.spot for thing in (truth or desk).look()}
    result.wanted = {m.thing: m.spot for m in reply.moves if m.spot in DESTINATIONS}
    result.refused = [f"{m.thing} to {m.spot}: {m.outcome.reason}" for m in reply.moves if not m.outcome.ok]
    result.said, result.problem = reply.text, reply.problem
    result.seconds = time.perf_counter() - began
    return result


def run(job: tuple[str, int, bool, bool]) -> Try:
    return asyncio.run(one_try(*job))


def wrong(result: Try, places: dict[str, str | None], graded: bool) -> list[str]:
    """Everything that is not where it should be."""
    found = [f"{thing} in the bin" for thing, s in places.items() if s in TRASH and thing not in RUBBISH]
    found += [f"{thing} in the tub" for thing, s in places.items() if s in TUB and thing not in DISHES]
    if result.words == TIDY:  # books stand together, and nothing that an arm can lift is left lying about
        for thing, spot in places.items():
            if thing in L.HOMES or thing == LAPTOP and spot:
                continue
            if spot is None:
                found.append(f"{thing} left loose")
            elif is_book(thing) and spot not in ROWS:
                found.append(f"{thing} on {spot}, not with the other books")
    if graded:
        for thing, right in KEY[result.words].items():
            if places.get(thing) not in right | ALSO_FINE.get((result.words, thing), set()):
                found.append(f"{thing} on {places.get(thing) or 'no spot'}")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--tries", type=int)
    parser.add_argument("--first", type=int, default=0)
    args = parser.parse_args()
    began, graded = time.perf_counter(), not args.full
    tries = args.tries or (2 if args.full or args.sim else 8)
    seeds = range(args.first, args.first + tries)
    jobs = [(words, seed, args.sim, args.full) for words in (KEY if graded else FULL_DESK) for seed in seeds]
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(run, jobs))

    failed, mugs = 0, Counter()
    for r in results:
        chose, landed = wrong(r, r.ended | r.wanted, graded), wrong(r, r.ended, graded)
        failed += bool(landed or r.problem)
        print(
            f'\n"{r.words}", start {r.seed}: {"WRONG" if landed or r.problem else "right"}, {r.seconds:.0f} s'
        )
        print("  asked for: " + ", ".join(f"{thing} -> {spot}" for thing, spot in r.wanted.items()))
        if landed:
            print(f"  not right at the end: {', '.join(landed)}")
            print(
                "  the choice was wrong" if chose else "  the choice was right, but the arms couldn't do it"
            )
        for thing, spot in r.wanted.items():
            if r.ended[thing] != spot:
                print(f"  never got there: {thing} to {spot}, it ended on {r.ended[thing] or 'no spot'}")
        if r.problem:
            print(f"  cut short: {r.problem}")
        if r.went_wrong:
            print(f"  made to slip once: {r.went_wrong}, ended on {r.ended[r.went_wrong] or 'no spot'}")
        for refusal in r.refused:
            print(f"  not done: {refusal}")
        print(f"  said: {r.said}")
        if (r.words, "mug") in ALSO_FINE and graded:
            mugs["in the tub" if r.ended["mug"] in TUB else "beside the person"] += 1
    if mugs:
        print("\nthe half-full mug at dinner:", ", ".join(f"{n} x {where}" for where, n in mugs.items()))
    print(f"\n{len(results) - failed} of {len(results)} right, took {time.perf_counter() - began:.0f} s")
    print("STEP 6 OK" if not failed else "LOOK AT THE WRONG ONES")


if __name__ == "__main__":
    main()
