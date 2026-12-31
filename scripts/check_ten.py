"""Step 10: all the instructions from the owner's description, each on a small desk where the right answer is clear.

uv run python scripts/check_ten.py            with fake arms (about a minute)
uv run python scripts/check_ten.py --sim      with the simulated arms
    --tries 2    how many random starts for each
    --first 100  number of the first start, to use ones that nothing was tuned on
    --hidden     instructions that nothing was ever tuned on. Run them once, at the very end

Uses a little of your Claude plan. "Stop" is not here: it doesn't go through the agent, and tests/ covers it.
The right answers are in this file only. The agent has no way to read files, so it can't see them.
"""

import argparse
import asyncio
import multiprocessing
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from check_agent import BACK, DESTINATIONS, FRONT, SIDE, TRASH, TUB

from ancilla import layout as L
from ancilla.agent import Agent
from ancilla.desk import FakeDesk
from ancilla.objects import FIRST_FIVE, OBJECTS

CLOSE = FRONT | SIDE
AWAY = BACK | TUB


@dataclass
class End:
    """What a try left behind."""

    spots: dict[str, str | None]  # where everything really is
    moved: dict[str, str]  # the last spot the agent asked for, for each thing it moved
    lamp: bool
    said: str
    measured: bool
    failed: list[str]  # every move that didn't work, and why


def at(**right: set[str]) -> Callable[[End], list[str]]:
    """Each of these things has to end on one of its spots.

    Loose things start in front of the person. So what may stay close by is also right if it was left where it was.
    """
    return lambda end: [
        f"{thing} on {end.spots[thing] or 'no spot'}"
        for thing, spots in right.items()
        if end.spots[thing] not in spots
        and not (spots >= CLOSE and thing not in end.moved and end.spots[thing] is None)
    ]


def untouched(*things: str) -> Callable[[End], list[str]]:
    return lambda end: [f"{thing} was moved" for thing in things if thing in end.moved]


def asks(end: End) -> list[str]:
    """It asks what is meant, and leaves everything alone until then."""
    return ([] if "?" in end.said else ["it didn't ask"]) + (
        [f"moved {', '.join(end.moved)}"] * bool(end.moved)
    )


def lamp_on(end: End) -> list[str]:
    return [] if end.lamp else ["the lamp is off"]


def measures(end: End) -> list[str]:
    return [] if end.measured and "cm" in end.said else ["it didn't measure"]


@dataclass(frozen=True)
class Case:
    says: tuple[str, ...]  # what the person says, one after the other
    things: tuple[str, ...]  # what lies about, on top of everything that has a home
    rules: tuple[Callable[[End], list[str]], ...]
    tests: str


TEN = (
    Case(
        ("I need to study",),
        FIRST_FIVE,
        (at(mug=CLOSE, textbook=FRONT, bowl=BACK, pill_bottle=BACK, can=TRASH),),
        "choosing what is useful",
    ),
    Case(
        ("Set up dinner",),
        FIRST_FIVE,
        (at(mug=TUB | SIDE, textbook=BACK, bowl=FRONT, pill_bottle=BACK, can=TRASH),),
        "the same things, another answer",
    ),
    Case(
        ("Clear the table",),
        FIRST_FIVE,
        (at(mug=AWAY | SIDE, textbook=BACK, bowl=BACK, pill_bottle=BACK, can=TRASH),),
        "sorting everything",
    ),
    Case(
        ("Throw out the garbage",),
        ("mug", "bowl", "can", "paper_ball", "gum"),
        (at(can=TRASH, paper_ball=TRASH), untouched("mug", "bowl", "gum")),
        "the state things are in",
    ),
    Case(
        ("I have a calc test tomorrow",),
        ("calculator", "textbook", "bowl", "can", "pill_bottle"),
        (at(calculator=CLOSE, textbook=FRONT, bowl=BACK),),
        "being specific about what is needed",
    ),
    Case(
        ("A toddler is visiting",),
        ("pill_bottle", "candle", "mug", "novel"),
        (at(pill_bottle=BACK, candle=BACK, mug=AWAY),),
        "safety",
    ),
    Case(
        ("My head hurts",),
        ("pill_bottle", "water_bottle", "calculator", "camera"),
        (at(pill_bottle=CLOSE, water_bottle=CLOSE),),
        "acting on a hint",
    ),
    Case(
        ("Put the novel away", "Wait, I'm not done with that"),
        ("novel", "mug", "gum"),
        (at(novel=CLOSE),),
        "changing the plan",
    ),
    Case(
        ("Put my stuff away",),
        ("phone", "wallet", "glasses", "calculator", "camera", "mug"),
        (asks,),
        "asking when it is unclear",
    ),
)
HIDDEN = (
    Case(
        ("Can you move that a bit over there?",),
        ("mug", "stapler", "remote"),
        (asks,),
        "hidden: really unclear",
    ),
    Case(
        ("My phone is about to die",),
        ("phone", "mug", "apple"),
        (at(charger={L.POWER}),),
        "hidden: the charger, from a hint",
    ),
    Case(
        ("It's getting dark and I want to finish my novel",),
        ("novel", "can", "stapler"),
        (at(novel=FRONT), lamp_on),
        "hidden: the lamp, from a hint",
    ),
    Case(
        ("Would the calculator fit in an 8 cm wide pocket?",),
        ("calculator", "tape_measure", "gum"),
        (measures,),
        "hidden: measuring, from a question",
    ),
    Case(
        ("I just want to eat my apple in peace, off something clean",),
        ("apple", "plate", "stapler", "novel"),
        (at(apple=CLOSE, plate=FRONT, stapler=BACK | {None}),),
        "hidden: things it was never graded on",
    ),
)


async def one_try(case: Case, seed: int, sim: bool) -> tuple[list[str], End | None, float, str | None]:
    began, things = time.perf_counter(), (*case.things, *L.HOMES)
    things = tuple(name for name in OBJECTS if name in things)
    if sim:
        from ancilla.eyes import Eyes
        from ancilla.scene import TableScene
        from ancilla.simdesk import SimDesk

        env = TableScene(things, seed=seed, as_in_life=True)
        desk = SimDesk(env)
        truth = SimDesk(env, eyes=Eyes(env))  # the arms see things a little wrong, and grading mustn't
    else:
        desk = truth = FakeDesk(things)
    measured, measure = [], desk.measure
    desk.measure = lambda *args: measured.append(args) or measure(*args)
    moved, failed, said, problem = {}, [], "", None
    async with Agent(desk) as agent:
        for words in case.says:
            reply = await agent.say(words)
            moved |= {m.thing: m.spot for m in reply.moves if m.spot in DESTINATIONS}
            failed += [f"{m.thing} to {m.spot}: {m.outcome.reason}" for m in reply.moves if not m.outcome.ok]
            said, problem = reply.text, problem or reply.problem
        end = End({t.name: t.spot for t in truth.look()}, moved, truth.lamp_on, said, bool(measured), failed)
    wrong = [problem for rule in case.rules for problem in rule(end)]
    return wrong, end, time.perf_counter() - began, problem


def run(job: tuple[bool, int, int, bool]):
    hidden, k, seed, sim = job
    return asyncio.run(one_try((HIDDEN if hidden else TEN)[k], seed, sim))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--hidden", action="store_true")
    parser.add_argument("--tries", type=int, default=2)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--only", type=int, help="just this one, counted from 0")
    args = parser.parse_args()
    cases, seeds = HIDDEN if args.hidden else TEN, range(args.first, args.first + args.tries)
    chosen = range(len(cases)) if args.only is None else [args.only]
    jobs = [(args.hidden, k, seed, args.sim) for k in chosen for seed in seeds]
    with ProcessPoolExecutor(5, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(run, jobs))
    good, table = 0, []
    for k in chosen:
        case = cases[k]
        mine = [(job[2], *result) for job, result in zip(jobs, results, strict=True) if job[1] == k]
        right = sum(not wrong and not problem for _, wrong, _, _, problem in mine)
        good += right
        seconds = sum(m[3] for m in mine) / len(mine)
        table.append(f"{' / '.join(case.says):52} {right} of {len(mine)}  {seconds:4.0f} s  {case.tests}")
        for seed, wrong, end, _, problem in mine:
            print(
                f"\n{' / '.join(case.says)}, start {seed}: {'WRONG: ' + ', '.join(wrong) if wrong else 'right'}"
            )
            print("  asked for: " + ", ".join(f"{thing} -> {spot}" for thing, spot in end.moved.items()))
            missed = [
                f"{t} ended on {end.spots[t] or 'no spot'}" for t, s in end.moved.items() if end.spots[t] != s
            ]
            if missed:
                print(f"  not there: {', '.join(missed)}")
            for one in end.failed:
                print(f"  not done: {one}")
            if problem:
                print(f"  cut short: {problem}")
            print(f"  said: {end.said}")
    print("\n" + "\n".join(table))
    print(
        f"\n{good} of {len(results)} right"
        + (", with the simulated arms" if args.sim else ", with fake arms")
    )
    print("TEN OK" if good == len(results) else "LOOK AT THE WRONG ONES")


if __name__ == "__main__":
    main()
