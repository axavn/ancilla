"""Tell the arms what you need, in your own words. Uses a little of your Claude plan.

uv run python scripts/ask.py                             watch, and type what you want
uv run python scripts/ask.py --seed 3                    a different random desk
uv run python scripts/ask.py --save "I need to study"    saves a video into outputs/ instead
uv run python scripts/ask.py --film                      the desk of the final film, with the textbooks and dishes
uv run python scripts/ask.py --fake "I need to study"    no simulation: only shows what the agent decides

While you watch, type for example:
  I need to study      what you want. You can answer its questions, or change your mind afterwards
  stop                 freeze both arms at once (or press Enter, or space in the 3D window)
  resume               allow movement again. The old plan is forgotten, so say what you want now
  quit
"""

import argparse
import asyncio
import os
import queue
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np

from ancilla import layout as L
from ancilla.agent import Agent, Move, Reply
from ancilla.desk import FakeDesk, Moves, OnDone, Outcome, Seen
from ancilla.scene import TableScene, film_desk, hide_collision_shapes, messy_desk
from ancilla.simdesk import SimDesk
from ancilla.takes import FPS, Take

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"
SPACE = 32
SPEED_UP = 3  # how much faster than real time the video plays


def show_move(move: Move) -> None:
    print(f"  {move.thing} -> {move.spot}: {move.outcome.reason}")


def show_reply(reply: Reply) -> None:
    if reply.problem:
        print(f"(cut short: {reply.problem})")
    if reply.text and reply.problem != "stopped":
        print(reply.text)


class OnMainThread:
    """The desk, for an agent that runs beside the window. The window's own thread has to do the moving."""

    def __init__(self, desk: SimDesk):
        self.desk, self.jobs = desk, queue.Queue()

    def _ask(self, command, *args):
        answer: Future = Future()
        self.jobs.put((answer, command, args))
        return answer.result()

    def look(self) -> list[Seen]:
        return self._ask(self.desk.look)

    def put(self, thing: str, spot: str) -> Outcome:
        return self._ask(self.desk.put, thing, spot)

    def put_all(self, moves: Moves, on_done: OnDone = None) -> list[Outcome]:
        return self._ask(self.desk.put_all, moves, on_done)

    def switch_lamp(self, on: bool) -> Outcome:
        return self._ask(self.desk.switch_lamp, on)

    def measure(self, thing: str, direction: str) -> Outcome:
        return self._ask(self.desk.measure, thing, direction)

    @property
    def lamp_on(self) -> bool:
        return self.desk.lamp_on

    def do_next(self) -> bool:
        """Carry out one waiting command, if there is one."""
        try:
            answer, command, args = self.jobs.get_nowait()
        except queue.Empty:
            return False
        try:
            answer.set_result(command(*args))
        except Exception as error:  # noqa: BLE001 - whoever asked has to hear about it
            answer.set_exception(error)
        return True

    # Stop doesn't wait in line.
    def stop(self) -> None:
        self.desk.stop()

    def resume(self) -> None:
        self.desk.resume()

    @property
    def stopped(self) -> bool:
        return self.desk.stopped


async def talk(desk: OnMainThread, typed: asyncio.Queue) -> None:
    """Runs beside the window: passes what is typed on to the agent. Stop never waits for the agent."""
    async with Agent(desk, on_move=show_move) as agent:
        print("Ready. What do you need?")
        working: asyncio.Task | None = None
        while (words := await typed.get()) is not None:
            if words in ("", "stop"):
                await agent.stop()
                print("STOPPED (type 'resume' to carry on)")
            elif words == "resume":
                desk.resume()
                print("resumed: what do you need?")
            elif desk.stopped:
                print("The arms are stopped. Type 'resume' first.")
            elif working and not working.done():
                print("Still busy. Type 'stop' to interrupt.")
            else:

                async def answer(words: str = words) -> None:
                    show_reply(await agent.say(words))

                working = asyncio.create_task(answer())
        await agent.stop()


def live(env: TableScene) -> None:
    import mujoco.viewer

    next_frame = time.perf_counter()

    def show() -> None:
        nonlocal next_frame
        if not viewer.is_running():
            desk.stop()  # the window was closed, so abandon whatever is going on
            return
        viewer.sync()
        next_frame = max(next_frame + 0.02, time.perf_counter() - 0.1)
        time.sleep(max(0.0, next_frame - time.perf_counter()))

    sim = SimDesk(env, show)
    desk, arms = OnMainThread(sim), sim.mover.arms
    loop, typed, done = asyncio.new_event_loop(), asyncio.Queue(), threading.Event()

    def pass_on(words: str | None) -> None:
        loop.call_soon_threadsafe(typed.put_nowait, words)

    def listen() -> None:
        while True:
            try:
                words = input().strip()
            except EOFError:
                return
            if words.lower() in ("", "stop"):
                desk.stop()  # right here, not when the agent gets round to it
            if words.lower() == "quit":
                pass_on(None)
                return
            pass_on(words.lower() if words.lower() in ("stop", "resume") else words)

    def converse() -> None:
        try:
            loop.run_until_complete(talk(desk, typed))
        finally:
            done.set()

    def on_key(key: int) -> None:
        if key == SPACE:
            if arms.stopped:
                pass_on("resume")
            else:
                desk.stop()
                pass_on("stop")

    with mujoco.viewer.launch_passive(
        arms.model, arms.data, show_left_ui=False, show_right_ui=False, key_callback=on_key
    ) as viewer:
        hide_collision_shapes(viewer.opt)
        viewer.opt.sitegroup[:] = 0
        viewer.cam.lookat[:] = (-0.05, 0, L.TABLE_HEIGHT + 0.1)
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.2, 180, -30
        print(__doc__.split("\n\n", 2)[2])
        threading.Thread(target=listen, daemon=True).start()
        threading.Thread(target=converse, daemon=True).start()
        while viewer.is_running() and not done.is_set():
            if not desk.do_next():
                arms.tick()
                show()
    if not done.is_set():
        pass_on(None)
        while not done.wait(0.05):
            desk.do_next()  # so that the agent isn't left waiting for an answer
        sys.stdout.flush()
        os._exit(0)  # the thread that waits for typing can't be ended any other way


def save(env: TableScene, words: str, name: str) -> None:
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    OUTPUTS.mkdir(exist_ok=True)
    path, font, failed, ticks = OUTPUTS / f"{name}.mp4", ImageFont.load_default(20), "", 0
    take = Take(env)

    def frame() -> np.ndarray:
        picture = Image.fromarray(np.ascontiguousarray(env.picture("user", 960, 608)))
        drawing = ImageDraw.Draw(picture)
        drawing.rectangle((0, 0, 960, 62), fill="#1b1f24")
        drawing.text((14, 6), f'"{words}"', font=font, fill="white")
        drawing.text(
            (14, 33), failed or desk.together.doing(), font=font, fill="#f0b27a" if failed else "#9fd3a8"
        )
        return np.asarray(picture)

    def film() -> None:
        nonlocal ticks
        ticks += 1
        if ticks % (50 // FPS) == 0:
            take.snap(desk.together.doing())
        if ticks % (2 * SPEED_UP) == 0:
            video.append_data(frame())

    def done(move: Move) -> None:
        nonlocal failed
        show_move(move)
        if not move.outcome.ok:
            failed = move.outcome.reason
            for _ in range(40):  # time to read what went wrong
                video.append_data(frame())
            failed = ""

    desk = SimDesk(env, film)
    with imageio.get_writer(path, fps=25, macro_block_size=16) as video:

        async def ask() -> Reply:
            async with Agent(desk, on_move=done) as agent:
                reply = await agent.say(words)

                def ending() -> None:
                    for _ in range(50):
                        video.append_data(frame())

                await agent._do(ending)
                return reply

        reply = asyncio.run(ask())
        show_reply(reply)
    print("saved", take.save(OUTPUTS / "takes" / f"{name}.npz"))
    print("saved", path)


async def pretend(words: str, seed: int) -> None:
    async with Agent(FakeDesk(messy_desk(np.random.default_rng(seed))), on_move=show_move) as agent:
        show_reply(await agent.say(words))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--save", metavar="WORDS")
    parser.add_argument("--fake", metavar="WORDS")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--film", action="store_true", help="start from the desk of the final film")
    parser.add_argument("--name", default="agent", help="what to call the video")
    args = parser.parse_args()
    desk = film_desk(args.seed) if args.film else TableScene(seed=args.seed)
    if args.fake:
        asyncio.run(pretend(args.fake, args.seed))
    elif args.save:
        save(desk, args.save, args.name)
    else:
        live(desk)
