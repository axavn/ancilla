"""Steps 2 and 3, live: tell an arm where to go or what to move, and stop it.

uv run python scripts/drive.py             type commands while you watch
uv run python scripts/drive.py --crowded   the same, with the other four objects on the table too
uv run python scripts/drive.py --seed 3    a different random start
uv run python scripts/drive.py --save      saves a short video into outputs/ instead

In the terminal, type:
  can trash_bin    move the can to a spot       trash_bin   just send a hand to a spot
  tour     the left arm visits all its spots    home        both arms go back to rest
  stop     freeze both arms (or press Enter)    resume      allow movement again
  spots    list the spots                       quit
Add left or right to choose the arm. Space in the 3D window also switches between stop and resume.
"""

import argparse
import queue
import threading
import time
from pathlib import Path

from ancilla import layout as L
from ancilla.arms import Arms, Result
from ancilla.mover import Mover
from ancilla.objects import OBJECTS
from ancilla.scene import TableScene

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"
SPACE = 32


Move = tuple[str, str | None, str]  # arm, object to move (or None for an empty hand), place


def choose_arm(mover: Mover, thing: str | None, spot: str) -> str:
    """Of the arms meant to reach the spot, the one nearer to the object, or to the spot if there is none."""
    y = mover.env.object_pose(thing)[0][1] if thing else L.SPOTS[spot].position[1]
    return min(L.SPOTS[spot].arms, key=lambda arm: abs(L.ARM_BASE[arm][1] - y))


def moves_for(mover: Mover, words: list[str]) -> list[Move] | None:
    """Turn a typed command into moves, or None if it makes no sense."""
    if words == ["home"]:
        return [(arm, None, "home") for arm in L.ARMS]
    if words == ["tour"]:
        return [("left", None, s.name) for s in L.SPOTS.values() if "left" in s.arms] + [
            ("left", None, "home")
        ]
    arms = [word for word in words if word in L.ARMS]
    things = [word for word in words if word in mover.env.object_names]
    places = [word for word in words if word in L.SPOTS or word == "home"]
    if len(places) != 1 or len(arms) > 1 or len(things) > 1 or len(arms + things + places) != len(words):
        return None
    if places == ["home"]:
        return None if things else [(arms[0], None, "home")]
    thing = things[0] if things else None
    return [(arms[0] if arms else choose_arm(mover, thing, places[0]), thing, places[0])]


def toggle_stop(arms: Arms) -> None:
    if arms.stopped:
        arms.resume()
        print("resumed: ready for a new command")
    else:
        arms.stop()
        print("STOPPED (space or 'resume' to carry on)")


def listen(mover: Mover, todo: queue.Queue) -> None:
    """Runs beside the simulation, so a typed stop works while an arm is moving."""
    arms = mover.arms
    while True:
        try:
            words = input().lower().split()
        except EOFError:
            return
        if words in ([], ["stop"]):
            arms.stop()
            print("STOPPED (space or 'resume' to carry on)")
        elif words == ["resume"]:
            arms.resume()
            print("resumed: ready for a new command")
        elif words == ["spots"]:
            print("  ".join(L.SPOTS))
        elif words == ["quit"]:
            arms.stop()
            todo.put(None)
            return
        elif (moves := moves_for(mover, words)) is None:
            print(
                "I don't know that one. Try: can trash_bin, right trash_bin, tour, home, stop, resume, spots, quit"
            )
        else:
            todo.put(moves)


def run(mover: Mover, move: Move, on_tick) -> Result:
    arm, thing, place = move
    if thing:
        result = mover.move(arm, thing, place, on_tick)
    elif place == "home":
        result = mover.arms.go_home(arm, on_tick)
    else:
        result = mover.arms.go_to(arm, place, on_tick)
    detail = f"{result.error * 1000:.1f} mm off, {result.seconds:.1f} s" if result.ok else "not done"
    print(f"{arm} arm: {result.reason} ({detail})")
    return result


def live(mover: Mover) -> None:
    import mujoco.viewer

    arms = mover.arms

    todo: queue.Queue = queue.Queue()

    def on_key(key: int) -> None:
        if key == SPACE:
            toggle_stop(arms)

    with mujoco.viewer.launch_passive(
        arms.model, arms.data, show_left_ui=False, show_right_ui=False, key_callback=on_key
    ) as viewer:
        viewer.opt.geomgroup[0] = 0  # hide the plain shapes used only for collisions
        viewer.opt.sitegroup[:] = 0
        viewer.cam.lookat[:] = (-0.05, 0, L.TABLE_HEIGHT + 0.1)
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.2, 180, -30
        next_frame = time.perf_counter()

        def show() -> None:
            nonlocal next_frame
            if not viewer.is_running():
                arms.stop()  # the window was closed, so abandon whatever is going on
                return
            viewer.sync()
            next_frame = max(next_frame + 0.02, time.perf_counter() - 0.1)
            time.sleep(max(0.0, next_frame - time.perf_counter()))

        print(__doc__.split("\n\n", 2)[2])
        threading.Thread(target=listen, args=(mover, todo), daemon=True).start()
        while viewer.is_running():
            try:
                moves = todo.get_nowait()
            except queue.Empty:
                arms.tick()
                show()
                continue
            if moves is None:
                return
            for move in moves:
                if not run(mover, move, show).ok:
                    break


def save(mover: Mover) -> None:
    import imageio.v2 as imageio

    OUTPUTS.mkdir(exist_ok=True)
    arms, path, ticks = mover.arms, OUTPUTS / "step3.mp4", 0
    with imageio.get_writer(path, fps=25, macro_block_size=16) as video:

        def film() -> None:
            nonlocal ticks
            ticks += 1
            if ticks % 2 == 0:
                video.append_data(mover.env.picture("user", 960, 608))

        def film_and_stop_while_carrying() -> None:
            film()
            if mover.holding["left"] and arms.hand("left")[0] < 0.1 and not arms.stopped:
                arms.stop()

        run(mover, ("left", "can", "table_centre"), film)
        run(mover, ("left", "can", "back_left"), film_and_stop_while_carrying)
        for _ in range(75):  # a second and a half of holding still
            arms.tick()
            film()
        arms.resume()
        run(mover, ("left", "can", "back_left"), film)
        run(mover, ("left", "can", "trash_bin"), film)
        run(mover, ("left", None, "home"), film)
    print("saved", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--crowded", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    env = TableScene(
        objects=tuple(OBJECTS) if args.crowded or args.save else ("can",),
        seed=args.seed,
        has_offscreen_renderer=args.save,
    )
    env.reset()
    if args.save:
        for name, x, y, turn in (
            ("can", 0.33, -0.30, 0.0),
            ("mug", 0.36, 0.33, 2.2),
            ("bowl", 0.20, 0.24, 0.0),
            ("pill_bottle", 0.40, 0.16, 0.0),
            ("textbook", 0.13, -0.02, 0.0),
        ):
            env.place(name, (x, y, 0.0), turn)
        save(Mover(env))
    else:
        live(Mover(env))
