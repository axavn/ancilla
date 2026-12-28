"""Steps 2 and 3, live: tell an arm where to go or what to move, and stop it.

uv run python scripts/drive.py             type commands while you watch
uv run python scripts/drive.py --seed 3    a different random start
uv run python scripts/drive.py --save      saves a short video into outputs/ instead

In the terminal, type:
  mug dish_tub     move an object to a spot     trash_bin   just send a hand to a spot
  tour     the left arm visits all its spots    home        both arms go back to rest
  laptop table_right    both arms carry it; laptop usual_place brings it back
  stop     freeze both arms (or press Enter)    resume      allow movement again
  spots    list the spots                       quit
The arms work out who does it, and pass things across if they have to. Add left or right to choose. Space in the 3D window also switches between stop and resume.
"""

import argparse
import queue
import threading
import time
from pathlib import Path

from ancilla import layout as L
from ancilla.arms import Arms, Result
from ancilla.both_hands import LAPTOP
from ancilla.mover import Mover
from ancilla.objects import FIRST_FIVE
from ancilla.scene import TableScene, hide_collision_shapes

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"
SPACE = 32


Move = tuple[str | None, str | None, str]  # arm (None: whichever can), object (None: empty hand), place


def moves_for(mover: Mover, words: list[str]) -> list[Move] | None:
    """Turn a typed command into moves, or None if it makes no sense."""
    if words == ["home"]:
        return [(arm, None, "home") for arm in L.ARMS]
    if words == ["tour"]:
        return [("left", None, s.name) for s in L.SPOTS.values() if "left" in s.arms] + [
            ("left", None, "home")
        ]
    arms = [word for word in words if word in L.ARMS]
    things = [word for word in words if word in (*mover.env.object_names, LAPTOP)]
    places = [word for word in words if word in (*L.SPOTS, L.USUAL_PLACE, "home")]
    if len(places) != 1 or len(arms) > 1 or len(things) > 1 or len(arms + things + places) != len(words):
        return None
    if places == ["home"]:
        return [(arms[0], None, "home")] if arms and not things else None
    thing = things[0] if things else None
    if places == [L.USUAL_PLACE] and thing != LAPTOP:
        return None
    arm = arms[0] if arms else None if thing else L.SPOTS[places[0]].arms[0]
    return [(arm, thing, places[0])]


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
                "I don't know that one. Try: mug dish_tub, right trash_bin, tour, home, stop, resume, spots, quit"
            )
        else:
            todo.put(moves)


def run(mover: Mover, move: Move, on_tick) -> Result:
    arm, thing, place = move
    if thing and arm is None:
        result = mover.put(thing, place, on_tick)
    elif thing:
        result = mover.move(arm, thing, place, on_tick)
    elif place == "home":
        result = mover.arms.go_home(arm, on_tick)
    else:
        result = mover.arms.go_to(arm, place, on_tick)
    detail = f"{result.seconds:.1f} s" if result.ok else "not done"
    if result.ok and result.error == result.error:  # not NaN: anywhere in the tub or bin will do
        detail = f"{result.error * 1000:.1f} mm off, {detail}"
    print(f"{f'{arm} arm: ' if arm else ''}{result.reason} ({detail})")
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
        hide_collision_shapes(viewer.opt)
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
    arms, path, ticks = mover.arms, OUTPUTS / "desk.mp4", 0
    with imageio.get_writer(path, fps=25, macro_block_size=16) as video:

        def film() -> None:
            nonlocal ticks
            ticks += 1
            if ticks % 2 == 0:
                video.append_data(mover.env.picture("user", 960, 608))

        def film_and_stop_while_carrying() -> None:
            film()
            if mover.holding["left"] and arms.hand("left")[0] < 0.0 and not arms.stopped:
                arms.stop()

        run(mover, ("left", "textbook", "back_left"), film_and_stop_while_carrying)
        for _ in range(75):  # a second and a half of holding still
            arms.tick()
            film()
        arms.resume()
        run(mover, ("left", "textbook", "back_left"), film)
        run(mover, (None, "can", "trash_bin"), film)
        run(mover, (None, "mug", "dish_tub"), film)
        run(mover, (None, "pill_bottle", "back_right_corner"), film)
        run(mover, ("right", None, "home"), film)
    print("saved", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    # The first five, because it can move most of those, and everything that has a home, for a real desk.
    env = TableScene((*FIRST_FIVE, *L.HOMES), seed=args.seed)
    env.reset()
    if args.save:
        for name, x, y, turn in (
            ("can", 0.33, -0.30, 0.0),
            ("mug", 0.36, 0.33, 2.2),
            ("bowl", 0.20, 0.12, 0.0),
            ("pill_bottle", 0.40, 0.16, 0.0),
            ("textbook", 0.17, -0.10, 0.5),
        ):
            env.place(name, (x, y, 0.0), turn)
        save(Mover(env))
    else:
        live(Mover(env))
