"""Step 2, live: tell an arm where to go, and stop it.

uv run python scripts/drive.py            type commands while you watch
uv run python scripts/drive.py --save     saves a short video into outputs/ instead

In the terminal, type a spot such as trash_bin (add left or right to choose the arm), or:
  tour     the left arm visits all its spots       home    both arms go back to rest
  stop     freeze both arms (or press Enter)       resume  allow movement again
  spots    list the spots                          quit
Space in the 3D window also switches between stop and resume.
"""

import argparse
import queue
import threading
import time
from pathlib import Path

from ancilla import layout as L
from ancilla.arms import Arms, Result
from ancilla.scene import TableScene

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"
SPACE = 32


def choose_arm(spot: str) -> str:
    """The arm whose base is nearer, unless only the other one is meant to reach the spot."""
    y = L.SPOTS[spot].position[1]
    return min(L.SPOTS[spot].arms, key=lambda arm: abs(L.ARM_BASE[arm][1] - y))


def moves_for(words: list[str]) -> list[tuple[str, str]] | None:
    """Turn a typed command into (arm, place) moves, or None if it makes no sense."""
    if words == ["home"]:
        return [(arm, "home") for arm in L.ARMS]
    if words == ["tour"]:
        return [("left", s.name) for s in L.SPOTS.values() if "left" in s.arms] + [("left", "home")]
    arms = [word for word in words if word in L.ARMS]
    places = [word for word in words if word in L.SPOTS or word == "home"]
    if len(places) != 1 or len(arms) > 1 or len(arms) + len(places) != len(words):
        return None
    if places == ["home"]:
        return [(arm, "home") for arm in arms]
    return [(arms[0] if arms else choose_arm(places[0]), places[0])]


def toggle_stop(arms: Arms) -> None:
    if arms.stopped:
        arms.resume()
        print("resumed: ready for a new command")
    else:
        arms.stop()
        print("STOPPED (space or 'resume' to carry on)")


def listen(arms: Arms, todo: queue.Queue) -> None:
    """Runs beside the simulation, so a typed stop works while an arm is moving."""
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
        elif (moves := moves_for(words)) is None:
            print(
                "I don't know that one. Try: trash_bin, right trash_bin, tour, home, stop, resume, spots, quit"
            )
        else:
            todo.put(moves)


def run(arms: Arms, arm: str, place: str, on_tick) -> Result:
    result = arms.go_home(arm, on_tick) if place == "home" else arms.go_to(arm, place, on_tick)
    detail = f"{result.error * 1000:.1f} mm off, {result.seconds:.1f} s" if result.ok else "not done"
    print(f"{arm} arm: {result.reason} ({detail})")
    return result


def live(arms: Arms) -> None:
    import mujoco.viewer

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
        threading.Thread(target=listen, args=(arms, todo), daemon=True).start()
        while viewer.is_running():
            try:
                moves = todo.get_nowait()
            except queue.Empty:
                arms.tick()
                show()
                continue
            if moves is None:
                return
            for arm, place in moves:
                if not run(arms, arm, place, show).ok:
                    break


def save(arms: Arms, env: TableScene) -> None:
    import imageio.v2 as imageio

    OUTPUTS.mkdir(exist_ok=True)
    path, ticks = OUTPUTS / "step2.mp4", 0
    with imageio.get_writer(path, fps=25, macro_block_size=16) as video:

        def film() -> None:
            nonlocal ticks
            ticks += 1
            if ticks % 2 == 0:
                video.append_data(env.picture("user", 960, 608))

        for place in ("trash_bin", "back_left_corner", "table_centre"):
            run(arms, "left", place, film)

        def film_then_stop() -> None:
            film()
            if arms.data.time - set_off > 2.0 and not arms.stopped:
                arms.stop()

        set_off = arms.data.time
        run(arms, "left", "dish_tub", film_then_stop)
        for _ in range(75):  # a second and a half of standing still
            arms.tick()
            film()
        arms.resume()
        run(arms, "left", "dish_tub", film)
        run(arms, "left", "home", film)
    print("saved", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    env = TableScene(objects=(), seed=0, has_offscreen_renderer=args.save)
    env.reset()
    save(Arms(env), env) if args.save else live(Arms(env))
