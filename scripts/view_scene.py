"""Look at the scene.

uv run python scripts/view_scene.py              live 3D window (drag to turn, scroll to zoom)
uv run python scripts/view_scene.py --save       saves pictures into outputs/
uv run python scripts/view_scene.py --seed 3     a different random start
"""

import argparse
import time
from pathlib import Path

from ancilla import layout as L
from ancilla.arms import Arms
from ancilla.scene import CAMERAS, TableScene, hide_collision_shapes

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"


def save(env: TableScene) -> None:
    import imageio.v2 as imageio

    OUTPUTS.mkdir(exist_ok=True)
    for camera in CAMERAS:
        picture = env.picture(camera)
        if picture.std() < 5:
            raise RuntimeError("the picture came out blank; run it again")
        imageio.imwrite(OUTPUTS / f"scene_{camera}.png", picture)
        print("saved", OUTPUTS / f"scene_{camera}.png")


def watch(env: TableScene) -> None:
    import mujoco.viewer

    model, data = env.mj
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        hide_collision_shapes(viewer.opt)
        viewer.opt.sitegroup[:] = 0
        viewer.cam.lookat[:] = (-0.05, 0, L.TABLE_HEIGHT + 0.1)
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.0, 180, -30
        arms = Arms(env)  # they hold themselves still
        while viewer.is_running():
            start = time.perf_counter()
            arms.tick()
            viewer.sync()
            time.sleep(max(0, 0.02 - (time.perf_counter() - start)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    env = TableScene(seed=args.seed)
    env.reset()
    save(env) if args.save else watch(env)
