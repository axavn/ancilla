"""Pictures that explain the layout, saved into outputs/.   uv run python scripts/draw_layout.py"""

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ancilla import layout as L
from ancilla.reach import ArmSolver, reach_spot
from ancilla.scene import TableScene

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"


def to_pixel(model, camera: str, point, width: int, height: int) -> tuple[float, float]:
    """Where a point (from the table centre) lands in a camera's picture."""
    cam = model.camera(camera)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    axes = data.cam_xmat[cam.id].reshape(3, 3)
    x, y, z = axes.T @ (np.asarray(point) + (0, 0, L.TABLE_HEIGHT) - data.cam_xpos[cam.id])
    scale = height / 2 / np.tan(np.radians(cam.fovy[0]) / 2)
    return width / 2 - x / z * scale, height / 2 + y / z * scale


def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    env = TableScene(objects=(), seed=0, has_offscreen_renderer=True)
    env.reset()
    model, data = env.mj

    # Move the arms aside so they don't cover the labels. This is only for the picture.
    for index in range(2):
        data.qpos[model.joint(f"robot{index}_joint2").qposadr[0]] = -1.2
        data.qpos[model.joint(f"robot{index}_joint4").qposadr[0]] = -2.8
    mujoco.mj_forward(model, data)
    image = Image.fromarray(np.ascontiguousarray(env.picture("user")))
    draw, font = ImageDraw.Draw(image), ImageFont.load_default(18)
    for spot in L.SPOTS.values():
        x, y = to_pixel(model, "user", spot.position, *image.size)
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#ff5a36", outline="white")
        box = draw.textbbox((x, y + 18), spot.name, font=font, anchor="mm")
        draw.rounded_rectangle((box[0] - 6, box[1] - 4, box[2] + 6, box[3] + 4), 5, fill="#1b1f24")
        draw.text((x, y + 18), spot.name, font=font, fill="white", anchor="mm")
    image.save(OUTPUTS / "spots.png")

    # The hardest reach, with both arms in their low shelves.
    env.reset()
    model, data = env.mj  # a reset builds a new simulation, so the old pair is out of date
    for index, arm in enumerate(L.ARMS):
        path = reach_spot(ArmSolver(model, arm), L.SPOTS[f"{arm}_shelf_low"])
        for k in range(7):
            data.qpos[model.joint(f"robot{index}_joint{k + 1}").qposadr[0]] = path[-1].joints[k]
    mujoco.mj_forward(model, data)
    imageio.imwrite(OUTPUTS / "low_shelf.png", env.picture("corner"))
    print("saved spots.png and low_shelf.png in", OUTPUTS)


if __name__ == "__main__":
    main()
