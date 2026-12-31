"""One labelled picture of every object, saved into outputs/.   uv run python scripts/draw_objects.py"""

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ancilla import layout as L
from ancilla.objects import OBJECTS
from ancilla.scene import TableScene, looks

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"
TILE, COLUMNS = (320, 280), 6
STAGE = (0.30, 0.0)  # the empty front of the table
TURN = {"camera": -50, "charger": -35}  # to show the lens and the prongs; the rest look best at 125 degrees


def portrait(name: str) -> Image.Image:
    """A close look at one thing, from the user's side."""
    env = TableScene((name,) if name in OBJECTS else (), seed=0)
    model, data = env.mj
    if name in OBJECTS:
        env.place(name, (*STAGE, 0.0), np.radians(TURN.get(name, 125)))
        (x, y), size = STAGE, max(2 * OBJECTS[name].radius, OBJECTS[name].height)
        middle = OBJECTS[name].height / 2
    else:
        (x, y), size, middle = {"laptop": L.LAPTOP[:2], "lamp": L.LAMP, L.POWER: L.STRIP}[name], 0.36, 0.13
        for arm in L.ARMS:  # out of the picture
            data.joint(f"{arm}/joint2").qpos = -1.5
    if name == "lamp":
        size, middle = 0.5, 0.2
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (x, y, L.TABLE_HEIGHT + middle)
    camera.distance, camera.azimuth, camera.elevation = 2.1 * size + 0.08, 245 if name == "lamp" else 180, -28
    with mujoco.Renderer(model, TILE[1], TILE[0]) as renderer:
        renderer.update_scene(data, camera, looks())
        return Image.fromarray(renderer.render().copy())


def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    names = ["laptop", *L.FIXED, *L.HOMES, *(name for name in OBJECTS if name not in L.HOMES)]
    rows = -(-len(names) // COLUMNS)
    sheet, font = Image.new("RGB", (TILE[0] * COLUMNS, TILE[1] * rows)), ImageFont.load_default(20)
    draw = ImageDraw.Draw(sheet)
    for i, name in enumerate(names):
        x, y = i % COLUMNS * TILE[0], i // COLUMNS * TILE[1]
        sheet.paste(portrait(name), (x, y))
        note = "stays put" if name in L.FIXED else "has a home" if name in ("laptop", *L.HOMES) else "loose"
        draw.rectangle((x, y + TILE[1] - 32, x + TILE[0], y + TILE[1]), fill="#1b1f24")
        draw.text((x + 10, y + TILE[1] - 28), f"{name}  ({note})", font=font, fill="white")
    sheet.save(OUTPUTS / "objects.png")
    print(f"saved {OUTPUTS / 'objects.png'}, {len(names)} things")


if __name__ == "__main__":
    main()
