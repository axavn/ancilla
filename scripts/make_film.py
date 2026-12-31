"""Joins the pictures that Blender drew into a film, with what was asked and what the arms are doing underneath.

uv run python scripts/make_film.py outputs/takes/final.npz outputs/real/final outputs/final.mp4 --words "I need to study"
    --speed 4    the same as given to blender_render.py

The words underneath come from the recording. The last pictures say who made the 3D models.
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 25
SMALL = ["-crf", "24", "-movflags", "+faststart"]  # 8 MB for 80 seconds, so that it can be sent to a phone
CREDITS = (
    "Simulated in MuJoCo, drawn in Blender from the recorded motion",
    "3D scans: Google Scanned Objects by Google Research (CC BY 4.0)",
    "Calculator: Niilo Poutanen, cutlery: Okayest (Sketchfab, CC BY 4.0)",
    "Other models: Poly Haven (CC0). Robot arms: MuJoCo Menagerie's Franka Panda",
)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def written(picture: Image.Image, asked: str, doing: str, speed: int) -> Image.Image:
    """The picture with a dark band at the bottom."""
    w, h = picture.size
    band, big, small = Image.new("RGBA", (w, h), (0, 0, 0, 0)), font(h // 30, True), font(h // 38)
    draw, top = ImageDraw.Draw(band), h - h // 9
    draw.rectangle((0, top, w, h), fill=(12, 15, 20, 190))
    draw.text((w // 60, top + h // 70), asked, font=big, fill="white")
    draw.text((w // 60, top + h // 16), doing, font=small, fill=(170, 220, 185))
    note = f"simulation, {speed}x speed, planning pauses left out"
    draw.text(
        (w - w // 60 - draw.textlength(note, font=small), top + h // 16),
        note,
        font=small,
        fill=(190, 190, 195),
    )
    return Image.alpha_composite(picture.convert("RGBA"), band).convert("RGB")


def ending(picture: Image.Image) -> Image.Image:
    w, h = picture.size
    dark = Image.blend(picture, Image.new("RGB", (w, h), (10, 12, 16)), 0.78)
    draw = ImageDraw.Draw(dark)
    for k, line in enumerate(CREDITS):
        f = font(h // 28, k == 0)
        draw.text(
            ((w - draw.textlength(line, font=f)) / 2, h * (0.40 + 0.08 * k)), line, font=f, fill="white"
        )
    return dark


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("take", type=Path)
    parser.add_argument("pictures", type=Path)
    parser.add_argument("out", type=Path)
    said = parser.add_mutually_exclusive_group(required=True)
    said.add_argument("--words", help="what the person said")
    said.add_argument("--title", help="for a film that nobody asked for in words")
    parser.add_argument("--speed", type=int, default=3)
    parser.add_argument("--hold", type=int, help="the picture to stand still at for two seconds")
    args = parser.parse_args()
    doing = np.load(args.take)["words"]
    files = sorted(args.pictures.glob("[0-9]*.png"))
    missing = set(range(len(files))) - {int(file.stem) for file in files}
    empty = [file.name for file in files if not file.stat().st_size]
    if not files or missing or empty:
        raise SystemExit(
            f"not finished: {len(files)} pictures, missing {sorted(missing)[:5]}, empty {empty[:5]}"
        )
    with imageio.get_writer(args.out, fps=FPS, macro_block_size=8, quality=None, output_params=SMALL) as film:
        for file in files:
            words = str(doing[min(int(file.stem) * args.speed, len(doing) - 1)]).replace("_", " ")
            picture = Image.open(file).convert("RGB")
            shown = np.asarray(written(picture, args.title or f"“{args.words}”", words, args.speed))
            for _ in range(2 * FPS if int(file.stem) == args.hold else 1):
                film.append_data(shown)
        for _ in range(FPS):
            film.append_data(shown)
        for _ in range(3 * FPS):
            film.append_data(np.asarray(ending(picture)))
    print("saved", args.out, f"{(len(files) + 4 * FPS) / FPS:.0f} s")


if __name__ == "__main__":
    main()
