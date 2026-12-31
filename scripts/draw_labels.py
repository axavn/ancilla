"""Draws the covers, labels and screens for the things in the film that no free 3D model was found for, into models/labels/.

uv run python scripts/draw_labels.py

All of it is made up here. The textbooks have covers of our own, because real ones are protected by copyright.
"""

import itertools
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

TO = Path(__file__).resolve().parents[1] / "models" / "labels"
INK, PAPER = (24, 28, 36), (246, 243, 234)


def font(size: int, bold: bool = True, serif: bool = False):
    names = ("georgiab.ttf", "georgia.ttf") if serif else ("arialbd.ttf", "arial.ttf")
    try:
        return ImageFont.truetype(names[not bold], size)
    except OSError:
        return ImageFont.load_default(size)


def blank(w: int, h: int, top, bottom=None) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    fade = np.linspace(0, 1, h)[:, None, None]
    rows = np.array(top) * (1 - fade) + np.array(bottom or top) * fade
    picture = Image.fromarray(np.broadcast_to(rows, (h, w, 3)).astype(np.uint8).copy())
    return picture, ImageDraw.Draw(picture)


def middle(draw, y, words, size, fill, w, **kind) -> None:
    f = font(size, **kind)
    while draw.textlength(words, font=f) > w * 0.9:
        size -= 2
        f = font(size, **kind)
    draw.text(((w - draw.textlength(words, font=f)) / 2, y), words, font=f, fill=fill)


# --- books --------------------------------------------------------------------------------------


def linear_algebra(draw, box) -> None:
    """A grid, and the same grid after a matrix has worked on it."""
    x0, y0, x1, y1 = box
    cx, cy, unit = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 9
    turn = np.array([[1.0, 0.55], [0.30, 1.0]])
    for matrix, colour, wide in ((np.eye(2), (70, 104, 160), 2), (turn, (255, 196, 84), 4)):
        for k in range(-3, 4):
            for a, b in (((k, -3), (k, 3)), ((-3, k), (3, k))):
                (ax, ay), (bx, by) = matrix @ a, matrix @ b
                draw.line((cx + ax * unit, cy - ay * unit, cx + bx * unit, cy - by * unit), colour, wide)
    for vector, colour in (((1, 0), (240, 92, 86)), ((0, 1), (102, 214, 160))):
        x, y = turn @ np.array(vector) * 2
        draw.line((cx, cy, cx + x * unit, cy - y * unit), colour, 12)
        draw.ellipse((cx + x * unit - 13, cy - y * unit - 13, cx + x * unit + 13, cy - y * unit + 13), colour)


def calculus(draw, box) -> None:
    """The area under a curve, in ever thinner bars."""
    x0, y0, x1, y1 = box

    def curve(t):
        return 0.30 + 0.42 * t + 0.22 * np.sin(5.2 * t)

    edges = 1 - np.linspace(1, 0, 15) ** 1.7
    for a, b in itertools.pairwise(edges):
        top = y1 - curve((a + b) / 2) * (y1 - y0)
        draw.rectangle((x0 + a * (x1 - x0), top, x0 + b * (x1 - x0), y1), (250, 214, 150), (190, 70, 40), 3)
    points = [(x0 + t * (x1 - x0), y1 - curve(t) * (y1 - y0)) for t in np.linspace(0, 1, 200)]
    draw.line(points, (255, 255, 255), 9)
    draw.line((x0, y0, x0, y1, x1, y1), (255, 255, 255), 6)


def physics(draw, box) -> None:
    """Two sources of waves, and the pattern where they meet."""
    x0, y0, x1, y1 = box
    draw.rectangle(box, (10, 24, 34))
    a, b = np.array((x0 + (x1 - x0) * 0.32, y1)), np.array((x0 + (x1 - x0) * 0.68, y1))
    for r in range(24, int(y1 - y0), 34):
        for source, colour in ((a, (70, 200, 220)), (b, (244, 140, 90))):
            draw.arc((source[0] - r, source[1] - r, source[0] + r, source[1] + r), 180, 360, colour, 5)
    for source in (a, b):
        draw.ellipse((source[0] - 13, source[1] - 26, source[0] + 13, source[1]), (255, 255, 255))


def plain(draw, box) -> None:
    x0, y0, x1, y1 = box
    for k in range(6):
        inset = k * (x1 - x0) / 14
        draw.ellipse((x0 + inset, y0 + inset, x1 - inset, y1 - inset), outline=(240, 226, 190), width=5)


BOOKS = {  # name: title, line below, colours, picture
    "linear_algebra": ("LINEAR ALGEBRA", "Vectors, Matrices and Spaces", (18, 38, 78), (12, 24, 52), linear_algebra),
    "calculus": ("CALCULUS", "Limits, Derivatives, Integrals", (196, 62, 38), (140, 34, 26), calculus),
    "physics": ("PHYSICS", "Motion, Waves and Fields", (16, 92, 98), (8, 50, 60), physics),
    "textbook": ("CHEMISTRY", "Atoms, Bonds, Reactions", (150, 30, 40), (96, 16, 28), plain),
    "novel": ("The Long Tide", "a novel", (34, 92, 80), (18, 52, 52), plain),
    "cookbook": ("WEEKNIGHT COOKING", "80 simple dinners", (222, 136, 52), (190, 96, 30), plain),
}  # fmt: skip


def cover(name: str) -> None:
    title, below, top, bottom, art = BOOKS[name]
    w, h = 850, 1200
    picture, draw = blank(w, h, top, bottom)
    draw.rectangle((0, 0, 34, h), tuple(int(v * 0.72) for v in top))  # the fold beside the spine
    middle(draw, 90, title, 104, (255, 255, 255), w, serif=name == "novel")
    middle(draw, 220, below, 42, (232, 226, 206), w, bold=False)
    art(draw, (130, 380, 740, 990) if name != "novel" else (210, 420, 640, 850))
    if name in ("linear_algebra", "calculus", "physics", "textbook"):
        middle(draw, 1080, "SECOND EDITION", 34, (232, 226, 206), w)
    picture.save(TO / f"{name}_cover.png")
    spine, draw = blank(1200, 180, top, bottom)
    draw.text((90, 42), title, font=font(84, serif=name == "novel"), fill=(255, 255, 255))
    draw.rectangle((1080, 0, 1096, 180), (232, 226, 206))
    spine.save(TO / f"{name}_spine.png")


# --- food and drink -----------------------------------------------------------------------------


def can() -> None:
    w, h = 1600, 780
    picture, draw = blank(w, h, (20, 128, 86), (8, 84, 62))
    rng = np.random.default_rng(4)
    for x, y, r in rng.uniform((0, 0, 4), (w, h, 26), (150, 3)):
        draw.ellipse((x - r, y - r, x + r, y + r), outline=(86, 190, 140), width=3)
    for start in (0, w // 2):
        draw.ellipse((start + 210, 150, start + 610, 550), (250, 222, 74))
        for a in np.linspace(0, 2 * np.pi, 10, endpoint=False):
            draw.line(
                (start + 410, 350, start + 410 + 180 * np.cos(a), 350 + 180 * np.sin(a)), (255, 244, 170), 8
            )
        f = font(150)
        draw.text(
            (start + 400 - draw.textlength("LIMA", font=f) / 2, 270),
            "LIMA",
            (255, 255, 255),
            f,
            stroke_width=9,
            stroke_fill=(8, 70, 50),
        )
        f = font(46)
        draw.text(
            (start + 400 - draw.textlength("sparkling lemon", font=f) / 2, 610),
            "sparkling lemon",
            (255, 255, 255),
            f,
        )
    picture.save(TO / "can.png")


def chips() -> None:
    w, h = 900, 1200
    picture, draw = blank(w, h, (206, 44, 34), (150, 20, 24))
    draw.rectangle((0, 0, w, 70), (232, 226, 214))
    draw.rectangle((0, h - 60, w, h), (232, 226, 214))
    middle(draw, 170, "CRISPO", 190, (255, 232, 120), w)
    middle(draw, 390, "sea salt potato chips", 50, (255, 255, 255), w)
    rng = np.random.default_rng(2)
    for x, y, r, a in rng.uniform((180, 600, 90, 0.55), (720, 980, 140, 0.8), (16, 4)):
        draw.ellipse((x - r, y - r * a, x + r, y + r * a), (246, 200, 92), (196, 134, 40), 6)
        draw.arc((x - r * 0.7, y - r * a * 0.6, x + r * 0.5, y + r * a * 0.4), 190, 330, (255, 226, 146), 8)
    picture.save(TO / "chip_bag.png")


def cookies() -> None:
    w, h = 1300, 700
    picture, draw = blank(w, h, (186, 34, 34), (150, 18, 26))
    rng = np.random.default_rng(6)
    for x, y in ((880, 230), (1090, 420), (820, 500), (1130, 160)):
        r = 160
        draw.ellipse((x - r, y - r, x + r, y + r), (214, 158, 88), (160, 104, 46), 8)
        for a, d in zip(rng.uniform(0, 6.28, 14), rng.uniform(10, 130, 14), strict=True):
            cx, cy = x + d * np.cos(a), y + d * np.sin(a)
            draw.ellipse((cx - 17, cy - 13, cx + 17, cy + 13), (74, 40, 24))
    draw.text(
        (60, 190), "COOKIES", font=font(140), fill=(255, 226, 110), stroke_width=8, stroke_fill=(96, 10, 14)
    )
    draw.text((66, 370), "chocolate chip", font=font(60, False), fill=(255, 255, 255))
    picture.save(TO / "cookies.png")
    side, draw = blank(1300, 350, (150, 18, 26))
    middle(draw, 90, "COOKIES", 150, (255, 226, 110), 1300)
    side.save(TO / "cookies_side.png")


def small_labels() -> None:
    picture, draw = blank(1500, 640, (30, 150, 118), (18, 116, 92))
    draw.polygon([(1000, 0), (1500, 0), (1500, 640), (840, 640)], (240, 248, 244))
    draw.text((90, 170), "FRESH", font=font(230), fill=(255, 255, 255))
    draw.text((100, 430), "spearmint gum", font=font(84, False), fill=(222, 246, 236))
    draw.text((1080, 250), "15", font=font(190), fill=(18, 116, 92))
    picture.save(TO / "gum.png")

    picture, draw = blank(1600, 460, (244, 238, 226))
    for start in (0, 800):
        draw.rectangle((start + 60, 40, start + 740, 420), outline=(120, 96, 76), width=5)
        for y, words, size in ((90, "CEDAR & FIG", 88), (230, "hand poured candle", 44), (320, "200 g", 38)):
            f = font(size, serif=True)
            draw.text((start + 400 - draw.textlength(words, font=f) / 2, y), words, font=f, fill=(84, 62, 48))
    picture.save(TO / "candle.png")

    picture, draw = blank(700, 1000, (28, 134, 122), (16, 96, 92))
    for start in (0, 350):
        line = Image.new("RGBA", (900, 220), (0, 0, 0, 0))
        ImageDraw.Draw(line).text((60, 30), "MINT BALM", font=font(130), fill=(255, 255, 255))
        line = line.rotate(90, expand=True)
        picture.paste(line, (start + 60, 50), line)
    picture.save(TO / "lip_balm.png")

    picture, draw = blank(1000, 420, (44, 96, 170), (24, 62, 130))
    draw.text((60, 90), "OAT BAR", font=font(190), fill=(255, 224, 120))
    draw.text((70, 310), "honey & almond", font=font(64, False), fill=(255, 255, 255))
    picture.save(TO / "wrapper.png")


# --- screens ------------------------------------------------------------------------------------


def hills(w: int, h: int, top, bottom, seed: int) -> Image.Image:
    picture, draw = blank(w, h, top, bottom)
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, 200)
    for k in range(5):
        a, b, c = rng.uniform(0, 6.28, 3)
        y = (
            0.42
            + 0.12 * k
            + 0.07 * np.sin(5 * x + a)
            + 0.035 * np.sin(12 * x + b)
            + 0.012 * np.sin(31 * x + c)
        )
        shade = tuple(int(v * (0.80 - 0.15 * k)) for v in bottom)
        draw.polygon([(0, h), *zip(x * w, y * h, strict=True), (w, h)], shade)
    return picture.filter(ImageFilter.GaussianBlur(1.2))


def screens() -> None:
    w, h = 1600, 900
    picture = hills(w, h, (96, 142, 214), (236, 176, 150), 3)
    draw = ImageDraw.Draw(picture)
    draw.rounded_rectangle((210, 70, 1180, 800), 18, (252, 252, 252))
    draw.rounded_rectangle((210, 70, 1180, 122), 18, (226, 229, 234))
    for k, colour in enumerate(((238, 96, 86), (244, 190, 79), (98, 200, 86))):
        draw.ellipse((232 + 34 * k, 86, 252 + 34 * k, 106), colour)
    draw.text((290, 160), "Lecture 12: Eigenvalues", font=font(50), fill=INK)
    draw.text((290, 250), "A v = λ v", font=font(66, serif=True), fill=(40, 84, 170))
    rng = np.random.default_rng(1)
    for k, wide in enumerate(rng.uniform(520, 800, 9)):
        draw.rounded_rectangle((290, 370 + 42 * k, 290 + wide, 384 + 42 * k), 6, (196, 200, 208))
    draw.rounded_rectangle((1220, 70, 1520, 420), 18, (30, 34, 44))
    draw.text((1254, 110), "14:05", font=font(76), fill=(255, 255, 255))
    draw.text(
        (1256, 210), "Linear algebra\nexam: tomorrow", font=font(32, False), fill=(190, 198, 214), spacing=10
    )
    draw.rounded_rectangle((500, 826, 1100, 888), 24, (240, 240, 244))
    for k, colour in enumerate(
        (
            (66, 133, 244),
            (52, 168, 83),
            (251, 188, 5),
            (234, 67, 53),
            (130, 90, 220),
            (40, 44, 52),
            (0, 170, 190),
        )
    ):
        draw.rounded_rectangle((530 + 80 * k, 834, 578 + 80 * k, 882), 12, colour)
    picture.save(TO / "laptop_screen.png")

    w, h = 1000, 1400
    picture = hills(w, h, (84, 74, 160), (240, 150, 140), 8)
    draw = ImageDraw.Draw(picture)
    colours = ((66, 133, 244), (52, 168, 83), (251, 188, 5), (234, 67, 53), (130, 90, 220), (240, 240, 244))
    for row in range(5):
        for k in range(4):
            x, y = 125 + 210 * k, 150 + 230 * row
            draw.rounded_rectangle((x, y, x + 130, y + 130), 30, colours[(k + 2 * row) % 6])
    picture.save(TO / "ipad_screen.png")

    w, h = 520, 1140
    picture = hills(w, h, (24, 40, 84), (232, 128, 104), 5)
    draw = ImageDraw.Draw(picture)
    middle(draw, 150, "14:05", 150, (255, 255, 255), w)
    middle(draw, 320, "Thursday 31 December", 36, (236, 236, 244), w, bold=False)
    draw.rounded_rectangle((34, 470, 486, 590), 26, (244, 244, 250))
    draw.text((64, 492), "Mom", font=font(32), fill=INK)
    draw.text((64, 536), "Dinner at seven?", font=font(30, False), fill=INK)
    picture.save(TO / "phone_screen.png")


def main() -> None:
    TO.mkdir(parents=True, exist_ok=True)
    for name in BOOKS:
        cover(name)
    can(), chips(), cookies(), small_labels(), screens()
    names = sorted(p for p in TO.glob("*.png") if p.stem != "all")
    sheet = Image.new("RGB", (5 * 300, 5 * 300), (90, 90, 90))
    for i, path in enumerate(names):
        small = Image.open(path)
        small.thumbnail((290, 290))
        sheet.paste(small, (i % 5 * 300 + 5, i // 5 * 300 + 5))
    sheet.save(TO.parents[1] / "outputs" / "labels.png")
    print(len(names), "labels in", TO)


if __name__ == "__main__":
    main()
